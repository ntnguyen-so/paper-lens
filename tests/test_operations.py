"""Reproducible, offline service/load qualification: no real inference or ports."""

import asyncio
import hashlib
import json
import logging
import os
import sys
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import ModuleType

import httpx
import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from test_app import RESULT, FakeIndex, FakeService

from paper_lens import operations as operations_module
from paper_lens import service_provider
from paper_lens.app import create_app
from paper_lens.inference import InferenceError
from paper_lens.operations import (
    COOKIE,
    Admission,
    Metrics,
    Operations,
    Settings,
    unknown_usage_calls,
    usage_totals,
)

ALICE = "a" * 40
BOB = "b" * 40
ORIGIN = "https://papers.example.org"


def configuration(tmp_path, **overrides):
    schema = f"paper_lens_operations_{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    return replace(
        Settings(
            mode="service",
            provider="openai",
            origin=ORIGIN,
            tokens={"alice": ALICE, "bob": BOB},
            openai_url="https://owned-provider.example/v1",
            openai_key="fake-key",
            database_url=os.environ["PAPER_LENS_DATABASE_URL"],
            operations_schema=schema,
        ),
        **overrides,
    )


def headers(token=ALICE):
    return {"Authorization": f"Bearer {token}"}


def operation_rows(config, query, parameters=()):
    with psycopg.connect(config.database_url) as connection:
        return connection.execute(
            query.format(schema=config.operations_schema), parameters
        ).fetchall()


@pytest.mark.parametrize(
    "values",
    [
        {"mode": "service"},
        {"mode": "public"},
        {"queue_size": -1},
        {"answer_timeout": float("nan")},
        {"session_seconds": 86401},
        {"tokens": {"alice": "short"}},
        {"tokens": {"alice": ALICE, "bob": ALICE}},
        {"provider": "openai", "openai_url": "http://localhost", "openai_key": "fake"},
    ],
)
def test_invalid_or_unsafe_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        Settings(**values)


def test_service_cannot_reuse_owner_copilot_or_multiple_workers(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Copilot"):
        configuration(tmp_path, provider="copilot")
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    with pytest.raises(ValueError, match="one worker"):
        Settings()


def test_operations_use_a_separate_postgres_schema(tmp_path):
    config = configuration(tmp_path)
    assert config.operations_schema.startswith("paper_lens_operations_")
    assert config.operations_schema != "paper_lens"


def test_explicit_service_account_is_selected_without_local_copilot(tmp_path, monkeypatch):
    created, closed = [], []
    module = ModuleType("paper_lens.answering")

    class Provider:
        def __init__(self, url, key):
            assert url == "https://owned-provider.example/v1" and key == "fake-key"
            created.append(self)

        async def close(self):
            closed.append(self)

    class ForbiddenCopilot:
        def __init__(self):
            pytest.fail("A service must never construct a local Copilot provider")

    class Service(FakeService):
        def __init__(self, index, provider, **kwargs):
            assert isinstance(provider, Provider) and kwargs["pipeline"] == "adaptive"
            super().__init__()

    module.AnswerService, module.LazyCopilotProvider = Service, ForbiddenCopilot
    monkeypatch.setitem(sys.modules, "paper_lens.answering", module)
    monkeypatch.setattr(service_provider, "OpenAIServiceProvider", Provider)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        settings=configuration(tmp_path),
    )
    with TestClient(app, base_url=ORIGIN) as client:
        assert not created
        assert client.get("/api/ready", headers=headers()).status_code == 200
        assert not created
        assert client.post("/api/ask", json={"question": "q"}, headers=headers()).status_code == 200
    assert len(created) == 1 and created == closed


def test_service_authentication_session_csrf_logout_and_expiry(tmp_path):
    config = configuration(tmp_path)
    app = create_app(
        tmp_path / "corpus.postgres", index=FakeIndex(), service=FakeService(), settings=config
    )
    with TestClient(app, base_url=ORIGIN) as client:
        assert client.get("/").status_code == 200
        assert client.get("/api/health").status_code == 200
        for path in ("/api/metrics", "/api/ready", "/api/stats"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers=headers()).status_code == 200
        for origin in (None, "https://attacker.example", "null"):
            response = client.post(
                "/api/session",
                json={"token": ALICE},
                headers={"Origin": origin} if origin else {},
            )
            assert response.status_code == 403
            assert "x-request-id" in response.headers
        response = client.post("/api/session", json={"token": ALICE}, headers={"Origin": ORIGIN})
        assert response.status_code == 200
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=strict" in cookie
        assert ALICE not in cookie and ALICE not in response.text
        csrf = response.json()["csrf_token"]
        session_id = client.cookies.get(COOKIE)
        assert client.get("/api/session").json()["csrf_token"] == csrf
        assert client.get("/api/stats").status_code == 200
        assert client.post("/api/ask", json={"question": "q"}).status_code == 403
        assert (
            client.post(
                "/api/ask",
                json={"question": "q"},
                headers={
                    "Origin": ORIGIN,
                    "X-CSRF-Token": "wrong",
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/ask",
                json={"question": "q"},
                headers={
                    "Origin": ORIGIN,
                    "X-CSRF-Token": csrf,
                },
            ).status_code
            == 200
        )
        assert (
            client.delete(
                "/api/session",
                headers={
                    "Origin": ORIGIN,
                    "X-CSRF-Token": csrf,
                },
            ).status_code
            == 200
        )
        assert session_id not in app.state.operations.sessions
        assert client.get("/api/stats").status_code == 401
        response = client.post("/api/session", json={"token": BOB}, headers={"Origin": ORIGIN})
        session_id = client.cookies.get(COOKIE)
        principal, _expiry, csrf = app.state.operations.sessions[session_id]
        app.state.operations.sessions[session_id] = (principal, time.monotonic() - 1, csrf)
        assert client.get("/api/stats").status_code == 401
        assert session_id not in app.state.operations.sessions
        assert client.get("/api/stats", headers=headers()).status_code == 200


def test_plaintext_service_ignores_credentials_for_liveness_and_rejects_authentication(
    tmp_path,
    monkeypatch,
):
    service = FakeService()
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=service,
        settings=configuration(tmp_path),
    )

    def forbidden_check(token):
        pytest.fail("Credentials must not be checked on plaintext HTTP")

    monkeypatch.setattr(app.state.operations, "token_principal", forbidden_check)
    with TestClient(app, base_url="http://papers.example.org") as client:
        for path in ("/", "/api/health", "/static/app.js"):
            assert client.get(path, headers=headers()).status_code == 200
        for path in ("/api/stats", "/api/session", "/api/ready", "/api/metrics"):
            response = client.get(
                path,
                headers={
                    **headers(),
                    "X-Forwarded-Proto": "https",
                    "Forwarded": "proto=https",
                },
            )
            assert response.status_code == 403
            assert response.json()["detail"]["code"] == "https_required"
            assert response.headers["cache-control"] == "no-store"
        for path, body in (
            ("/api/session", {"token": ALICE}),
            ("/api/ask", {"question": "never dispatched"}),
        ):
            response = client.post(path, json=body, headers={**headers(), "Origin": ORIGIN})
            assert response.status_code == 403
            assert response.json()["detail"]["code"] == "https_required"
        assert service.calls == []


def test_session_and_login_attempt_capacity_are_bounded(tmp_path):
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=FakeService(),
        settings=configuration(tmp_path, max_sessions=1),
    )
    with TestClient(app, base_url=ORIGIN) as client:
        first = client.post("/api/session", json={"token": ALICE}, headers={"Origin": ORIGIN})
        assert first.status_code == 200
        client.cookies.clear()
        assert (
            client.post("/api/session", json={"token": BOB}, headers={"Origin": ORIGIN}).status_code
            == 429
        )
        for _ in range(8):
            assert (
                client.post(
                    "/api/session", json={"token": "wrong"}, headers={"Origin": ORIGIN}
                ).status_code
                == 401
            )
        assert (
            client.post(
                "/api/session", json={"token": "wrong"}, headers={"Origin": ORIGIN}
            ).status_code
            == 429
        )
        assert len(app.state.operations.sessions) == 1


def test_principal_quotas_and_early_error_headers(tmp_path):
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=FakeService(),
        settings=configuration(tmp_path, ask_per_minute=1),
    )
    with TestClient(app, base_url=ORIGIN) as client:
        for token in (ALICE, BOB):
            assert (
                client.post("/api/ask", json={"question": "q"}, headers=headers(token)).status_code
                == 200
            )
            limited = client.post("/api/ask", json={"question": "q"}, headers=headers(token))
            assert limited.status_code == 429
            assert limited.headers["retry-after"] == "60"
        responses = [
            limited,
            client.get("/api/stats"),
            client.post("/api/ask", content=b"x" * 32769, headers=headers()),
            client.post("/api/session", json={"token": ALICE}, headers={"Origin": "null"}),
        ]
        for response in responses:
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["cache-control"] == "no-store"
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
            assert len(response.headers["x-request-id"]) == 32


def test_daily_allowance_survives_restart_retains_failed_charge_and_precedes_provider(
    tmp_path,
    monkeypatch,
):
    config = configuration(tmp_path, ask_per_day=2)
    service = FakeService()
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=service,
        settings=config,
    )
    with TestClient(app, base_url=ORIGIN) as client:
        service.error = RuntimeError("private dispatched error")
        assert (
            client.post("/api/ask", json={"question": "first"}, headers=headers()).status_code
            == 502
        )
        service.error = None
        assert (
            client.post("/api/ask", json={"question": "second"}, headers=headers()).status_code
            == 200
        )
        assert (
            client.post("/api/ask", json={"question": "bob"}, headers=headers(BOB)).status_code
            == 200
        )
        for path in (
            "/api/health",
            "/api/ready",
            "/api/metrics",
            "/api/stats",
            "/api/search?q=read-only",
        ):
            assert client.get(path, headers=headers()).status_code == 200
        assert len(service.calls) == 3

    constructed = []

    def forbidden_provider(*args, **kwargs):
        constructed.append(True)
        pytest.fail("A depleted daily budget must reject before constructing a provider")

    monkeypatch.setattr(service_provider, "OpenAIServiceProvider", forbidden_provider)
    restarted = create_app(tmp_path / "corpus.postgres", index=FakeIndex(), settings=config)
    with TestClient(restarted, base_url=ORIGIN) as client:
        response = client.post("/api/ask", json={"question": "after restart"}, headers=headers())
        assert response.status_code == 429
        assert response.json()["detail"]["code"] == "daily_quota_exceeded"
        assert 1 <= int(response.headers["retry-after"]) <= 86400
        assert restarted.state.service is None and restarted.state.provider is None
        assert constructed == []
        assert client.get("/api/metrics", headers=headers()).status_code == 200
    assert operation_rows(config, "SELECT used FROM {schema}.daily_asks ORDER BY used") == [
        (1,),
        (2,),
    ]


async def test_daily_allowance_is_atomic_for_concurrent_reservations(tmp_path):
    operations = Operations(configuration(tmp_path, ask_per_day=3))
    results = await asyncio.gather(
        *(asyncio.to_thread(operations.reserve_ask, "alice") for _ in range(8)),
        return_exceptions=True,
    )
    assert sum(result is None for result in results) == 3
    rejected = [result for result in results if result is not None]
    assert len(rejected) == 5
    assert all(
        isinstance(result, HTTPException)
        and result.status_code == 429
        and result.detail["code"] == "daily_quota_exceeded"
        for result in rejected
    )


async def test_immediate_first_ask_waits_for_operations_storage_startup(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    service = FakeService()
    initialize = Metrics._initialize
    initializing = threading.Event()
    release = threading.Event()

    def delayed_initialize(metrics):
        initializing.set()
        assert release.wait(5)
        return initialize(metrics)

    monkeypatch.setattr(Metrics, "_initialize", delayed_initialize)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=service,
        settings=config,
    )
    async with app.router.lifespan_context(app):
        assert await asyncio.to_thread(initializing.wait, 2)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
        ) as client:
            request = asyncio.create_task(
                client.post("/api/ask", json={"question": "first"}, headers=headers())
            )
            try:
                await asyncio.sleep(0.05)
                assert not request.done()
                assert service.calls == []
            finally:
                release.set()
            response = await asyncio.wait_for(request, 2)

    assert response.status_code == 200
    assert service.calls
    assert operation_rows(config, "SELECT SUM(used) FROM {schema}.daily_asks") == [(1,)]


async def test_repeated_lifespan_resets_metrics_shutdown_and_reports_worker_death(tmp_path):
    config = configuration(tmp_path)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=FakeService(),
        settings=config,
    )
    operations = app.state.operations

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
        ) as client:
            assert (
                await client.post("/api/ask", json={"question": "first"}, headers=headers())
            ).status_code == 200
        first_thread = operations.metrics.thread
        assert first_thread is not None and first_thread.is_alive()

    old_deadline = operations.metrics.stop_at
    assert old_deadline is not None
    await asyncio.sleep(max(0, old_deadline - time.monotonic()) + 0.05)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
        ) as client:
            assert (
                await client.post("/api/ask", json={"question": "second"}, headers=headers())
            ).status_code == 200
        restarted_thread = operations.metrics.thread
        assert restarted_thread is not None and restarted_thread is not first_thread
        assert restarted_thread.is_alive()
        assert operations.metrics.stop_at is None
        running = operations.metrics.snapshot()
        assert running["worker_alive"] is True
        assert running["storage_available"] is True

        operations.metrics.stop_at = time.monotonic()
        for _ in range(100):
            if not restarted_thread.is_alive():
                break
            await asyncio.sleep(0.01)
        assert not restarted_thread.is_alive()
        stopped = operations.metrics.snapshot()
        assert stopped["worker_alive"] is False
        assert stopped["storage_available"] is False
        assert stopped["storage_failed"] is True


def test_daily_allowance_resets_only_at_utc_day_boundary(tmp_path, monkeypatch):
    class Clock:
        now_value = datetime(2026, 12, 2, 23, 59, tzinfo=UTC)

        @classmethod
        def now(cls, zone):
            return cls.now_value

    monkeypatch.setattr(operations_module, "datetime", Clock)
    operations = Operations(configuration(tmp_path, ask_per_day=1))
    operations.reserve_ask("alice")
    with pytest.raises(HTTPException) as error:
        operations.reserve_ask("alice")
    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "60"
    Clock.now_value += timedelta(minutes=2)
    operations.reserve_ask("alice")
    with pytest.raises(HTTPException):
        operations.reserve_ask("alice")


def test_locked_allowance_storage_fails_closed_and_can_recover(tmp_path):
    config = configuration(tmp_path, ask_per_day=2)
    Operations(config).reserve_ask("alice")
    service = FakeService()
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=service,
        settings=config,
    )
    with TestClient(app, base_url=ORIGIN) as client:
        identity = hashlib.sha256(b"alice").hexdigest()
        with psycopg.connect(config.database_url) as blocker:
            blocker.execute(
                f"SELECT used FROM {config.operations_schema}.daily_asks "
                "WHERE principal=%s FOR UPDATE",
                (identity,),
            )
            response = client.post("/api/ask", json={"question": "blocked"}, headers=headers())
            assert response.status_code == 503
            assert response.json()["detail"]["code"] == "quota_unavailable"
            assert service.calls == []
            blocker.rollback()
        assert (
            client.post("/api/ask", json={"question": "recovered"}, headers=headers()).status_code
            == 200
        )
        assert len(service.calls) == 1
        assert (
            client.post("/api/ask", json={"question": "over budget"}, headers=headers()).status_code
            == 429
        )


async def test_demo_loopback_and_host_boundary():
    app = create_app(index=FakeIndex(), service=FakeService())
    for peer, url, expected in (
        ("192.0.2.1", "http://localhost", 403),
        ("127.0.0.1", "http://evil.example", 403),
        ("127.0.0.1", "http://localhost", 200),
        ("::1", "http://[::1]", 200),
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=(peer, 1234)),
            base_url=url,
        ) as client:
            response = await client.get("/api/stats", headers={"X-Forwarded-For": "127.0.0.1"})
            assert response.status_code == expected


async def test_configured_load_admission_queue_per_principal_and_recovery(tmp_path):
    """Two active, two queued, twenty arrivals; barriers make load deterministic."""
    release, full = asyncio.Event(), asyncio.Event()
    active = maximum = calls = 0

    class Slow:
        async def answer(self, *args, **kwargs):
            nonlocal active, maximum, calls
            active += 1
            calls += 1
            maximum = max(maximum, active)
            if active == 2:
                full.set()
            try:
                await release.wait()
                return RESULT
            finally:
                active -= 1

    config = configuration(
        tmp_path,
        concurrency=2,
        queue_size=2,
        principal_pending=2,
        ask_per_minute=100,
    )
    app = create_app(index=FakeIndex(), service=Slow(), settings=config)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
    ) as client:

        async def submit(token):
            return await client.post(
                "/api/ask", json={"question": "private-load-question"}, headers=headers(token)
            )

        first = [asyncio.create_task(submit(token)) for token in (ALICE, BOB)]
        await asyncio.wait_for(full.wait(), 2)
        queued = [asyncio.create_task(submit(token)) for token in (ALICE, BOB)]
        for _ in range(100):
            if app.state.operations.admission.total == 4:
                break
            await asyncio.sleep(0.001)
        assert app.state.operations.admission.total == 4
        rejected = await asyncio.gather(*(submit(ALICE if n % 2 else BOB) for n in range(16)))
        assert all(response.status_code == 429 for response in rejected)
        assert maximum == 2
        release.set()
        completed = await asyncio.gather(*first, *queued)
        assert all(response.status_code == 200 for response in completed)
        assert calls == 4 and maximum == 2
        assert app.state.operations.admission.total == 0
        assert app.state.operations.admission.pending == {}
        assert (await submit(ALICE)).status_code == 200


async def test_queue_timeout_generation_timeout_and_cancellation_release_capacity(tmp_path):
    started = asyncio.Event()

    class Slow:
        async def answer(self, *args, **kwargs):
            started.set()
            await asyncio.Event().wait()

    app = create_app(
        index=FakeIndex(),
        service=Slow(),
        settings=configuration(
            tmp_path,
            queue_timeout=0.02,
            answer_timeout=0.1,
        ),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers=headers(),
    ) as client:
        first = asyncio.create_task(client.post("/api/ask", json={"question": "q"}))
        await asyncio.wait_for(started.wait(), 2)
        queued = await client.post("/api/ask", json={"question": "q"})
        assert queued.status_code == 503
        assert queued.json()["detail"]["code"] == "queue_timeout"
        assert (await first).status_code == 504
        assert app.state.operations.admission.total == 0
        admission = Admission(Settings())

        async def wait_in_queue():
            async with admission.enter("two"):
                pytest.fail("A cancelled waiter must not acquire a slot")

        async with admission.enter("one"):
            waiting = asyncio.create_task(wait_in_queue())
            while admission.total < 2:
                await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        assert admission.total == 0
        app.state.service = FakeService()
        assert (await client.post("/api/ask", json={"question": "retry"})).status_code == 200
        assert (await client.get("/api/ready")).status_code == 200


def test_persistent_bounded_metrics_and_structured_logs_do_not_capture_content(tmp_path, caplog):
    config = configuration(tmp_path, metrics_rows=3)
    secret = "private-question-evidence-token"
    service = FakeService()
    result = RESULT.model_copy(deep=True)
    result.receipt["calls"][0]["usage"] = {"prompt_tokens": 12, "completion_tokens": 7}

    async def answer(*args, **kwargs):
        return result

    service.answer = answer
    app = create_app(
        tmp_path / "corpus.postgres", index=FakeIndex(), service=service, settings=config
    )
    with caplog.at_level(logging.INFO, logger="paper_lens"):
        with TestClient(app, base_url=ORIGIN) as client:
            for _ in range(5):
                assert (
                    client.post(
                        "/api/ask", json={"question": secret}, headers=headers()
                    ).status_code
                    == 200
                )

            async def fail_privately(*args, **kwargs):
                raise InferenceError(
                    "provider_failure",
                    secret,
                    receipt={"calls": [{"usage": {"prompt_tokens": 4, "completion_tokens": 2}}]},
                )

            service.answer = fail_privately
            response = client.post("/api/ask", json={"question": secret}, headers=headers())
            assert response.status_code == 502 and secret not in response.text
            for record in caplog.records:
                if record.name.startswith("paper_lens"):
                    data = json.loads(record.message)
                    assert "event" in data
                    assert secret not in record.message and ALICE not in record.message
    columns = [
        "id",
        "at",
        "request_id",
        "route",
        "principal",
        "status",
        "elapsed_ms",
        "input_tokens",
        "output_tokens",
        "unknown_usage_calls",
    ]
    rows = [
        dict(zip(columns, row, strict=True))
        for row in operation_rows(config, "SELECT * FROM {schema}.requests ORDER BY id")
    ]
    assert len(rows) == 3
    assert [(row["input_tokens"], row["output_tokens"]) for row in rows] == [
        (12, 7),
        (12, 7),
        (4, 2),
    ]
    assert secret not in repr(rows) and ALICE not in repr(rows)
    snapshot = Metrics(config).snapshot()
    assert sum(group["requests"] for group in snapshot["groups"]) == 3
    assert sum(group["input_tokens"] for group in snapshot["groups"]) == 28


@pytest.mark.parametrize(
    ("dispatch", "unknown"),
    [({}, 1), ({"dispatched": False}, 0), ({"dispatched": True}, 1)],
)
def test_outer_timeout_preserves_prior_reported_usage_and_unknown_attempts(
    tmp_path, dispatch, unknown
):
    audits = []

    class PreviouslyObserved:
        async def answer(self, question, history=None, paper_ids=None, audit=None):
            audits.append(audit)
            calls = [{"phase": "plan", "usage": {"prompt_tokens": 12, "completion_tokens": 3}}]
            audit.update(calls=calls, retrieval={"query": "private-question-not-persisted"})
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                calls.append({"phase": "answer", "error_class": "cancelled", **dispatch})
                raise

    config = configuration(tmp_path, answer_timeout=0.02)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=PreviouslyObserved(),
        settings=config,
    )
    with TestClient(app, base_url=ORIGIN) as client:
        for _ in range(2):
            assert (
                client.post("/api/ask", json={"question": "q"}, headers=headers()).status_code
                == 504
            )
    assert audits[0] is not audits[1]
    rows = operation_rows(
        config,
        "SELECT status,input_tokens,output_tokens,unknown_usage_calls "
        "FROM {schema}.requests WHERE route='/api/ask' ORDER BY id",
    )
    assert rows == [(504, 12, 3, unknown), (504, 12, 3, unknown)]
    assert "private-question" not in repr(rows)


@pytest.mark.parametrize(
    ("error_code", "expected"),
    [("timeout", 504), ("provider_unavailable", 503)],
)
def test_safe_transport_failures_keep_http_mapping_and_prior_usage(tmp_path, error_code, expected):
    class Failed:
        async def answer(self, question, history=None, paper_ids=None, audit=None):
            calls = [
                {"phase": "answer", "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
                {"phase": "review", "error_class": error_code},
            ]
            audit["calls"] = calls
            raise InferenceError(error_code, "safe failure", receipt={"calls": calls})

    config = configuration(tmp_path)
    with TestClient(
        create_app(
            tmp_path / "corpus.postgres",
            index=FakeIndex(),
            service=Failed(),
            settings=config,
        ),
        base_url=ORIGIN,
    ) as client:
        assert (
            client.post("/api/ask", json={"question": "q"}, headers=headers()).status_code
            == expected
        )
    assert operation_rows(
        config,
        "SELECT input_tokens,output_tokens,unknown_usage_calls "
        "FROM {schema}.requests WHERE route='/api/ask'",
    ) == [(10, 4, 1)]


async def test_caller_cancellation_propagates_and_records_prior_usage(tmp_path):
    started = asyncio.Event()

    class Cancelled:
        async def answer(self, question, history=None, paper_ids=None, audit=None):
            calls = [{"phase": "plan", "usage": {"prompt_tokens": 5, "completion_tokens": 2}}]
            audit["calls"] = calls
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                calls.append({"phase": "answer", "error_class": "cancelled"})
                raise

    config = configuration(tmp_path)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=Cancelled(),
        settings=config,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
            headers=headers(),
        ) as client:
            request = asyncio.create_task(client.post("/api/ask", json={"question": "q"}))
            await asyncio.wait_for(started.wait(), 5)
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
    assert operation_rows(
        config,
        "SELECT status,input_tokens,output_tokens,unknown_usage_calls "
        "FROM {schema}.requests WHERE route='/api/ask'",
    ) == [(499, 5, 2, 1)]


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ([{"inputTokens": 12, "outputTokens": 4}], (12, 4)),
        ([{"inputTokens": 12.0, "outputTokens": 4.0}], (12, 4)),
        ({"prompt_tokens": 0, "completion_tokens": 2}, (0, 2)),
        ([{"input_tokens": 1}, {"inputTokens": 3, "outputTokens": 2}], (4, 2)),
        ({}, (None, None)),
        ({"prompt_tokens": True, "completion_tokens": -1}, (None, None)),
        ({"prompt_tokens": 1.5, "completion_tokens": float("nan")}, (None, None)),
    ],
)
def test_usage_normalizes_copilot_and_service_contracts_without_inventing_counts(usage, expected):
    assert usage_totals({"calls": [{"usage": usage}]}) == expected


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ({"dispatched": False, "error_class": "timeout"}, 0),
        ({"dispatched": False, "usage": {"prompt_tokens": 1}}, 0),
        ({"dispatched": True}, 1),
        (
            {
                "dispatched": True,
                "inference_calls_observed": 0,
                "usage": [],
                "events": {"model.call_start": 1, "session.error": 1},
            },
            1,
        ),
        ({"dispatched": None}, 1),
        ({"dispatched": 0}, 1),
        ({"dispatched": "false"}, 1),
        ({"error_class": "cancelled"}, 1),
        (None, 1),
        ("malformed", 1),
        ({"usage": {"prompt_tokens": 0, "completion_tokens": 0}}, 0),
    ],
)
def test_unknown_usage_excludes_only_explicitly_undispatched_attempts(call, expected):
    observed = {"usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    ledger = {"calls": [observed, call]}
    assert unknown_usage_calls(ledger) == expected


async def test_usage_metrics_preserve_existing_rows_without_inventing_call_ledgers(tmp_path):
    config = configuration(tmp_path)
    metrics = Metrics(config)
    connection = metrics._initialize()
    connection.close()
    with psycopg.connect(config.database_url) as connection:
        connection.execute(
            f"INSERT INTO {config.operations_schema}.requests "
            "(at,request_id,route,principal,status,elapsed_ms,input_tokens,output_tokens,"
            "unknown_usage_calls) VALUES(0,'old-request','/api/ask','hashed',200,1,10,4,NULL)"
        )
    metrics.start()
    await metrics.close()
    group = metrics.snapshot()["groups"][0]
    assert group["input_tokens"] == 10 and group["output_tokens"] == 4
    assert group["unknown_usage_calls"] is None and group["missing_call_ledgers"] == 1


async def test_metrics_initialization_recovers_from_concurrent_quota_database_lock(tmp_path):
    config = configuration(tmp_path)
    Operations(config).reserve_ask("fixture")
    metrics = Metrics(config)
    with psycopg.connect(config.database_url) as reservation:
        reservation.execute(
            f"LOCK TABLE {config.operations_schema}.operations_counters IN ACCESS EXCLUSIVE MODE"
        )
        metrics.start()
        metrics.record((0, "fixture", "/api/search", "hashed", 200, 1, None, None, 0))
        await asyncio.sleep(0.2)
        reservation.commit()
    await metrics.close()
    snapshot = metrics.snapshot()
    assert snapshot["storage_failed"] is False
    assert snapshot["groups"][0]["requests"] == 1


async def test_metric_queue_drop_counter_is_durable_across_restart(tmp_path):
    config = configuration(tmp_path, metrics_queue=1)
    Operations(config).reserve_ask("fixture")
    metrics = Metrics(config)
    with psycopg.connect(config.database_url) as blocker:
        blocker.execute(
            f"LOCK TABLE {config.operations_schema}.operations_counters IN ACCESS EXCLUSIVE MODE"
        )
        metrics.start()
        metrics.record((0, "kept", "/api/search", "hashed", 200, 1, None, None, 0))
        metrics.record((0, "dropped", "/api/search", "hashed", 200, 1, None, None, 0))
        assert metrics.dropped == 1
        blocker.commit()
    await metrics.close()

    restarted = Metrics(config).snapshot()
    assert restarted["dropped"] == 1
    assert restarted["storage_available"] is True
    assert sum(group["requests"] for group in restarted["groups"]) == 1


async def test_metric_storage_write_failure_is_durable_and_writer_recovers(tmp_path):
    config = configuration(tmp_path)
    metrics = Metrics(config)
    metrics.start()
    metrics.record((0, "before", "/api/search", "hashed", 200, 1, None, None, 0))
    await asyncio.to_thread(metrics.items.join)

    with psycopg.connect(config.database_url) as blocker:
        blocker.execute(f"LOCK TABLE {config.operations_schema}.requests IN ACCESS EXCLUSIVE MODE")
        metrics.record((0, "lost", "/api/search", "hashed", 500, 1, None, None, 0))
        for _ in range(100):
            if metrics.storage_write_failures:
                break
            await asyncio.sleep(0.01)
        assert metrics.storage_write_failures == 1
        blocker.commit()

    for _ in range(100):
        if Metrics(config).snapshot()["storage_write_failures"] == 1:
            break
        await asyncio.sleep(0.01)
    await metrics.close()

    restarted = Metrics(config)
    restarted.start()
    restarted.record((0, "after", "/api/search", "hashed", 200, 1, None, None, 0))
    await restarted.close()
    snapshot = Metrics(config).snapshot()
    assert snapshot["storage_write_failures"] == 1
    assert snapshot["storage_failed"] is True
    assert snapshot["storage_available"] is True
    assert sum(group["requests"] for group in snapshot["groups"]) == 2


def test_api_metrics_exposes_durable_loss_counters_during_worker_startup(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    initialized = Metrics(config)
    connection = initialized._initialize()
    connection.close()
    with psycopg.connect(config.database_url) as connection:
        with connection.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {config.operations_schema}.operations_counters(name,value) "
                "VALUES(%s,%s) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                (
                    ("request_metrics_dropped", 7),
                    ("request_metrics_storage_write_failures", 3),
                ),
            )
    initialize = Metrics._initialize
    initializing = threading.Event()
    release = threading.Event()

    def delayed_initialize(metrics):
        initializing.set()
        assert release.wait(5)
        return initialize(metrics)

    monkeypatch.setattr(Metrics, "_initialize", delayed_initialize)
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=FakeService(),
        settings=config,
    )
    with TestClient(app, base_url=ORIGIN) as client:
        assert initializing.wait(2)
        try:
            response = client.get("/api/metrics", headers=headers())
            assert response.status_code == 200
            assert response.json()["dropped"] == 7
            assert response.json()["storage_write_failures"] == 3
            assert response.json()["storage_failed"] is True
            assert response.json()["storage_available"] is True
        finally:
            release.set()


def test_health_preserves_last_observation_when_retrieval_abstains_without_provider(tmp_path):
    service = FakeService()
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=service,
        settings=configuration(tmp_path),
    )
    with TestClient(app, base_url=ORIGIN, headers=headers()) as client:
        initial = client.get("/api/health").json()["generator"]
        assert initial["configured"] is True and initial["last_observed"] is None
        assert initial["ready"] is False
        assert not service.calls  # Neither health nor readiness spends inference.
        assert client.get("/api/ready").json()["provider_probe"] == "not_performed"
        assert client.post("/api/ask", json={"question": "q"}).status_code == 200
        observed = client.get("/api/health").json()["generator"]["last_observed"]

        async def retrieval_only(*args, **kwargs):
            return RESULT.model_copy(update={"receipt": {"calls": []}})

        service.answer = retrieval_only
        assert client.post("/api/ask", json={"question": "q"}).status_code == 200
        assert client.get("/api/health").json()["generator"]["last_observed"] == observed


def test_metric_overflow_is_nonblocking_and_storage_errors_do_not_break_api(tmp_path):
    metrics = Metrics(Settings(metrics_queue=1))

    class FakeThread:
        def is_alive(self):
            return True

    metrics.thread = FakeThread()
    metrics.record(("first",))
    metrics.record(("second",))
    assert metrics.dropped == 1
    unavailable = "postgresql://paper_lens:paper_lens@127.0.0.1:1/missing?connect_timeout=1"
    app = create_app(
        tmp_path / "corpus.postgres",
        index=FakeIndex(),
        service=FakeService(),
        settings=Settings(database_url=unavailable, metrics_queue=1),
    )
    with TestClient(app, base_url=ORIGIN) as client:
        assert client.get("/api/stats", headers=headers()).status_code == 200
        response = client.get("/api/metrics", headers=headers())
        assert response.status_code == 200
        assert response.json()["storage_failed"] is True
        assert response.json()["storage_available"] is False
        assert response.json()["storage_write_failures"] == 0


def test_process_boundary_rejects_second_owner_and_releases_lock(tmp_path):
    config = configuration(tmp_path)
    database = tmp_path / "corpus.postgres"
    first = create_app(database, index=FakeIndex(), service=FakeService(), settings=config)
    second = create_app(database, index=FakeIndex(), service=FakeService(), settings=config)
    with TestClient(first):
        with pytest.raises(RuntimeError, match="one Paper Lens"):
            with TestClient(second):
                pass
    with TestClient(second, base_url=ORIGIN) as client:
        assert client.get("/api/ready", headers=headers()).status_code == 200


def test_release_store_service_lock_is_stable_across_mutable_database_arguments(
    tmp_path,
    monkeypatch,
):
    module = ModuleType("paper_lens.releases")

    class Manager(FakeIndex):
        def __init__(self, root):
            pass

        def close(self):
            pass

    module.ReleaseIndex = Manager
    monkeypatch.setitem(sys.modules, "paper_lens.releases", module)
    monkeypatch.setenv("PAPER_LENS_RELEASES", str(tmp_path / "releases"))
    config = configuration(tmp_path)
    first = create_app(tmp_path / "a.postgres", service=FakeService(), settings=config)
    second = create_app(tmp_path / "b.postgres", service=FakeService(), settings=config)
    with TestClient(first):
        assert not (tmp_path / "releases").exists()
        with pytest.raises(RuntimeError, match="one Paper Lens"):
            with TestClient(second):
                pass
    with TestClient(second, base_url=ORIGIN) as client:
        assert client.get("/api/ready", headers=headers()).status_code == 200


async def test_streamed_body_limit_timeout_invalid_length_and_duplicate_headers(tmp_path):
    app = create_app(
        index=FakeIndex(),
        service=FakeService(),
        settings=configuration(tmp_path, body_timeout=0.01),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        headers=headers(),
    ) as client:

        async def chunks():
            for _ in range(9):
                yield b"x" * 4096

        assert (await client.post("/api/ask", content=chunks())).status_code == 413

        async def slow():
            await asyncio.sleep(0.1)
            yield b"{}"

        assert (await client.post("/api/ask", content=slow())).status_code == 408
        for length in ("-1", "invalid"):
            response = await client.post(
                "/api/ask", content=b"{}", headers={"Content-Length": length}
            )
            assert response.status_code == 400
            assert response.headers["cache-control"] == "no-store"
        response = await client.post(
            "/api/ask",
            content=b"{}",
            headers=[("Content-Length", "2"), ("Content-Length", "3")],
        )
        assert response.status_code == 400
