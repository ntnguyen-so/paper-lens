"""Deterministic tests for production-service operational gates."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import psycopg
import pytest
from test_app import RESULT, FakeIndex

from paper_lens import service_provider
from paper_lens.app import create_app
from paper_lens.operational_gates import (
    LoadGateConfig,
    PrincipalCredential,
    SourceControlError,
    capture_operations_state,
    operational_gate_provenance,
    run_load_gate,
    run_restore_drill,
    run_self_contained_load_fixture,
)
from paper_lens.operations import Operations, Settings

ORIGIN = "https://papers.example.org"
ALICE = "a" * 40
BOB = "b" * 40
ROOT = Path(__file__).resolve().parents[1]


def operations_settings(tmp_path: Path, **overrides) -> Settings:
    schema = f"paper_lens_operations_{hashlib.sha256(str(tmp_path).encode()).hexdigest()[:16]}"
    values = {
        "database_url": os.environ["PAPER_LENS_DATABASE_URL"],
        "operations_schema": schema,
        **overrides,
    }
    return Settings(**values)


def git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def clean_git_repository(path: Path) -> str:
    path.mkdir()
    git(path, "init", "--quiet")
    git(path, "config", "user.email", "fixture@example.org")
    git(path, "config", "user.name", "Fixture")
    (path / "tracked.txt").write_text("clean\n", encoding="utf-8")
    git(path, "add", "tracked.txt")
    git(path, "commit", "--quiet", "-m", "fixture")
    return git(path, "rev-parse", "HEAD")


def test_operational_gate_provenance_clean_dirty_and_override(tmp_path):
    repository = tmp_path / "repository"
    commit = clean_git_repository(repository)

    clean = operational_gate_provenance(repository, "fixture-tool")

    assert clean["tool"] == {"name": "fixture-tool", "version": "1.0"}
    assert clean["source_control"]["commit"] == commit
    assert clean["source_control"]["repository_root"] == str(repository.resolve())
    assert clean["source_control"]["tree_status"] == []
    assert clean["source_control"]["clean"] is True
    assert clean["qualification_mode"] == "release"
    assert clean["release_eligible"] is True

    (repository / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(SourceControlError, match="tree is dirty"):
        operational_gate_provenance(repository, "fixture-tool")

    dirty = operational_gate_provenance(
        repository,
        "fixture-tool",
        allow_dirty_non_release=True,
    )
    assert dirty["source_control"]["commit"] == commit
    assert dirty["source_control"]["clean"] is False
    assert dirty["source_control"]["tree_status"]
    assert dirty["qualification_mode"] == "non-release"
    assert dirty["release_eligible"] is False
    assert dirty["dirty_override_used"] is True

    with pytest.raises(SourceControlError, match="identity is unavailable"):
        operational_gate_provenance(tmp_path / "not-a-repository", "fixture-tool")


async def test_load_gate_applies_two_x_pressure_and_reconciles_exactly(tmp_path):
    class SlowService:
        async def answer(self, *args, **kwargs):
            await asyncio.sleep(0.05)
            return RESULT

    settings = operations_settings(
        tmp_path,
        mode="service",
        provider="openai",
        origin=ORIGIN,
        tokens={"alice": ALICE, "bob": BOB},
        concurrency=1,
        queue_size=1,
        principal_pending=2,
        ask_per_minute=100,
        ask_per_day=100,
        queue_timeout=1,
        openai_url="https://owned-provider.example/v1",
        openai_key="fake-key",
    )
    app = create_app(index=FakeIndex(), service=SlowService(), settings=settings)
    config = LoadGateConfig(
        concurrency=1,
        queue_size=1,
        duration_seconds=1,
        max_requests=4,
        request_timeout_seconds=2,
        metrics_wait_seconds=2,
        target="deterministic-asgi-fixture",
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
        ) as client:
            receipt = await run_load_gate(
                client,
                settings.database_url,
                [
                    PrincipalCredential("alice", ALICE),
                    PrincipalCredential("bob", BOB),
                ],
                config,
                operations_schema=settings.operations_schema,
            )

    assert receipt["status"] == "passed"
    assert receipt["configuration"]["pressure"] == 4
    assert receipt["summary"]["requests"] == 4
    assert receipt["summary"]["status_counts"] == {"200": 2, "429": 2}
    assert receipt["accounting"]["actual_quota_delta"] == {"alice": 1, "bob": 1}
    assert receipt["accounting"]["matched_request_metrics"] == 4
    serialized = json.dumps(receipt)
    assert ALICE not in serialized and BOB not in serialized


async def test_self_contained_https_load_fixture_is_ci_safe(tmp_path):
    receipt = await run_self_contained_load_fixture(
        LoadGateConfig(
            concurrency=1,
            queue_size=1,
            duration_seconds=3,
            max_requests=4,
            request_timeout_seconds=3,
            metrics_wait_seconds=2,
            target="end-to-end-loopback-fixture",
        ),
        tmp_path,
        provider_delay_seconds=0.1,
    )

    assert receipt["status"] == "passed", receipt
    assert receipt["summary"]["status_counts"] == {"429": 2, "503": 2}
    assert receipt["fixture"]["provider_requests"] == 2
    assert receipt["fixture"]["provider_maximum_active"] == 1
    assert receipt["fixture"]["external_credentials"] is False
    assert receipt["fixture"]["paid_inference_calls"] == 0
    assert receipt["fixture"]["cleanup"]["complete"] is True
    assert not list(tmp_path.glob("service-load-fixture-*"))


async def test_self_contained_fixture_cleans_up_after_failed_uvicorn_task(tmp_path, monkeypatch):
    import uvicorn

    original_provider = service_provider.OpenAIServiceProvider
    monkeypatch.setenv("PAPER_LENS_RETRIEVAL_MODE", "sentinel-mode")
    monkeypatch.setenv("WEB_CONCURRENCY", "sentinel-workers")
    monkeypatch.setenv("UVICORN_WORKERS", "sentinel-uvicorn")

    async def fail_serve(self):
        raise RuntimeError("fixture app failed")

    monkeypatch.setattr(uvicorn.Server, "serve", fail_serve)
    receipt = await run_self_contained_load_fixture(
        LoadGateConfig(
            concurrency=1,
            queue_size=0,
            duration_seconds=1,
            max_requests=2,
            target="failed-app-cleanup",
        ),
        tmp_path,
    )

    assert receipt["status"] == "failed"
    assert receipt["failure"]["type"] == "RuntimeError"
    assert receipt["fixture"]["cleanup"]["complete"] is True
    assert "RuntimeError" in receipt["fixture"]["application_task_errors"]
    assert service_provider.OpenAIServiceProvider is original_provider
    assert os.environ["PAPER_LENS_RETRIEVAL_MODE"] == "sentinel-mode"
    assert os.environ["WEB_CONCURRENCY"] == "sentinel-workers"
    assert os.environ["UVICORN_WORKERS"] == "sentinel-uvicorn"
    assert not list(tmp_path.glob("service-load-fixture-*"))


async def test_load_duration_cancels_hanging_provider_work(tmp_path):
    provider_started = asyncio.Event()

    class HangingService:
        async def answer(self, *args, **kwargs):
            provider_started.set()
            await asyncio.Event().wait()

    settings = operations_settings(
        tmp_path,
        mode="service",
        provider="openai",
        origin=ORIGIN,
        tokens={"alice": ALICE, "bob": BOB},
        concurrency=1,
        queue_size=0,
        principal_pending=2,
        ask_per_minute=100,
        ask_per_day=100,
        answer_timeout=600,
        openai_url="https://owned-provider.example/v1",
        openai_key="fake-key",
    )
    app = create_app(index=FakeIndex(), service=HangingService(), settings=settings)
    config = LoadGateConfig(
        concurrency=1,
        queue_size=0,
        duration_seconds=0.5,
        max_requests=2,
        request_timeout_seconds=2,
        metrics_wait_seconds=1,
        target="hanging-provider-duration",
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url=ORIGIN,
        ) as client:
            receipt = await run_load_gate(
                client,
                settings.database_url,
                [
                    PrincipalCredential("alice", ALICE),
                    PrincipalCredential("bob", BOB),
                ],
                config,
                operations_schema=settings.operations_schema,
            )

    assert provider_started.is_set()
    assert receipt["status"] == "failed"
    assert receipt["summary"]["deadline_cancelled_requests"] == 1
    assert receipt["summary"]["code_counts"]["deadline_cancelled"] == 1
    assert "quota_unavailable" not in receipt["summary"]["code_counts"]
    deadline_check = next(
        check for check in receipt["checks"] if check["name"] == "load_deadline_enforced"
    )
    assert deadline_check["passed"] is True
    assert receipt["summary"]["load_elapsed_seconds"] <= config.duration_seconds + 0.25
    assert app.state.operations.admission.total == 0


def test_operations_backup_restore_drill_recovers_all_ledgers_exactly(tmp_path):
    settings = operations_settings(tmp_path)
    backup = tmp_path / "operations.backup.json"
    restored_schema = f"{settings.operations_schema}_restored"
    initialized = Operations(settings).metrics._initialize()
    initialized.close()
    with psycopg.connect(settings.database_url) as connection:
        connection.execute(
            f"INSERT INTO {settings.operations_schema}.daily_asks "
            "VALUES('principal-hash','2026-12-05',7)"
        )
        with connection.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO {settings.operations_schema}.operations_counters VALUES(%s,%s) "
                "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                [
                    ("request_metrics_dropped", 2),
                    ("request_metrics_storage_write_failures", 1),
                    ("request_metrics_storage_unavailable", 3),
                ],
            )
        connection.execute(
            f"INSERT INTO {settings.operations_schema}.requests "
            "(id,at,request_id,route,principal,status,elapsed_ms,input_tokens,output_tokens,"
            "unknown_usage_calls) OVERRIDING SYSTEM VALUE "
            "VALUES(1,1.5,'request-1','/api/ask','principal',503,42.5,10,5,0)"
        )
    receipt = run_restore_drill(
        settings.database_url,
        backup,
        restored_schema,
        source_schema=settings.operations_schema,
    )

    assert receipt["status"] == "passed"
    assert receipt["state"]["row_counts"] == {
        "daily_asks": 1,
        "operations_counters": 3,
        "requests": 1,
    }
    assert capture_operations_state(
        settings.database_url, schema=settings.operations_schema
    ) == capture_operations_state(settings.database_url, schema=restored_schema)
    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text("replace-me", encoding="utf-8")
    command = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "drill-operations-backup.py"),
            "--database-url",
            settings.database_url,
            "--source-schema",
            settings.operations_schema,
            "--backup",
            str(backup),
            "--restored-schema",
            restored_schema,
            "--output",
            str(receipt_path),
            "--overwrite",
            "--allow-dirty-non-release",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert command.returncode == 0, command.stderr
    written = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert written["status"] == "passed"
    assert len(written["source_control"]["commit"]) >= 40
    assert written["tool"] == {"name": "drill-operations-backup", "version": "1.0"}
    assert written["qualification_mode"] == "non-release"
    assert written["release_eligible"] is False


def test_restore_drill_rejects_receipt_path_collisions_and_existing_receipt(tmp_path):
    backup = tmp_path / "backup.json"
    base_command = [
        sys.executable,
        str(ROOT / "tools" / "drill-operations-backup.py"),
        "--database-url",
        os.environ["PAPER_LENS_DATABASE_URL"],
        "--backup",
        str(backup),
        "--restored-schema",
        "paper_lens_operations_restored_collision",
    ]
    collision = subprocess.run(
        [*base_command, "--output", str(backup), "--overwrite"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert collision.returncode == 2
    assert "--output must be distinct" in collision.stderr
    assert not backup.exists()

    receipt = tmp_path / "receipt.json"
    receipt.write_text("existing-receipt", encoding="utf-8")
    existing = subprocess.run(
        [*base_command, "--output", str(receipt)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert existing.returncode == 2
    assert "Receipt already exists" in existing.stderr
    assert receipt.read_text(encoding="utf-8") == "existing-receipt"
    assert not backup.exists()
