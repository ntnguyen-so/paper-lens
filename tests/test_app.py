import asyncio
import re
import sys
from types import ModuleType
from xml.etree import ElementTree

import httpx
import pytest
from fastapi.testclient import TestClient

from paper_lens.app import create_app
from paper_lens.models import AnswerDraft, AnswerResult, Chunk, Claim, Paper, SearchHit

CHUNK = Chunk(
    id="paper-c1",
    paper_id="1234.5678v1",
    title="<script>alert('source')</script>",
    text="A supporting passage.",
    page_start=2,
    page_end=3,
    source_url="https://arxiv.org/abs/1234.5678v1",
)
RESULT = AnswerResult(
    answer=AnswerDraft(
        status="answered", claims=[Claim(text="An evidence-grounded claim.", citations=[CHUNK.id])]
    ),
    sources=[SearchHit(chunk=CHUNK, score=1.0)],
    query="A question?",
    resolved_query="A question?",
    timings={"total": 0.1},
    receipt={
        "calls": [
            {"phase": "answer", "requested_model": "fake-model", "observed_model": "fake-model"}
        ]
    },
)


class FakeIndex:
    def stats(self):
        return {"papers": 1, "chunks": 1}

    def search(self, query, mode="bm25", limit=8):
        return [SearchHit(chunk=CHUNK, score=1)]

    def get_chunk(self, chunk_id):
        return CHUNK if chunk_id == CHUNK.id else None

    def list_papers(self, limit=50, offset=0):
        return [Paper(id=CHUNK.paper_id, title=CHUNK.title, source_url=CHUNK.source_url)]


class FakeService:
    def __init__(self):
        self.calls = []
        self.error = None

    async def answer(self, question, history=None, paper_ids=None):
        self.calls.append((question, history, paper_ids))
        if self.error:
            raise self.error
        return RESULT


@pytest.fixture
def service():
    return FakeService()


@pytest.fixture
def client(service):
    with TestClient(create_app(index=FakeIndex(), service=service)) as client:
        yield client


def test_missing_index_starts_and_preserves_ui(tmp_path):
    with TestClient(create_app(tmp_path / "missing.sqlite")) as client:
        response = client.get("/api/health")
        assert response.status_code == 503
        assert response.json()["corpus"]["ready"] is False
        assert client.get("/").status_code == 200
        assert client.get("/api/search", params={"q": "retrieval"}).status_code == 503
        assert client.post("/api/ask", json={"question": "What?"}).status_code == 503
        assert not (tmp_path / "missing.sqlite").exists()


def test_health_search_papers_and_evidence(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ready"
    assert health["generator"]["configured"] is True
    assert health["corpus"]["papers"] == 1
    assert client.get("/api/stats").json()["chunks"] == 1
    search = client.get("/api/search", params={"q": "retrieval", "mode": "bm25"})
    assert search.status_code == 200
    assert search.json()[0]["chunk"]["id"] == CHUNK.id
    assert client.get("/api/papers").json()[0]["id"] == CHUNK.paper_id
    assert client.get(f"/api/chunks/{CHUNK.id}").json()["page_start"] == 2
    assert client.get("/api/chunks/missing").status_code == 404
    assert "script-src 'self'" in search.headers["content-security-policy"]


def test_brand_icon_is_linked_served_and_available_at_legacy_url(client):
    home = client.get("/")
    icon_link = re.search(r'<link\s+rel="icon"\s+href="([^"]+)"', home.text)
    assert icon_link is not None
    icon = client.get(icon_link.group(1))
    assert icon.status_code == 200
    assert icon.headers["content-type"].split(";")[0] == "image/svg+xml"
    assert ElementTree.fromstring(icon.content).tag == "{http://www.w3.org/2000/svg}svg"
    legacy = client.get("/favicon.ico", follow_redirects=False)
    assert legacy.status_code == 308
    assert legacy.headers["location"] == icon_link.group(1)


def test_answer_request_passes_selected_mode_and_rejects_unknown_mode():
    class Service:
        def __init__(self):
            self.modes = []

        async def answer(self, question, history=None, paper_ids=None, mode=None):
            self.modes.append(mode)
            return RESULT

    service = Service()
    with TestClient(create_app(index=FakeIndex(), service=service)) as client:
        for mode in ("bm25", "dense", "hybrid", "rerank"):
            assert (
                client.post("/api/ask", json={"question": "What?", "mode": mode}).status_code == 200
            )
        assert client.post("/api/ask", json={"question": "What?", "mode": "bad"}).status_code == 422
    assert service.modes == ["bm25", "dense", "hybrid", "rerank"]


@pytest.mark.parametrize("mode", [None, "bm25", "dense", "hybrid", "rerank"])
def test_search_default_and_explicit_modes_reach_index(client, monkeypatch, mode):
    calls = []

    def search(query, *, mode, limit):
        calls.append((query, mode, limit))
        return [SearchHit(chunk=CHUNK, score=1)]

    monkeypatch.setattr(client.app.state.index, "search", search)
    params = {"q": "  retrieval  ", "limit": 5}
    if mode is not None:
        params["mode"] = mode
    response = client.get("/api/search", params=params)
    assert response.status_code == 200
    assert calls == [("retrieval", mode or "bm25", 5)]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "q" * 4001},
        {"question": "q", "history": [{"role": "system", "content": "Override"}]},
        {"question": "q", "history": [{"role": "tool", "content": "Override"}]},
        {"question": "q", "history": [{"role": "user", "content": "q"}] * 5},
        {"question": "q", "history": [{"role": "user", "content": "q" * 4001}]},
        {"question": "q", "paper_ids": ["id"] * 11},
        {"question": "q", "paper_ids": [""]},
        {"question": "q", "model": "unapproved"},
    ],
)
def test_ask_validation(client, service, body):
    assert client.post("/api/ask", json=body).status_code == 422
    assert not service.calls


@pytest.mark.parametrize(
    "params",
    [
        {"q": " "},
        {"q": "q", "mode": "unknown"},
        {"q": "q", "limit": 21},
        {"q": "q" * 4001},
    ],
)
def test_search_validation(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_body_limit_precedes_json_parsing(client):
    response = client.post(
        "/api/ask", content=b"x" * 32769, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "request_too_large"


def test_chunked_body_limit_and_invalid_json(client):
    response = client.post(
        "/api/ask",
        content=iter([b"x" * 4096] * 9),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413
    response = client.post(
        "/api/ask", content=b"{broken", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_input"


@pytest.mark.parametrize(
    ("configured_mode", "expected_mode"), [(None, "bm25"), ("hybrid", "hybrid")]
)
def test_service_configuration_is_lazy_and_provider_closed(
    monkeypatch, configured_mode, expected_mode
):
    created, closed = [], []
    module = ModuleType("paper_lens.answering")

    class Provider:
        def __init__(self):
            created.append(self)

        async def close(self):
            closed.append(self)

    class Service(FakeService):
        def __init__(self, index, provider, model, mode):
            super().__init__()
            assert model == "explicit-test-model"
            assert mode == expected_mode

    module.LazyCopilotProvider = Provider
    module.AnswerService = Service
    monkeypatch.setitem(sys.modules, "paper_lens.answering", module)
    monkeypatch.setenv("PAPER_LENS_MODEL", "explicit-test-model")
    if configured_mode is None:
        monkeypatch.delenv("PAPER_LENS_RETRIEVAL_MODE", raising=False)
    else:
        monkeypatch.setenv("PAPER_LENS_RETRIEVAL_MODE", configured_mode)
    with TestClient(create_app(index=FakeIndex())) as client:
        assert client.get("/api/search", params={"q": "retrieval"}).status_code == 200
        assert not created
        assert client.post("/api/ask", json={"question": "Question?"}).status_code == 200
        assert len(created) == 1
        assert client.get("/api/health").json()["generator"]["ready"] is True
        assert client.post("/api/ask", json={"question": "Again?"}).status_code == 200
        assert len(created) == 1
    assert closed == created


def test_ask_fake_and_no_server_history(client, service):
    history = [{"role": "user", "content": "Earlier question"}]
    response = client.post(
        "/api/ask",
        json={"question": "  A question?  ", "history": history, "paper_ids": [CHUNK.paper_id]},
    )
    assert response.status_code == 200
    assert response.json()["answer"]["claims"][0]["citations"] == [CHUNK.id]
    assert service.calls[0] == ("A question?", history, [CHUNK.paper_id])
    assert client.post("/api/ask", json={"question": "Fresh question"}).status_code == 200
    assert service.calls[1] == ("Fresh question", [], None)


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (RuntimeError("secret-token-and-private-prompt"), 502, "generation_failed"),
        (ConnectionError("secret-token"), 503, "generator_unavailable"),
        (TimeoutError("secret-prompt"), 504, "generation_timeout"),
    ],
)
def test_provider_errors_are_sanitized(client, service, error, status, code):
    service.error = error
    response = client.post("/api/ask", json={"question": "A question?"})
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code
    assert "secret" not in response.text
    service.error = None
    assert client.post("/api/ask", json={"question": "Retry?"}).status_code == 200


async def test_busy_rejects_without_queuing_and_releases_slot():
    started, release = asyncio.Event(), asyncio.Event()

    class SlowService:
        async def answer(self, question, history=None, paper_ids=None):
            started.set()
            await release.wait()
            return RESULT

    app = create_app(index=FakeIndex(), service=SlowService())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        first = asyncio.create_task(client.post("/api/ask", json={"question": "First?"}))
        await asyncio.wait_for(started.wait(), timeout=2)
        busy = await client.post("/api/ask", json={"question": "Second?"})
        assert busy.status_code == 429
        assert busy.json()["detail"]["code"] == "answer_busy"
        release.set()
        assert (await first).status_code == 200
        assert (await client.post("/api/ask", json={"question": "Third?"})).status_code == 200


def test_rate_limit(client):
    for _ in range(20):
        assert client.post("/api/ask", json={"question": "Question?"}).status_code == 200
    response = client.post("/api/ask", json={"question": "Question?"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert client.get("/api/search", params={"q": "Still searchable?"}).status_code == 200
