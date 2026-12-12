import builtins
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

from paper_lens import answering, cli, retrieval, service_provider
from paper_lens.cli import UNINITIALIZED_CORPUS_MESSAGE, main
from paper_lens.demo_seed import DEMO_PAPERS, seed_demo_corpus
from paper_lens.inference import provider_from_settings
from paper_lens.operations import Settings


@pytest.mark.parametrize(
    ("mode", "arguments"),
    [
        ("demo", ["--host", "0.0.0.0"]),
        ("service", ["--host", "0.0.0.0"]),
        ("service", ["--ssl-certfile", "certificate.pem"]),
    ],
)
def test_serve_rejects_exposed_demo_or_incomplete_tls(monkeypatch, mode, arguments):
    monkeypatch.setattr(Settings, "from_env", lambda: SimpleNamespace(mode=mode))
    monkeypatch.setitem(
        sys.modules,
        "paper_lens.app",
        SimpleNamespace(create_app=lambda *_: pytest.fail("Must reject before app creation")),
    )
    with pytest.raises(SystemExit) as error:
        main(["serve", *arguments])
    assert error.value.code == 2


def test_service_passes_both_tls_files_to_actual_server_configuration(monkeypatch):
    import uvicorn

    application, calls = object(), []
    monkeypatch.setattr(Settings, "from_env", lambda: SimpleNamespace(mode="service"))
    monkeypatch.setitem(
        sys.modules,
        "paper_lens.app",
        SimpleNamespace(create_app=lambda *_: application),
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append((app, options)))
    assert (
        main(
            [
                "serve",
                "--host",
                "0.0.0.0",
                "--ssl-certfile",
                "certificate.pem",
                "--ssl-keyfile",
                "private-key.pem",
            ]
        )
        == 0
    )
    assert calls == [
        (
            application,
            {
                "host": "0.0.0.0",
                "port": 8090,
                "ssl_certfile": "certificate.pem",
                "ssl_keyfile": "private-key.pem",
            },
        )
    ]


def test_optional_pdf_dependency_failure_names_install_command(monkeypatch, capsys):
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "ingest":
            raise ModuleNotFoundError("PDF dependency missing", name="pymupdf")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    assert main(["corpus", "parse"]) == 1
    assert "uv sync --extra corpus" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["search", "ask"])
@pytest.mark.parametrize(
    ("configured", "explicit", "expected"),
    [
        (None, None, "dense"),
        ("lexical", None, "lexical"),
        ("bm25", None, "bm25"),
        ("hybrid", None, "hybrid"),
        ("hybrid", "rerank", "rerank"),
    ],
)
def test_search_and_ask_use_selected_default_and_respect_environment_and_option(
    monkeypatch,
    capsys,
    command,
    configured,
    explicit,
    expected,
):
    seen, closed = [], []
    monkeypatch.delenv("PAPER_LENS_RELEASES", raising=False)
    if configured is None:
        monkeypatch.delenv("PAPER_LENS_RETRIEVAL_MODE", raising=False)
    else:
        monkeypatch.setenv("PAPER_LENS_RETRIEVAL_MODE", configured)

    class Index:
        def __init__(self, path):
            pass

        def search(self, query, *, mode, limit):
            seen.append(mode)
            return []

        def close(self):
            closed.append(True)

    async def answer(index, question, model, mode, **kwargs):
        seen.append(mode)
        return {}

    monkeypatch.setattr(retrieval, "RetrievalIndex", Index)
    monkeypatch.setattr(cli, "_answer", answer)
    arguments = [command, "offline fixture"]
    if explicit is not None:
        arguments.extend(["--mode", explicit])
    assert cli.main(arguments) == 0
    assert seen == [expected] and closed == [True]
    assert capsys.readouterr().err == ""


def test_provider_from_settings_selects_openai_or_copilot(monkeypatch):
    seen = []

    class FakeOpenAI:
        def __init__(self, url, api_key):
            seen.append(("openai", url, api_key))

    class FakeCopilot:
        def __init__(self):
            seen.append(("copilot",))

    monkeypatch.setattr(service_provider, "OpenAIServiceProvider", FakeOpenAI)
    monkeypatch.setattr(answering, "LazyCopilotProvider", FakeCopilot)

    openai_settings = Settings(
        provider="openai",
        openai_url="https://api.example.org/v1",
        openai_key="secret-key",
        database_url=os.environ["PAPER_LENS_DATABASE_URL"],
    )
    copilot_settings = Settings(
        provider="copilot",
        database_url=os.environ["PAPER_LENS_DATABASE_URL"],
    )

    assert isinstance(provider_from_settings(openai_settings), FakeOpenAI)
    assert isinstance(provider_from_settings(copilot_settings), FakeCopilot)
    assert seen == [
        ("openai", "https://api.example.org/v1", "secret-key"),
        ("copilot",),
    ]
    with pytest.raises(ValueError, match="Unsupported inference provider"):
        provider_from_settings(SimpleNamespace(provider="unknown"))  # type: ignore[arg-type]


@pytest.mark.parametrize("provider_name", ["openai", "copilot"])
async def test_cli_answer_uses_configured_provider_symmetrically(monkeypatch, provider_name):
    created, closed = [], []

    class FakeOpenAI:
        def __init__(self, url, api_key):
            created.append(("openai", url, api_key))

        async def close(self):
            closed.append("openai")

    class FakeCopilot:
        def __init__(self):
            created.append(("copilot",))

        async def close(self):
            closed.append("copilot")

    class FakeResult:
        def __init__(self, payload):
            self._payload = payload

        def model_dump(self, *, mode):
            assert mode == "json"
            return self._payload

    class FakeAnswerService:
        def __init__(self, index, provider, **kwargs):
            self.provider = provider

        async def answer(self, question):
            expected = FakeOpenAI if provider_name == "openai" else FakeCopilot
            assert isinstance(self.provider, expected)
            return FakeResult({"question": question, "provider": provider_name})

    monkeypatch.setattr(service_provider, "OpenAIServiceProvider", FakeOpenAI)
    monkeypatch.setattr(answering, "LazyCopilotProvider", FakeCopilot)
    monkeypatch.setattr(cli, "AnswerService", FakeAnswerService)

    settings = (
        Settings(
            provider="openai",
            openai_url="https://owned.example/v1",
            openai_key="service-key",
            database_url=os.environ["PAPER_LENS_DATABASE_URL"],
        )
        if provider_name == "openai"
        else Settings(
            provider="copilot",
            database_url=os.environ["PAPER_LENS_DATABASE_URL"],
        )
    )
    payload = await cli._answer(
        object(),
        "What problem does AnglE solve?",
        "gpt-6.1-sol",
        "lexical",
        settings=settings,
    )
    assert payload == {"question": "What problem does AnglE solve?", "provider": provider_name}
    assert closed == [provider_name]
    if provider_name == "openai":
        assert created == [("openai", "https://owned.example/v1", "service-key")]
    else:
        assert created == [("copilot",)]


def test_demo_seed_is_idempotent_and_powers_stats_and_lexical_search(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PAPER_LENS_RELEASES", raising=False)
    database = str(tmp_path / "demo_seed.postgres")
    expected_chunks = sum(len(paper.passages) for paper in DEMO_PAPERS)

    assert main(["demo-seed", "--database", database]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "seeded"
    assert first["papers"] == len(DEMO_PAPERS)
    assert first["chunks"] == expected_chunks
    assert first["ready_commands"]

    # Re-running without --reset is idempotent.
    assert main(["demo-seed", "--database", database]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["papers"] == len(DEMO_PAPERS)
    assert second["chunks"] == expected_chunks

    assert main(["stats", "--database", database]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["papers"] == len(DEMO_PAPERS)
    assert stats["indexed_papers"] == len(DEMO_PAPERS)
    assert stats["chunks"] == expected_chunks

    assert main(["search", "cosine saturation", "--mode", "lexical", "--database", database]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert hits
    assert hits[0]["chunk"]["paper_id"] == "demo:2309.12871"

    # Insert an extra row and confirm --reset clears it.
    with retrieval.connect(database) as db:
        db.execute(
            "INSERT INTO corpus_meta VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            ("custom:marker", '"present"'),
        )
    assert main(["demo-seed", "--reset", "--database", database]) == 0
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["reset"] is True
    with retrieval.connect(database) as db:
        marker = db.execute("SELECT value FROM corpus_meta WHERE key='custom:marker'").fetchone()
    assert marker is None


@pytest.mark.parametrize(
    "arguments",
    [
        ["stats"],
        ["search", "retrieval", "--mode", "lexical"],
        ["ask", "What is RAG?", "--mode", "lexical"],
    ],
)
def test_uninitialized_database_returns_helpful_json_error(
    tmp_path, monkeypatch, capsys, arguments
):
    monkeypatch.delenv("PAPER_LENS_RELEASES", raising=False)
    monkeypatch.setenv("PAPER_LENS_PROVIDER", "copilot")
    database = str(tmp_path / "uninitialized.postgres")

    code = main([*arguments, "--database", database])
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    error = json.loads(captured.err)
    assert error == {
        "status": "failed",
        "error_class": "uninitialized_corpus",
        "message": UNINITIALIZED_CORPUS_MESSAGE,
    }


def test_cli_accepts_database_flag_without_environment_variable(tmp_path, monkeypatch, capsys):
    dsn = os.environ["PAPER_LENS_DATABASE_URL"]
    schema = retrieval.database_target(tmp_path / "envless.postgres").schema
    monkeypatch.delenv("PAPER_LENS_DATABASE_URL", raising=False)
    monkeypatch.delenv("PAPER_LENS_RELEASES", raising=False)
    monkeypatch.setenv("PAPER_LENS_SCHEMA", schema)

    assert main(["demo-seed", "--database", dsn]) == 0
    capsys.readouterr()
    assert main(["stats", "--database", dsn]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["papers"] == len(DEMO_PAPERS)
    assert "PAPER_LENS_DATABASE_URL" not in os.environ


def test_demo_seed_with_embeddings_builds_dense_snapshot(tmp_path):
    class FakeEncoder:
        paper_lens_identity = {
            "repository": "test/encoder",
            "revision": "demo-fixture",
            "artifacts": {
                "model.onnx": {
                    "sha256": hashlib.sha256(b"demo-weights").hexdigest(),
                    "bytes": 12,
                }
            },
        }

        def embed(self, texts, **kwargs):
            return [[1.0, 0.0] if "retrieval" in text.lower() else [0.0, 1.0] for text in texts]

    database = tmp_path / "nested" / "demo_dense.postgres"
    summary = seed_demo_corpus(database, with_embeddings=True, encoder=FakeEncoder())
    assert summary["embeddings"]["status"] == "built"
    index = retrieval.RetrievalIndex(database, encoder=FakeEncoder())
    try:
        assert index.stats()["dense"] == "ready"
        hits = index.search("retrieval", mode="dense", limit=3)
        assert len(hits) == 3
    finally:
        index.close()
