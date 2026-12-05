import builtins
import sys
from types import SimpleNamespace

import pytest

from paper_lens import cli, retrieval
from paper_lens.cli import main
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
