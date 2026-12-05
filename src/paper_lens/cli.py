"""Local commands for the corpus, search, answers and evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from .answering import AnswerService, LazyCopilotProvider
from .defaults import SHIPPED_DEFAULTS
from .inference import InferenceError


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "corpus":
        try:
            from .ingest import main as ingest_main

            ingest_main(argv[1:])
            return 0
        except ModuleNotFoundError as error:
            if error.name != "pymupdf":
                raise
            print(
                json.dumps(
                    {
                        "status": "failed",
                        "error_class": "missing_corpus_dependency",
                        "message": "Install PDF ingestion support: uv sync --extra corpus",
                    }
                ),
                file=sys.stderr,
            )
            return 1
    if argv and argv[0] == "evaluate":
        from .evaluation import main as evaluate_main

        return evaluate_main(argv[1:]) or 0
    if argv and argv[0] == "quality":
        from .quality import main as quality_main

        return quality_main(argv[1:])
    if argv and argv[0] == "qualification-parity":
        from .qualification import parity_main

        return parity_main(argv[1:])
    if argv and argv[0] == "release":
        return _release(argv[1:])
    parser = argparse.ArgumentParser(
        description="Search research papers with source-linked answers."
    )
    parser.add_argument(
        "--database",
        default=os.getenv("PAPER_LENS_DATABASE_URL"),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local browser application")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8090)
    serve.add_argument("--releases", type=Path, default=os.getenv("PAPER_LENS_RELEASES"))
    serve.add_argument("--ssl-certfile", type=Path, default=os.getenv("PAPER_LENS_TLS_CERT"))
    serve.add_argument("--ssl-keyfile", type=Path, default=os.getenv("PAPER_LENS_TLS_KEY"))
    search = commands.add_parser("search", help="Search without a generation call")
    search.add_argument("query")
    search.add_argument(
        "--mode",
        choices=["lexical", "bm25", "dense", "hybrid", "rerank"],
        default=os.getenv("PAPER_LENS_RETRIEVAL_MODE", SHIPPED_DEFAULTS.mode),
    )
    search.add_argument("--limit", type=int, default=8, choices=range(1, 51), metavar="1..50")
    ask = commands.add_parser("ask", help="Answer through authenticated Copilot CLI inference")
    ask.add_argument("question")
    ask.add_argument("--model", default=os.environ.get("PAPER_LENS_MODEL", SHIPPED_DEFAULTS.model))
    ask.add_argument(
        "--mode",
        choices=["lexical", "bm25", "dense", "hybrid", "rerank"],
        default=os.getenv("PAPER_LENS_RETRIEVAL_MODE", SHIPPED_DEFAULTS.mode),
    )
    ask.add_argument("--pipeline", choices=["flat", "adaptive"], default=SHIPPED_DEFAULTS.pipeline)
    ask.add_argument(
        "--review-model",
        default=os.getenv("PAPER_LENS_REVIEW_MODEL", SHIPPED_DEFAULTS.review_model),
    )
    commands.add_parser("stats", help="Show the actual indexed collection")
    options = parser.parse_args(argv)
    if not options.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    try:
        if options.command == "serve":
            import uvicorn

            from .app import create_app
            from .operations import Settings

            config = Settings.from_env()
            if bool(options.ssl_certfile) != bool(options.ssl_keyfile):
                parser.error("Provide both TLS certificate and private key")
            if options.host not in {"127.0.0.1", "localhost", "::1"} and config.mode != "service":
                parser.error(
                    "This Copilot-authenticated workstation demo binds to loopback only. "
                    "A public deployment requires separate service credentials and access control."
                )
            if options.host not in {"127.0.0.1", "localhost", "::1"} and not options.ssl_certfile:
                parser.error(
                    "Non-loopback service requires TLS certificate/key. "
                    "Behind a TLS proxy, bind this process to loopback."
                )
            if options.releases is not None:
                os.environ["PAPER_LENS_RELEASES"] = str(options.releases)
            uvicorn.run(
                create_app(options.database),
                host=options.host,
                port=options.port,
                ssl_certfile=str(options.ssl_certfile) if options.ssl_certfile else None,
                ssl_keyfile=str(options.ssl_keyfile) if options.ssl_keyfile else None,
            )
            return 0
        from .operations import Settings
        from .releases import ReleaseIndex
        from .retrieval import RetrievalIndex

        root = os.getenv("PAPER_LENS_RELEASES")
        Settings.from_env()
        index: Any = ReleaseIndex(root) if root else RetrievalIndex(options.database)
        try:
            if options.command == "stats":
                result: object = index.stats()
            elif options.command == "search":
                result = [
                    hit.model_dump(mode="json")
                    for hit in index.search(options.query, mode=options.mode, limit=options.limit)
                ]
            else:
                result = asyncio.run(
                    _answer(
                        index,
                        options.question,
                        options.model,
                        options.mode,
                        pipeline=options.pipeline,
                        review_model=options.review_model,
                    )
                )
            print(json.dumps(result, indent=2, ensure_ascii=True))
            return 0
        finally:
            index.close()
    except (InferenceError, ValueError, OSError, RuntimeError) as error:
        detail = (
            error.to_dict()
            if isinstance(error, InferenceError)
            else {"status": "failed", "error_class": type(error).__name__, "message": str(error)}
        )
        print(json.dumps(detail, ensure_ascii=True), file=sys.stderr)
        return 1


async def _answer(
    index,
    question: str,
    model: str,
    mode: str,
    *,
    pipeline: str = "adaptive",
    review_model: str | None = None,
) -> dict:
    provider = LazyCopilotProvider()
    try:
        return (
            await AnswerService(
                index,
                provider,
                model=model,
                mode=mode,
                pipeline=pipeline,
                review_model=review_model,
            ).answer(question)
        ).model_dump(mode="json")
    finally:
        await provider.close()


def _release(argv: list[str]) -> int:
    from .releases import (
        activate_release,
        create_release,
        list_releases,
        resolve_active,
        rollback_release,
        verify_release,
    )

    parser = argparse.ArgumentParser(
        description="Publish, activate or roll back verified corpus bundles."
    )
    parser.add_argument(
        "command", choices=["publish", "verify", "list", "activate", "rollback", "active"]
    )
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("PAPER_LENS_RELEASES", "data/releases"))
    )
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    parser.add_argument("--release-id")
    parser.add_argument("--activate", action="store_true")
    options = parser.parse_args(argv)
    if options.command == "publish" and not options.database:
        parser.error("publish requires --database or PAPER_LENS_DATABASE_URL")
    try:
        if options.command == "list":
            result: object = list_releases(options.root)
        elif options.command == "active":
            result = resolve_active(options.root).provenance
        elif options.command == "rollback":
            result = rollback_release(options.root).provenance
        elif options.command == "publish":
            result = create_release(
                options.root,
                options.database,
                release_id=options.release_id,
                activate=options.activate,
            ).provenance
        else:
            if not options.release_id:
                parser.error("--release-id is required for verification or activation")
            operation = activate_release if options.command == "activate" else verify_release
            result = operation(options.root, options.release_id).provenance
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(
            json.dumps(
                {"status": "failed", "error_class": type(error).__name__, "message": str(error)}
            ),
            file=sys.stderr,
        )
        return 1
