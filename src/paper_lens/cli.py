"""Local commands for the corpus, search, answers and evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .answering import AnswerService, LazyCopilotProvider
from .inference import InferenceError


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "corpus":
        from .ingest import main as ingest_main

        ingest_main(argv[1:])
        return 0
    if argv and argv[0] == "evaluate":
        from .evaluation import main as evaluate_main

        return evaluate_main(argv[1:]) or 0
    parser = argparse.ArgumentParser(
        description="Search research papers with source-linked answers."
    )
    parser.add_argument("--database", type=Path, default=Path("data/index/corpus.sqlite"))
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local browser application")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8090)
    search = commands.add_parser("search", help="Search without a generation call")
    search.add_argument("query")
    search.add_argument("--mode", choices=["bm25", "dense", "hybrid", "rerank"], default="hybrid")
    search.add_argument("--limit", type=int, default=8, choices=range(1, 51), metavar="1..50")
    ask = commands.add_parser("ask", help="Answer through authenticated Copilot CLI inference")
    ask.add_argument("question")
    ask.add_argument("--model", default=os.environ.get("PAPER_LENS_MODEL", "gpt-6.1-sol"))
    ask.add_argument("--mode", choices=["bm25", "dense", "hybrid", "rerank"], default="hybrid")
    commands.add_parser("stats", help="Show the actual indexed collection")
    options = parser.parse_args(argv)
    try:
        if options.command == "serve":
            import uvicorn

            from .app import create_app

            if options.host not in {"127.0.0.1", "localhost", "::1"}:
                parser.error(
                    "This Copilot-authenticated workstation demo binds to loopback only. "
                    "A public deployment requires separate service credentials and access control."
                )
            uvicorn.run(create_app(options.database), host=options.host, port=options.port)
            return 0
        from .retrieval import RetrievalIndex

        index = RetrievalIndex(options.database)
        try:
            if options.command == "stats":
                result: object = index.stats()
            elif options.command == "search":
                result = [
                    hit.model_dump(mode="json")
                    for hit in index.search(options.query, mode=options.mode, limit=options.limit)
                ]
            else:
                result = asyncio.run(_answer(index, options.question, options.model, options.mode))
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


async def _answer(index, question: str, model: str, mode: str) -> dict:
    provider = LazyCopilotProvider()
    try:
        return (
            await AnswerService(index, provider, model=model, mode=mode).answer(question)
        ).model_dump(mode="json")
    finally:
        await provider.close()
