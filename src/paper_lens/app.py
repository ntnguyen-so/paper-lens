"""Local evidence-first API and a small same-origin web client."""

from __future__ import annotations

import asyncio
import inspect
import os
import shutil
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from paper_lens.models import AnswerResult

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
PaperID = Annotated[str, StringConstraints(min_length=1, max_length=100)]
Mode = Literal["bm25", "dense", "hybrid", "rerank"]
DEFAULT_MODE: Mode = "bm25"
WEB = Path(__file__).parent / "web"
MAX_BODY = 32_768
SCOPE = (
    "A curated local collection of license-eligible AI/ML papers. "
    "Answers use indexed passages, not a live web search."
)


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: Text


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Text
    history: list[Turn] = Field(default_factory=list, max_length=4)
    paper_ids: list[PaperID] | None = Field(default=None, max_length=10)
    mode: Mode | None = None


class RequestBounds:
    """Bound even chunked requests before JSON decoding; never buffer a huge body."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        try:
            length = int(headers.get(b"content-length", b"0"))
        except ValueError:
            await JSONResponse(
                {"detail": {"code": "invalid_content_length", "message": "Invalid request size."}},
                status_code=400,
            )(scope, receive, send)
            return
        body = bytearray()
        if length <= MAX_BODY:
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > MAX_BODY or not message.get("more_body", False):
                    break
        if length > MAX_BODY or len(body) > MAX_BODY:
            await JSONResponse(
                {"detail": {"code": "request_too_large", "message": "Request exceeds 32 KiB."}},
                status_code=413,
            )(scope, receive, send)
            return
        delivered = False

        async def replay() -> dict:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})


def create_app(
    database: Path | str | None = None, *, index: Any = None, service: Any = None
) -> FastAPI:
    if database is None:
        database = os.getenv("PAPER_LENS_DATABASE") or Path("data", "index", "corpus.sqlite")
    database_path = Path(database)
    owned_index = index is None
    owned_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.index is None and database_path.is_file():
            try:
                from paper_lens.retrieval import RetrievalIndex

                app.state.index = RetrievalIndex(database_path)
            except Exception:
                # Missing or incomplete corpus must not hide the UI or prevent diagnostics.
                app.state.index = None
        try:
            yield
        finally:
            try:
                if app.state.provider is not None:
                    await app.state.provider.close()
                if owned_service and app.state.service is not None:
                    closer = getattr(app.state.service, "aclose", None)
                    if closer:
                        result = closer()
                        if inspect.isawaitable(result):
                            await result
            finally:
                if owned_index and app.state.index is not None:
                    app.state.index.close()

    app = FastAPI(title="Paper Lens", lifespan=lifespan)
    app.state.index = index
    app.state.service = service
    app.state.provider = None
    app.state.generator_ready = service is not None
    app.state.answer_slot = asyncio.Semaphore(1)
    app.state.read_requests = deque()
    app.state.ask_requests = deque()
    app.add_middleware(RequestBounds)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": {"code": "invalid_input", "message": "Check request fields and limits."}
            },
        )

    @app.middleware("http")
    async def controls(request: Request, call_next):
        if request.url.path.startswith("/api/"):
            is_ask = request.url.path == "/api/ask"
            queue = app.state.ask_requests if is_ask else app.state.read_requests
            now = time.monotonic()
            while queue and queue[0] <= now - 60:
                queue.popleft()
            if len(queue) >= (20 if is_ask else 120):
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": "60"},
                    content={
                        "detail": {
                            "code": "rate_limited",
                            "message": "Too many requests. Try shortly.",
                        }
                    },
                )
            queue.append(now)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    def corpus():
        if app.state.index is None:
            raise fail(503, "corpus_unavailable", "No readable index. Build the corpus first.")
        return app.state.index

    def stats():
        try:
            return corpus().stats()
        except HTTPException:
            raise
        except Exception:
            raise fail(503, "corpus_unavailable", "The corpus index cannot be read.") from None

    @app.get("/api/health")
    def health():
        try:
            counts = stats()
            ready = bool(
                counts.get("chunks", counts.get("chunk_count", counts.get("indexed_chunks", 0)))
            )
        except HTTPException:
            counts, ready = {}, False
        executable = os.getenv("PAPER_LENS_COPILOT")
        configured = not owned_service or bool(
            shutil.which(executable or "copilot")
            or (not executable and Path("runtime", "tools", "cli-1.0.112", "copilot.exe").is_file())
        )
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ready" if ready and app.state.generator_ready else "degraded",
                "corpus": {"ready": ready, **counts},
                "generator": {
                    "configured": configured,
                    "ready": app.state.generator_ready,
                    "model": os.getenv("PAPER_LENS_MODEL", "gpt-6.1-sol"),
                    "note": "Generation is checked on request; search works without it.",
                },
                "scope": SCOPE,
            },
        )

    @app.get("/api/stats")
    def get_stats():
        return {**stats(), "scope": SCOPE}

    @app.get("/api/papers")
    def papers(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        try:
            return corpus().list_papers(limit=limit, offset=offset)
        except HTTPException:
            raise
        except Exception:
            raise fail(503, "corpus_unavailable", "The paper collection cannot be read.") from None

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=4000)],
        mode: Mode = DEFAULT_MODE,
        limit: int = Query(8, ge=1, le=20),
    ):
        if not q.strip():
            raise fail(422, "invalid_input", "Enter a search question.")
        try:
            return corpus().search(q.strip(), mode=mode, limit=limit)
        except HTTPException:
            raise
        except Exception:
            raise fail(
                503,
                "search_unavailable",
                "Search is unavailable. Try BM25 search or rebuild index.",
            ) from None

    @app.get("/api/chunks/{chunk_id}")
    def chunk(chunk_id: Annotated[str, Field(min_length=1, max_length=200)]):
        try:
            result = corpus().get_chunk(chunk_id)
        except HTTPException:
            raise
        except Exception:
            raise fail(503, "corpus_unavailable", "Evidence cannot be read.") from None
        if result is None:
            raise fail(404, "source_not_found", "This evidence passage was not found.")
        return result

    @app.post("/api/ask", response_model=AnswerResult)
    async def ask(body: AskRequest):
        corpus()
        slot = app.state.answer_slot
        if slot.locked():
            raise fail(429, "answer_busy", "Another answer is running. Please try shortly.")
        async with slot:
            if app.state.service is None:
                try:
                    from paper_lens.answering import AnswerService, LazyCopilotProvider

                    app.state.provider = LazyCopilotProvider()
                    app.state.service = AnswerService(
                        app.state.index,
                        app.state.provider,
                        model=os.getenv("PAPER_LENS_MODEL", "gpt-6.1-sol"),
                        mode=os.getenv("PAPER_LENS_RETRIEVAL_MODE", DEFAULT_MODE),
                    )
                except Exception:
                    raise fail(
                        503,
                        "generator_unavailable",
                        "Generation unavailable. Check Copilot authentication and model settings.",
                    ) from None
            try:
                result = await asyncio.wait_for(
                    app.state.service.answer(
                        body.question,
                        history=[turn.model_dump() for turn in body.history],
                        paper_ids=body.paper_ids,
                        **({"mode": body.mode} if body.mode is not None else {}),
                    ),
                    timeout=120,
                )
                result = AnswerResult.model_validate(result)
                app.state.generator_ready = not owned_service or bool(result.receipt.get("calls"))
                return result
            except TimeoutError:
                app.state.generator_ready = False
                raise fail(
                    504, "generation_timeout", "Generation timed out. Please retry."
                ) from None
            except (ConnectionError, FileNotFoundError):
                app.state.generator_ready = False
                raise fail(
                    503,
                    "generator_unavailable",
                    "Copilot is unavailable. Check local authentication.",
                ) from None
            except Exception:
                app.state.generator_ready = False
                raise fail(
                    502,
                    "generation_failed",
                    "The generator could not return a validated answer. Please retry.",
                ) from None

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return RedirectResponse("/static/favicon.svg", status_code=308)

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
