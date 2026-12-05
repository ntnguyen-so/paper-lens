"""Local evidence-first API and a small same-origin web client."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from paper_lens.defaults import SHIPPED_DEFAULTS, RetrievalMode
from paper_lens.inference import InferenceError
from paper_lens.models import AnswerResult
from paper_lens.operations import (
    Controls,
    Operations,
    Settings,
    fail,
    request_id_context,
    unknown_usage_calls,
    usage_totals,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
PaperID = Annotated[str, StringConstraints(min_length=1, max_length=100)]
Mode = RetrievalMode
DEFAULT_MODE: Mode = SHIPPED_DEFAULTS.mode
WEB = Path(__file__).parent / "web"
logger = logging.getLogger(__name__)
SCOPE = (
    "A curated local collection of license-eligible AI/ML papers. "
    "Multi-paper answers may miss relevant findings. Review the cited passages "
    "and original papers."
)


def _validate_answer_contract(result: AnswerResult) -> None:
    if result.answer.status == "insufficient_evidence":
        if result.answer.claims or not result.answer.missing_evidence.strip():
            raise InferenceError("invalid_abstention", "Missing evidence must be explained")
        if result.answer.short_answer not in {"", "unanswerable"}:
            raise InferenceError(
                "invalid_abstention", "An abstention cannot contain a factual short answer"
            )
        return
    if not result.answer.claims or any(not claim.citations for claim in result.answer.claims):
        raise InferenceError("invalid_citations", "An answer requires source-linked claims")
    source_ids = {source.chunk.id for source in result.sources}
    if any(
        citation not in source_ids for claim in result.answer.claims for citation in claim.citations
    ):
        raise InferenceError("invalid_citations", "Answer cited an unavailable source")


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


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=512)


def create_app(
    database: Path | str | None = None,
    *,
    index: Any = None,
    service: Any = None,
    settings: Settings | None = None,
) -> FastAPI:
    config = settings or Settings.from_env()
    configured_mode = os.getenv("PAPER_LENS_RETRIEVAL_MODE", DEFAULT_MODE)
    if configured_mode not in {"bm25", "dense", "hybrid", "rerank"}:
        raise ValueError("Invalid PAPER_LENS_RETRIEVAL_MODE")
    default_mode = cast(Mode, configured_mode)
    operations = Operations(config)
    if database is None:
        database = os.getenv("PAPER_LENS_DATABASE") or Path("data", "index", "corpus.sqlite")
    database_path = Path(database)
    releases = os.getenv("PAPER_LENS_RELEASES") if index is None else None
    releases_root = Path(releases).resolve() if releases else None
    if config.metrics_path.resolve() == database_path.resolve():
        raise ValueError("Metrics storage must be separate from the corpus database")
    if releases_root is not None and config.metrics_path.resolve().is_relative_to(releases_root):
        raise ValueError("Metrics storage must remain outside the release store")
    owned_index = index is None
    owned_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # A stable root-level lock also covers workers straddling a pointer switch.
        operations.start(releases_root / ".paper-lens" if releases_root else database_path)
        if app.state.index is None and (releases_root is not None or database_path.is_file()):
            candidate: Any = None
            try:
                if releases_root is not None:
                    from paper_lens.releases import ReleaseIndex

                    candidate = ReleaseIndex(releases_root)
                    candidate.stats()
                else:
                    from paper_lens.retrieval import RetrievalIndex

                    candidate = RetrievalIndex(database_path)
                app.state.index = candidate
            except Exception as error:
                # Missing or incomplete corpus must not hide the UI or prevent diagnostics.
                app.state.index = None
                log_failure("corpus_open_failed", error)
                if candidate is not None:
                    try:
                        candidate.close()
                    except Exception as cleanup_error:
                        log_failure("corpus_cleanup_failed", cleanup_error)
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
                try:
                    if owned_index and app.state.index is not None:
                        app.state.index.close()
                finally:
                    await operations.close()

    app = FastAPI(title="Paper Lens", lifespan=lifespan)
    app.state.index = index
    app.state.service = service
    app.state.provider = None
    app.state.generator_ready = False
    app.state.provider_observed = None
    app.state.operations = operations
    app.add_middleware(Controls, operations=operations)

    def collect_usage(request: Request, receipt: Any, audit: dict | None = None) -> None:
        if not isinstance(receipt, dict) or not receipt.get("calls"):
            receipt = audit if audit is not None else receipt
        request.state.usage = usage_totals(receipt)
        request.state.unknown_usage_calls = unknown_usage_calls(receipt)

    def log_failure(
        event: str,
        error: Exception,
        request: Request | None = None,
        audit: dict | None = None,
    ) -> None:
        if request is not None:
            collect_usage(request, getattr(error, "receipt", None), audit)
        logger.error(
            json.dumps(
                {
                    "event": event,
                    "error_type": type(error).__name__,
                    "request_id": request.state.request_id if request else request_id_context.get(),
                }
            )
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _error: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "detail": {"code": "invalid_input", "message": "Check request fields and limits."}
            },
        )

    @app.get("/api/session")
    def session(request: Request):
        return {
            "mode": config.mode,
            "authenticated": request.state.principal != "anonymous",
            "csrf_token": getattr(request.state, "csrf", None),
        }

    @app.post("/api/session")
    async def login(body: LoginRequest, request: Request):
        session_id, csrf = operations.login(body.token)
        previous = getattr(request.state, "session_id", None)
        if previous:
            operations.sessions.pop(previous, None)
        response = JSONResponse({"authenticated": True, "csrf_token": csrf})
        response.set_cookie(
            operations.cookie_name,
            session_id,
            max_age=config.session_seconds,
            httponly=True,
            secure=config.mode == "service",
            samesite="strict",
            path="/",
        )
        return response

    @app.delete("/api/session")
    async def logout(request: Request):
        operations.sessions.pop(getattr(request.state, "session_id", ""), None)
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(
            operations.cookie_name,
            secure=config.mode == "service",
            httponly=True,
            samesite="strict",
            path="/",
        )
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
        except Exception as error:
            log_failure("corpus_stats_failed", error)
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
        configured = (
            not owned_service
            or config.provider == "openai"
            or bool(
                shutil.which(executable or "copilot")
                or (
                    not executable
                    and Path("runtime", "tools", "cli-1.0.112", "copilot.exe").is_file()
                )
            )
        )
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "mode": config.mode,
                "status": "ready"
                if ready
                and configured
                and (app.state.provider_observed is None or app.state.generator_ready)
                else "degraded",
                "corpus": {"ready": ready, **counts},
                "generator": {
                    "configured": configured,
                    "ready": app.state.generator_ready,
                    "provider": config.provider,
                    "last_observed": app.state.provider_observed,
                    "model": os.getenv("PAPER_LENS_MODEL", SHIPPED_DEFAULTS.model),
                    "note": "Configured is local configuration only. Last observation is a "
                    "generation attempt, not a fresh provider probe. Health spends no inference.",
                },
                "scope": SCOPE,
            },
        )

    @app.get("/api/ready")
    def readiness():
        response = health()
        data = json.loads(response.body)
        configured = data["generator"]["configured"]
        ready = data["corpus"]["ready"] and configured
        if app.state.provider_observed is not None and not app.state.generator_ready:
            ready = False
        return JSONResponse(
            {
                "ready": ready,
                "provider_probe": "not_performed",
                "last_observed": app.state.provider_observed,
            },
            status_code=200 if ready else 503,
        )

    @app.get("/api/metrics")
    async def metrics():
        return {
            **await asyncio.to_thread(operations.metrics.snapshot),
            "admission": {
                "active": operations.admission.active,
                "queued": operations.admission.total - operations.admission.active,
            },
        }

    @app.get("/api/stats")
    def get_stats():
        return {**stats(), "scope": SCOPE}

    @app.get("/api/papers")
    def papers(limit: int = Query(50, ge=1, le=100), offset: int = Query(0, ge=0)):
        try:
            return corpus().list_papers(limit=limit, offset=offset)
        except HTTPException:
            raise
        except Exception as error:
            log_failure("corpus_list_failed", error)
            raise fail(503, "corpus_unavailable", "The paper collection cannot be read.") from None

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=4000)],
        mode: Mode = default_mode,
        limit: int = Query(8, ge=1, le=20),
    ):
        if not q.strip():
            raise fail(422, "invalid_input", "Enter a search question.")
        try:
            return corpus().search(q.strip(), mode=mode, limit=limit)
        except HTTPException:
            raise
        except Exception as error:
            log_failure("search_failed", error)
            raise fail(
                503,
                "search_unavailable",
                "Search is unavailable. Try BM25 search or rebuild index.",
            ) from None

    @app.get("/api/chunks/{chunk_id}")
    def chunk(
        chunk_id: Annotated[str, Field(min_length=1, max_length=200)],
        release_id: Annotated[
            str | None,
            Query(min_length=1, max_length=96, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$"),
        ] = None,
    ):
        try:
            getter = corpus().get_chunk
            if release_id is None:
                result = getter(chunk_id)
            else:
                try:
                    parameter = inspect.signature(getter).parameters.get("release_id")
                except (TypeError, ValueError):
                    parameter = None
                if parameter is None or parameter.kind not in {
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                }:
                    raise fail(
                        409,
                        "historical_evidence_unavailable",
                        "This index does not support archived evidence. No current-source fallback "
                        "was performed.",
                    )
                result = getter(chunk_id, release_id=release_id)
        except HTTPException:
            raise
        except Exception as error:
            log_failure("corpus_chunk_failed", error)
            raise fail(503, "corpus_unavailable", "Evidence cannot be read.") from None
        if result is None:
            raise fail(404, "source_not_found", "This evidence passage was not found.")
        return result

    @app.post("/api/ask", response_model=AnswerResult)
    async def ask(body: AskRequest, request: Request):
        corpus()
        async with operations.admission.enter(request.state.principal):
            await asyncio.to_thread(operations.reserve_ask, request.state.principal)
            if app.state.service is None:
                provider: Any = None
                try:
                    from paper_lens.answering import AnswerService, LazyCopilotProvider

                    if config.provider == "openai":
                        from paper_lens.service_provider import OpenAIServiceProvider

                        provider = OpenAIServiceProvider(config.openai_url, config.openai_key)
                    else:
                        provider = LazyCopilotProvider()
                    answer_service = AnswerService(
                        app.state.index,
                        provider,
                        model=os.getenv("PAPER_LENS_MODEL", SHIPPED_DEFAULTS.model),
                        mode=default_mode,
                        pipeline=SHIPPED_DEFAULTS.pipeline,
                        review_model=os.getenv(
                            "PAPER_LENS_REVIEW_MODEL", SHIPPED_DEFAULTS.review_model
                        ),
                    )
                    app.state.provider, app.state.service = provider, answer_service
                except Exception as error:
                    log_failure("generator_setup_failed", error, request)
                    if provider is not None:
                        try:
                            await provider.close()
                        except Exception as cleanup_error:
                            log_failure("generator_cleanup_failed", cleanup_error, request)
                    raise fail(
                        503,
                        "generator_unavailable",
                        "Generation unavailable. Check provider configuration.",
                    ) from None
            audit: dict = {}
            try:
                options: dict[str, Any] = {
                    "history": [turn.model_dump() for turn in body.history],
                    "paper_ids": body.paper_ids,
                    **({"mode": body.mode} if body.mode is not None else {}),
                }
                # Preserve the small legacy fake/service injection interface.
                parameters = inspect.signature(app.state.service.answer).parameters
                if "audit" in parameters or any(
                    item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()
                ):
                    options["audit"] = audit
                result = await asyncio.wait_for(
                    app.state.service.answer(body.question, **options),
                    timeout=config.answer_timeout,
                )
                result = AnswerResult.model_validate(result)
                _validate_answer_contract(result)
                if result.receipt.get("calls"):
                    app.state.generator_ready = True
                    review_failed = (
                        result.receipt.get("review", {}).get("decision") == "review_failed"
                    )
                    app.state.provider_observed = (
                        {
                            "at": time.time(),
                            "success": False,
                            "kind": "output_validation",
                            "error_code": result.receipt["review"].get(
                                "error_code", "invalid_review"
                            ),
                        }
                        if review_failed
                        else {
                            "at": time.time(),
                            "success": True,
                            "kind": "generation_attempt",
                        }
                    )
                collect_usage(request, result.receipt, audit)
                return result
            except asyncio.CancelledError:
                collect_usage(request, None, audit)
                raise
            except TimeoutError as error:
                log_failure("generation_timeout", error, request, audit)
                app.state.generator_ready = False
                app.state.provider_observed = {
                    "at": time.time(),
                    "success": False,
                    "kind": "generation_attempt",
                }
                raise fail(
                    504, "generation_timeout", "Generation timed out. Please retry."
                ) from None
            except (ConnectionError, FileNotFoundError) as error:
                log_failure("generator_unavailable", error, request, audit)
                app.state.generator_ready = False
                app.state.provider_observed = {
                    "at": time.time(),
                    "success": False,
                    "kind": "generation_attempt",
                }
                raise fail(
                    503,
                    "generator_unavailable",
                    "The configured provider is unavailable.",
                ) from None
            except InferenceError as error:
                if error.code == "timeout":
                    status_code, code, message = (
                        504,
                        "generation_timeout",
                        "Generation timed out. Please retry.",
                    )
                elif error.code == "provider_unavailable":
                    status_code, code, message = (
                        503,
                        "generator_unavailable",
                        "The configured provider is unavailable.",
                    )
                elif error.code == "context_limit":
                    status_code, code, message = (
                        503,
                        "evidence_unavailable",
                        "Matching passages exceed the evidence budget. Rebuild bounded passages.",
                    )
                else:
                    status_code, code, message = (
                        502,
                        "generation_failed",
                        "The generator could not return a validated answer. Please retry.",
                    )
                log_failure(code, error, request, audit)
                content_failure = error.code in {
                    "malformed_json",
                    "schema_violation",
                    "invalid_support",
                    "invalid_review",
                    "invalid_citations",
                    "invalid_abstention",
                    "invalid_query",
                    "invalid_plan",
                    "output_limit",
                    "incomplete_response",
                }
                # Rejected model content does not make the provider unreachable.
                if error.code != "context_limit":
                    app.state.generator_ready = content_failure
                    app.state.provider_observed = {
                        "at": time.time(),
                        "success": False,
                        "kind": "output_validation" if content_failure else "generation_attempt",
                        "error_code": error.code,
                    }
                raise fail(status_code, code, message) from None
            except Exception as error:
                log_failure("generation_failed", error, request, audit)
                app.state.generator_ready = False
                app.state.provider_observed = {
                    "at": time.time(),
                    "success": False,
                    "kind": "generation_attempt",
                }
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
