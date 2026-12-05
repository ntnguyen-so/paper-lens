"""Single-process admission, local authentication, and bounded operational telemetry.

Service deployments require one worker, a dedicated provider account, native TLS
or a trusted TLS proxy, and the same configured store path for every process.
No forwarded headers participate in authentication or origin checks.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import queue
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from collections.abc import MutableMapping
from contextlib import asynccontextmanager, closing
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)
request_id_context: ContextVar[str | None] = ContextVar("paper_lens_request_id", default=None)
COOKIE = "__Host-paper_lens_session"
MAX_BODY = 32_768
SECURITY_HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "content-security-policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "cache-control": "no-store",
}


def fail(status: int, code: str, message: str) -> HTTPException:
    headers = {"Retry-After": "60"} if status == 429 else None
    return HTTPException(status, detail={"code": code, "message": message}, headers=headers)


def usage_totals(receipt: Any) -> tuple[int | None, int | None]:
    """Normalize documented transport usage, preserving unreported counts as NULL."""
    counts: list[int | None] = [None, None]
    if not isinstance(receipt, dict) or not isinstance(receipt.get("calls"), list):
        return None, None
    for call in receipt["calls"]:
        if not isinstance(call, dict):
            continue
        usage = call.get("usage")
        for item in usage if isinstance(usage, list) else [usage]:
            if not isinstance(item, dict):
                continue
            for position, names in enumerate(
                (
                    ("prompt_tokens", "inputTokens", "input_tokens"),
                    ("completion_tokens", "outputTokens", "output_tokens"),
                )
            ):
                value = next((item[name] for name in names if name in item), None)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and 0 <= value <= 10**9
                    and float(value).is_integer()
                ):
                    counts[position] = (counts[position] or 0) + int(value)
    return counts[0], counts[1]


def unknown_usage_calls(receipt: Any) -> int | None:
    """Count missing usage except explicitly undispatched attempts; NULL means no ledger."""
    if not isinstance(receipt, dict) or not isinstance(receipt.get("calls"), list):
        return None
    return sum(
        None in usage_totals({"calls": [call]})
        for call in receipt["calls"]
        if not isinstance(call, dict) or call.get("dispatched") is not False
    )


@dataclass(frozen=True)
class Settings:
    mode: str = "demo"
    provider: str = "copilot"
    origin: str = ""
    tokens: dict[str, str] = field(default_factory=dict, repr=False)
    concurrency: int = 1
    queue_size: int = 4
    principal_pending: int = 2
    ask_per_minute: int = 20
    ask_per_day: int = 100
    read_per_minute: int = 120
    queue_timeout: float = 10
    answer_timeout: float = 120
    body_timeout: float = 10
    session_seconds: int = 3600
    max_sessions: int = 256
    metrics_path: Path = Path("runtime", "operations.sqlite")
    metrics_queue: int = 1024
    metrics_rows: int = 50_000
    openai_url: str = ""
    openai_key: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if self.mode not in {"demo", "service"} or self.provider not in {"copilot", "openai"}:
            raise ValueError("Invalid Paper Lens mode or provider")
        for value in (
            self.concurrency,
            self.principal_pending,
            self.ask_per_minute,
            self.ask_per_day,
            self.read_per_minute,
            self.session_seconds,
            self.max_sessions,
            self.metrics_queue,
            self.metrics_rows,
        ):
            if not 1 <= value <= 1_000_000:
                raise ValueError("Operational limits must be positive and bounded")
        if not 0 <= self.queue_size <= 1000 or self.concurrency > 32:
            raise ValueError("Admission capacity exceeds supported bounds")
        if any(
            not 0 < value <= 600
            for value in (
                self.queue_timeout,
                self.answer_timeout,
                self.body_timeout,
            )
        ):
            raise ValueError("Timeouts must be between zero and 600 seconds")
        if self.session_seconds > 86400 or self.max_sessions > 4096:
            raise ValueError("Session lifetime/capacity is too large")
        if (
            len(self.tokens) > 1000
            or any(
                not isinstance(name, str)
                or not name
                or len(name) > 100
                or not isinstance(token, str)
                or not 32 <= len(token) <= 512
                for name, token in self.tokens.items()
            )
            or len(set(self.tokens.values())) != len(self.tokens)
        ):
            raise ValueError("Use unique 32-512 character tokens for at most 1000 principals")
        if self.mode == "service":
            parsed = urlsplit(self.origin)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Service mode requires PAPER_LENS_ORIGIN=https://host[:port]")
            if not self.tokens:
                raise ValueError("Service mode requires principal API tokens")
            if self.provider != "openai":
                raise ValueError("Service mode cannot expose the owner's local Copilot login")
        if self.provider == "openai":
            parsed = urlsplit(self.openai_url)
            if (
                parsed.scheme != "https"
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or not self.openai_key
            ):
                raise ValueError("OpenAI provider requires an owned HTTPS endpoint and API key")
        if any(os.getenv(name, "1") != "1" for name in ("WEB_CONCURRENCY", "UVICORN_WORKERS")):
            raise ValueError("Paper Lens supports exactly one worker per corpus")

    @classmethod
    def from_env(cls) -> Settings:
        values: dict[str, Any] = {}
        for name in cls.__dataclass_fields__:
            raw = os.getenv(f"PAPER_LENS_{name.upper()}")
            if raw is None:
                continue
            if name == "tokens":
                values[name] = json.loads(raw)
                if not isinstance(values[name], dict):
                    raise ValueError("PAPER_LENS_TOKENS must be a principal-to-token JSON object")
            elif name == "metrics_path":
                values[name] = Path(raw)
            elif name in {"queue_timeout", "answer_timeout", "body_timeout"}:
                values[name] = float(raw)
            elif name in {
                "concurrency",
                "queue_size",
                "principal_pending",
                "ask_per_minute",
                "ask_per_day",
                "read_per_minute",
                "session_seconds",
                "max_sessions",
                "metrics_queue",
                "metrics_rows",
            }:
                values[name] = int(raw)
            else:
                values[name] = raw
        return cls(**values)


class Admission:
    """Atomic event-loop bookkeeping; waiting tasks and per-principal use are bounded."""

    def __init__(self, config: Settings):
        self.config = config
        self.slots = asyncio.Semaphore(config.concurrency)
        self.pending: dict[str, int] = defaultdict(int)
        self.total = 0
        self.active = 0

    @asynccontextmanager
    async def enter(self, principal: str):
        if self.pending[principal] >= self.config.principal_pending:
            raise fail(429, "principal_busy", "Your pending answer limit is reached.")
        if self.total >= self.config.concurrency + self.config.queue_size:
            raise fail(429, "answer_busy", "The answer queue is full. Try shortly.")
        self.pending[principal] += 1
        self.total += 1
        acquired = False
        try:
            try:
                await asyncio.wait_for(self.slots.acquire(), self.config.queue_timeout)
                acquired = True
            except TimeoutError:
                raise fail(503, "queue_timeout", "The answer queue wait expired.") from None
            self.active += 1
            yield
        finally:
            if acquired:
                self.active -= 1
                self.slots.release()
            self.total -= 1
            self.pending[principal] -= 1
            if not self.pending[principal]:
                del self.pending[principal]


class Metrics:
    """Drop rather than block the request path; SQLite is touched only by one thread."""

    def __init__(self, config: Settings):
        self.config = config
        self.items: queue.Queue[tuple | None] = queue.Queue(config.metrics_queue)
        self._counter_lock = threading.Lock()
        self._baseline_dropped = 0
        self._baseline_storage_failures = 0
        self._baseline_storage_unavailable = 0
        self._local_dropped = 0
        self._local_storage_failures = 0
        self._local_storage_unavailable = 0
        self._persisted_dropped = 0
        self._persisted_storage_failures = 0
        self._persisted_storage_unavailable = 0
        self._baseline_loaded = False
        self._storage_available: bool | None = None
        self._accepting = True
        self.failed = False
        self.thread: threading.Thread | None = None
        self.stop_at: float | None = None
        self.initialized = threading.Event()
        self._shutdown_requested = False

    @property
    def dropped(self) -> int:
        with self._counter_lock:
            return self._baseline_dropped + self._local_dropped

    @property
    def storage_write_failures(self) -> int:
        with self._counter_lock:
            return self._baseline_storage_failures + self._local_storage_failures

    @property
    def storage_unavailable_events(self) -> int:
        with self._counter_lock:
            return self._baseline_storage_unavailable + self._local_storage_unavailable

    def _note_dropped(self, count: int = 1) -> None:
        with self._counter_lock:
            self._local_dropped += count

    def _note_storage_failure(self) -> None:
        with self._counter_lock:
            self._local_storage_failures += 1
            self._storage_available = False
        self.failed = True

    def _note_storage_unavailable(self) -> None:
        with self._counter_lock:
            self._local_storage_unavailable += 1
            self._storage_available = False
        self.failed = True

    def _set_storage_available(self, available: bool) -> None:
        with self._counter_lock:
            self._storage_available = available
        if not available:
            self.failed = True

    def _counter_totals(self) -> tuple[int, int, int]:
        with self._counter_lock:
            return (
                self._baseline_dropped + self._local_dropped,
                self._baseline_storage_failures + self._local_storage_failures,
                self._baseline_storage_unavailable + self._local_storage_unavailable,
            )

    def _load_counter_baseline(self, connection: sqlite3.Connection) -> None:
        rows = dict(connection.execute("SELECT name,value FROM operations_counters"))
        with self._counter_lock:
            if not self._baseline_loaded:
                self._baseline_dropped = rows.get("request_metrics_dropped", 0)
                self._baseline_storage_failures = rows.get(
                    "request_metrics_storage_write_failures", 0
                )
                self._baseline_storage_unavailable = rows.get(
                    "request_metrics_storage_unavailable", 0
                )
                self._persisted_dropped = self._baseline_dropped
                self._persisted_storage_failures = self._baseline_storage_failures
                self._persisted_storage_unavailable = self._baseline_storage_unavailable
                self._baseline_loaded = True
                if self._baseline_storage_failures or self._baseline_storage_unavailable:
                    self.failed = True

    def _write_counters(self, connection: sqlite3.Connection) -> tuple[int, int, int]:
        dropped, storage_failures, storage_unavailable = self._counter_totals()
        connection.executemany(
            "INSERT INTO operations_counters(name,value) VALUES(?,?) "
            "ON CONFLICT(name) DO UPDATE SET value=MAX(value,excluded.value)",
            (
                ("request_metrics_dropped", dropped),
                ("request_metrics_storage_write_failures", storage_failures),
                ("request_metrics_storage_unavailable", storage_unavailable),
            ),
        )
        return dropped, storage_failures, storage_unavailable

    def _mark_counters_persisted(self, totals: tuple[int, int, int]) -> None:
        with self._counter_lock:
            self._persisted_dropped = max(self._persisted_dropped, totals[0])
            self._persisted_storage_failures = max(self._persisted_storage_failures, totals[1])
            self._persisted_storage_unavailable = max(
                self._persisted_storage_unavailable, totals[2]
            )
            self._storage_available = True

    def _counters_dirty(self) -> bool:
        with self._counter_lock:
            return (
                self._baseline_dropped + self._local_dropped > self._persisted_dropped
                or self._baseline_storage_failures + self._local_storage_failures
                > self._persisted_storage_failures
                or self._baseline_storage_unavailable + self._local_storage_unavailable
                > self._persisted_storage_unavailable
            )

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("Metrics worker is already running")
        if self.thread is not None:
            self._discard_buffered()
            self.items = queue.Queue(self.config.metrics_queue)
        self.stop_at = None
        self._shutdown_requested = False
        self._accepting = True
        self.initialized.clear()
        with self._counter_lock:
            self._storage_available = None
        self.thread = threading.Thread(target=self._run, name="paper-lens-metrics", daemon=True)
        self.thread.start()

    def record(self, item: tuple) -> None:
        if not self._accepting or self.thread is None:
            self._note_dropped()
            return
        if not self.thread.is_alive():
            self._note_dropped()
            return
        try:
            self.items.put_nowait(item)
        except queue.Full:
            self._note_dropped()

    def _initialize(self) -> sqlite3.Connection:
        deadline = time.monotonic() + 1
        while True:
            connection = sqlite3.connect(self.config.metrics_path, timeout=0.1)
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, "
                    "at REAL, request_id TEXT, route TEXT, principal TEXT, status INTEGER, "
                    "elapsed_ms REAL, input_tokens INTEGER, output_tokens INTEGER, "
                    "unknown_usage_calls INTEGER)"
                )
                columns = {row[1] for row in connection.execute("PRAGMA table_info(requests)")}
                if "unknown_usage_calls" not in columns:
                    connection.execute(
                        "ALTER TABLE requests ADD COLUMN unknown_usage_calls INTEGER"
                    )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS operations_counters ("
                    "name TEXT PRIMARY KEY, value INTEGER NOT NULL CHECK(value >= 0))"
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS daily_asks (principal TEXT NOT NULL, "
                    "day TEXT NOT NULL, used INTEGER NOT NULL CHECK(used >= 0), "
                    "PRIMARY KEY(principal,day))"
                )
                self._load_counter_baseline(connection)
                totals = self._write_counters(connection)
                connection.commit()
                self._mark_counters_persisted(totals)
                self.initialized.set()
                return connection
            except sqlite3.Error as error:
                connection.close()
                busy = getattr(error, "sqlite_errorcode", 0) & 255
                if busy not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    raise
                if time.monotonic() >= deadline:
                    raise
                # First quota reservations can race the one-time WAL/schema setup.
                time.sleep(0.01)

    def _discard_buffered(self) -> None:
        dropped = 0
        while True:
            try:
                item = self.items.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                dropped += 1
            self.items.task_done()
        if dropped:
            self._note_dropped(dropped)

    def _persist_dirty_counters(self, connection: sqlite3.Connection) -> None:
        if not self._counters_dirty():
            return
        totals = self._write_counters(connection)
        connection.commit()
        self._mark_counters_persisted(totals)

    def _run(self) -> None:
        connection: sqlite3.Connection | None = None
        unavailable_logged = False
        try:
            while True:
                if self.stop_at is not None and time.monotonic() >= self.stop_at:
                    self._discard_buffered()
                    if connection is not None:
                        try:
                            self._persist_dirty_counters(connection)
                        except sqlite3.Error:
                            self._set_storage_available(False)
                    return
                if connection is None:
                    try:
                        self.config.metrics_path.parent.mkdir(parents=True, exist_ok=True)
                        connection = self._initialize()
                        unavailable_logged = False
                    except (OSError, sqlite3.Error):
                        if not unavailable_logged:
                            self._note_storage_unavailable()
                            logger.error('{"event":"metrics_unavailable"}')
                            unavailable_logged = True
                        else:
                            self._set_storage_available(False)
                        time.sleep(0.05)
                        continue
                try:
                    item = self.items.get(timeout=0.1)
                except queue.Empty:
                    try:
                        self._persist_dirty_counters(connection)
                    except sqlite3.Error:
                        connection.close()
                        connection = None
                        self._note_storage_unavailable()
                        unavailable_logged = True
                        logger.error('{"event":"metrics_unavailable"}')
                    continue
                try:
                    if item is None:
                        self._persist_dirty_counters(connection)
                        return
                    connection.execute(
                        "INSERT INTO requests (at,request_id,route,principal,status,elapsed_ms,"
                        "input_tokens,output_tokens,unknown_usage_calls) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        item,
                    )
                    connection.execute(
                        "DELETE FROM requests WHERE id <= "
                        "(SELECT COALESCE(MAX(id),0) - ? FROM requests)",
                        (self.config.metrics_rows,),
                    )
                    totals = self._write_counters(connection)
                    connection.commit()
                    self._mark_counters_persisted(totals)
                except sqlite3.Error:
                    try:
                        connection.rollback()
                    except sqlite3.Error:
                        connection.close()
                        connection = None
                    self._note_storage_failure()
                    logger.error('{"event":"metrics_write_failed"}')
                finally:
                    self.items.task_done()
        finally:
            self._accepting = False
            if connection is not None:
                connection.close()

    async def close(self) -> None:
        self._shutdown_requested = True
        self._accepting = False
        if self.thread is not None and self.thread.is_alive():
            self.stop_at = time.monotonic() + 2
            # Never wait forever if the storage thread failed with a saturated queue.
            deadline = self.stop_at
            while self.thread.is_alive() and time.monotonic() < deadline:
                try:
                    self.items.put_nowait(None)
                    break
                except queue.Full:
                    await asyncio.sleep(0.01)
            await asyncio.to_thread(self.thread.join, 3)

    def snapshot(self) -> dict:
        (
            memory_dropped,
            memory_storage_failures,
            memory_storage_unavailable,
        ) = self._counter_totals()
        with self._counter_lock:
            worker_available = self._storage_available
        worker_alive = self.thread is not None and self.thread.is_alive()
        worker_died = self.thread is not None and not worker_alive and not self._shutdown_requested
        result: dict[str, Any] = {
            "dropped": memory_dropped,
            "storage_write_failures": memory_storage_failures,
            "storage_unavailable_events": memory_storage_unavailable,
            "storage_failed": (
                self.failed or memory_storage_failures > 0 or memory_storage_unavailable > 0
            ),
            "storage_available": bool(worker_available),
            "worker_alive": worker_alive,
            "buffered": self.items.qsize(),
            "groups": [],
        }
        try:
            with closing(
                sqlite3.connect(
                    f"file:{self.config.metrics_path.resolve().as_posix()}?mode=ro",
                    uri=True,
                    timeout=0.1,
                )
            ) as connection:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name IN ('operations_counters','requests')"
                    )
                }
                counter_rows = (
                    dict(connection.execute("SELECT name,value FROM operations_counters"))
                    if "operations_counters" in tables
                    else {}
                )
                rows = []
                if "requests" in tables:
                    columns = {row[1] for row in connection.execute("PRAGMA table_info(requests)")}
                    usage_columns = (
                        "SUM(unknown_usage_calls),SUM(unknown_usage_calls IS NULL)"
                        if "unknown_usage_calls" in columns
                        else "NULL,COUNT(*)"
                    )
                    rows = connection.execute(
                        "SELECT route,status,COUNT(*),SUM(input_tokens),SUM(output_tokens),"
                        f"{usage_columns} FROM requests GROUP BY route,status"
                    ).fetchall()
            result["dropped"] = max(
                result["dropped"], counter_rows.get("request_metrics_dropped", 0)
            )
            result["storage_write_failures"] = max(
                result["storage_write_failures"],
                counter_rows.get("request_metrics_storage_write_failures", 0),
            )
            result["storage_unavailable_events"] = max(
                result["storage_unavailable_events"],
                counter_rows.get("request_metrics_storage_unavailable", 0),
            )
            if self.thread is None:
                result["storage_available"] = True
            elif not worker_alive:
                result["storage_available"] = False
            elif worker_available is None:
                result["storage_available"] = True
            else:
                result["storage_available"] = worker_available
            result["storage_failed"] = (
                result["storage_failed"]
                or worker_died
                or result["storage_write_failures"] > 0
                or result["storage_unavailable_events"] > 0
            )
            result["groups"] = [
                dict(
                    zip(
                        (
                            "route",
                            "status",
                            "requests",
                            "input_tokens",
                            "output_tokens",
                            "unknown_usage_calls",
                            "missing_call_ledgers",
                        ),
                        row,
                        strict=True,
                    )
                )
                for row in rows
            ]
        except sqlite3.Error:
            result["storage_failed"] = True
            result["storage_available"] = False
        return result


class Operations:
    def __init__(self, config: Settings):
        self.config = config
        self.cookie_name = COOKIE if config.mode == "service" else "paper_lens_session"
        self.admission = Admission(config)
        self.metrics = Metrics(config)
        self.sessions: dict[str, tuple[str, float, str]] = {}
        self.rates: dict[tuple[str, str], deque[float]] = {}
        self.lock: sqlite3.Connection | None = None

    def start(self, database: Path) -> None:
        if self.config.mode == "service":
            identity = hashlib.sha256(
                os.path.normcase(str(database.resolve())).encode()
            ).hexdigest()[:20]
            path = self.config.metrics_path.with_name(
                f"{self.config.metrics_path.name}.{identity}.service-lock"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            self.lock = sqlite3.connect(path, timeout=0, check_same_thread=False)
            try:
                self.lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.Error:
                self.lock.close()
                self.lock = None
                raise RuntimeError(
                    "Only one Paper Lens service process may own this corpus"
                ) from None
        self.metrics.start()

    async def close(self) -> None:
        await self.metrics.close()
        if self.lock is not None:
            self.lock.close()

    def reserve_ask(self, principal: str) -> None:
        """Durable UTC-day reservation. Call in a worker before constructing a provider.

        A committed reservation is never refunded, including cancellation, failed
        generation, and retrieval-only abstention. SQLite failure must never grant
        an unaccounted request. Metrics buffering is deliberately independent.
        """
        try:
            if self.metrics.thread is not None and not self.metrics.initialized.wait(1.5):
                raise TimeoutError("Operations storage did not initialize")
            self.config.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + 1
            while True:
                try:
                    with closing(
                        sqlite3.connect(self.config.metrics_path, timeout=0.25)
                    ) as connection:
                        with connection:
                            connection.execute("BEGIN IMMEDIATE")
                            connection.execute(
                                "CREATE TABLE IF NOT EXISTS daily_asks (principal TEXT NOT NULL, "
                                "day TEXT NOT NULL, used INTEGER NOT NULL CHECK(used >= 0), "
                                "PRIMARY KEY(principal,day))"
                            )
                            now = datetime.now(UTC)
                            day = now.date().isoformat()
                            identity = hashlib.sha256(principal.encode()).hexdigest()
                            connection.execute(
                                "INSERT INTO daily_asks(principal,day,used) VALUES(?,?,0) "
                                "ON CONFLICT(principal,day) DO NOTHING",
                                (identity, day),
                            )
                            updated = connection.execute(
                                "UPDATE daily_asks SET used=used+1 "
                                "WHERE principal=? AND day=? AND used<?",
                                (identity, day, self.config.ask_per_day),
                            )
                            if updated.rowcount != 1:
                                midnight = (now + timedelta(days=1)).replace(
                                    hour=0,
                                    minute=0,
                                    second=0,
                                    microsecond=0,
                                )
                                raise HTTPException(
                                    429,
                                    detail={
                                        "code": "daily_quota_exceeded",
                                        "message": (
                                            "Daily allowance reached. Resets at UTC midnight."
                                        ),
                                    },
                                    headers={
                                        "Retry-After": str(
                                            max(1, int((midnight - now).total_seconds()))
                                        )
                                    },
                                )
                            connection.execute(
                                "DELETE FROM daily_asks WHERE day<?",
                                ((now.date() - timedelta(days=7)).isoformat(),),
                            )
                    return
                except sqlite3.Error as error:
                    busy = getattr(error, "sqlite_errorcode", 0) & 255
                    if (
                        busy not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.01)
        except (OSError, sqlite3.Error) as error:
            logger.error(
                json.dumps(
                    {
                        "event": "quota_storage_unavailable",
                        "error_type": type(error).__name__,
                        "request_id": request_id_context.get(),
                    }
                )
            )
            raise fail(
                503,
                "quota_unavailable",
                "Daily allowance storage is unavailable. No generation was dispatched.",
            ) from None

    def token_principal(self, token: str) -> str | None:
        match = None
        for principal, expected in self.config.tokens.items():
            if hmac.compare_digest(token.encode(), expected.encode()):
                match = principal
        return match

    def rate(self, principal: str, kind: str, limit: int) -> None:
        now = time.monotonic()
        key = (principal, kind)
        # Bound unauthenticated login keys as well as expired authenticated keys.
        if key not in self.rates:
            self.rates = {k: v for k, v in self.rates.items() if v and v[-1] > now - 60}
            if len(self.rates) >= 4096:
                raise fail(429, "rate_limited", "Too many requests. Try shortly.")
        window = self.rates.setdefault(key, deque())
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= limit:
            raise fail(429, "rate_limited", "Too many requests. Try shortly.")
        window.append(now)

    def login(self, token: str) -> tuple[str, str]:
        principal = self.token_principal(token)
        if principal is None:
            raise fail(401, "unauthorized", "Invalid credentials.")
        now = time.monotonic()
        self.sessions = {key: value for key, value in self.sessions.items() if value[1] > now}
        if len(self.sessions) >= self.config.max_sessions:
            raise fail(429, "session_capacity", "Session capacity reached. Try later.")
        session, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.sessions[session] = (principal, now + self.config.session_seconds, csrf)
        return session, csrf


class Controls:
    """Outer ASGI layer: even rejected/streamed/exception responses get safe headers."""

    def __init__(self, app: Any, operations: Operations):
        self.app, self.ops = app, operations

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        request_id = secrets.token_hex(16)  # Never trust a client-supplied log identifier.
        context_token = request_id_context.set(request_id)
        state = scope.setdefault("state", {})
        state.update(
            request_id=request_id,
            principal="anonymous",
            usage=(None, None),
            unknown_usage_calls=0,
        )
        headers = {key.lower(): value.decode("latin1") for key, value in scope["headers"]}
        status = 500
        response_started = False
        path, method = scope["path"], scope["method"]
        route = (
            path
            if path
            in {
                "/api/ask",
                "/api/search",
                "/api/papers",
                "/api/stats",
                "/api/health",
                "/api/ready",
                "/api/metrics",
                "/api/session",
            }
            else "/api/chunks/*"
            if path.startswith("/api/chunks/")
            else "other"
        )

        async def secured(message: MutableMapping[str, Any]) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
                result = [
                    (k, v)
                    for k, v in message.get("headers", [])
                    if k.decode("latin1").lower() not in SECURITY_HEADERS
                ]
                result.extend(
                    (key.encode(), value.encode()) for key, value in SECURITY_HEADERS.items()
                )
                if self.ops.config.mode == "service":
                    result.append((b"strict-transport-security", b"max-age=86400"))
                result.append((b"x-request-id", request_id.encode()))
                message = {**message, "headers": result}
            await send(message)

        async def dispatch() -> None:
            config = self.ops.config
            insecure_service = config.mode == "service" and scope.get("scheme") != "https"
            if insecure_service and (
                method not in {"GET", "HEAD", "OPTIONS"}
                or (path.startswith("/api/") and path != "/api/health")
            ):
                raise fail(403, "https_required", "Service authentication and APIs require HTTPS.")
            for name in (
                b"content-length",
                b"host",
                b"authorization",
                b"origin",
                b"cookie",
                b"x-csrf-token",
            ):
                if sum(key.lower() == name for key, _value in scope["headers"]) > 1:
                    raise fail(400, "ambiguous_headers", "Duplicate security-sensitive header.")
            peer = (scope.get("client") or ("", 0))[0]
            if config.mode == "demo":
                try:
                    local = ipaddress.ip_address(peer).is_loopback
                except ValueError:
                    local = peer == "testclient"  # Starlette's in-process test transport.
                if not local:
                    raise fail(403, "loopback_only", "Demo mode accepts loopback clients only.")
            unsafe = method not in {"GET", "HEAD", "OPTIONS"}
            origin = headers.get(b"origin")
            expected = config.origin or (
                f"{scope.get('scheme', 'http')}://{headers.get(b'host', '')}"
            )
            if (origin and origin != expected) or (
                unsafe and headers.get(b"sec-fetch-site") == "cross-site"
            ):
                raise fail(403, "invalid_origin", "Cross-origin requests are not allowed.")
            if config.mode == "demo" and peer != "testclient":
                host = urlsplit(expected).hostname
                if host != "localhost":
                    try:
                        if not ipaddress.ip_address(host or "").is_loopback:
                            raise ValueError
                    except ValueError:
                        raise fail(
                            403, "invalid_host", "Use a loopback host in demo mode."
                        ) from None
            state["principal"] = "local" if config.mode == "demo" else "anonymous"
            cookie = SimpleCookie()
            try:
                cookie.load("" if insecure_service else headers.get(b"cookie", ""))
            except CookieError:
                cookie = SimpleCookie()
            cookie_name = self.ops.cookie_name
            session_id = cookie[cookie_name].value if cookie_name in cookie else ""
            session = self.ops.sessions.get(session_id)
            if session and session[1] <= time.monotonic():
                self.ops.sessions.pop(session_id, None)
                session = None
            bearer = "" if insecure_service else headers.get(b"authorization", "")
            principal = (
                self.ops.token_principal(bearer[7:]) if bearer.startswith("Bearer ") else None
            )
            if principal:
                state["principal"] = principal
            elif session:
                state["principal"], _, csrf = session
                state["session_id"], state["csrf"] = session_id, csrf
                if unsafe and (
                    origin != expected
                    or not hmac.compare_digest(
                        headers.get(b"x-csrf-token", "").encode(), csrf.encode()
                    )
                ):
                    raise fail(403, "csrf_failed", "Reload the page and retry.")
            public = path in {"/api/health", "/api/session"} or not path.startswith("/api/")
            if config.mode == "service" and not public and state["principal"] == "anonymous":
                raise fail(401, "unauthorized", "Sign in or provide an API bearer token.")
            if path == "/api/session" and unsafe:
                if origin != expected:
                    raise fail(403, "invalid_origin", "A same-origin browser request is required.")
                self.ops.rate(peer, "login", 10)
            elif path.startswith("/api/"):
                kind = "ask" if path == "/api/ask" else "read"
                self.ops.rate(
                    state["principal"],
                    kind,
                    (config.ask_per_minute if kind == "ask" else config.read_per_minute),
                )
            try:
                length = int(headers.get(b"content-length", "0"))
                if length < 0:
                    raise ValueError
            except ValueError:
                raise fail(400, "invalid_content_length", "Invalid request size.") from None
            if length > MAX_BODY:
                raise fail(413, "request_too_large", "Request exceeds 32 KiB.")
            body = bytearray()

            async def read_body() -> None:
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        raise fail(400, "client_disconnected", "Client disconnected.")
                    part = message.get("body", b"")
                    if len(body) + len(part) > MAX_BODY:
                        raise fail(413, "request_too_large", "Request exceeds 32 KiB.")
                    body.extend(part)
                    if not message.get("more_body", False):
                        return

            try:
                await asyncio.wait_for(read_body(), config.body_timeout)
            except TimeoutError:
                raise fail(408, "body_timeout", "Request body timed out.") from None
            delivered = False

            async def replay() -> dict:
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            await self.app(scope, replay, secured)

        try:
            await dispatch()
        except asyncio.CancelledError:
            status = 499
            raise
        except HTTPException as error:
            if response_started:
                raise
            await JSONResponse(
                {"detail": error.detail}, status_code=error.status_code, headers=error.headers
            )(scope, receive, secured)
        except Exception as error:
            logger.error(
                json.dumps(
                    {
                        "event": "request_failed",
                        "request_id": request_id,
                        "error_type": type(error).__name__,
                    }
                )
            )
            if response_started:
                # The outer server must abort the stream without logging private exception text.
                raise RuntimeError("Response stream failed") from None
            await JSONResponse(
                {"detail": {"code": "internal_error", "message": "Request failed."}},
                status_code=500,
            )(scope, receive, secured)
        finally:
            elapsed = round((time.monotonic() - started) * 1000, 3)
            logger.info(
                json.dumps(
                    {
                        "event": "request",
                        "request_id": request_id,
                        "route": route,
                        "status": status,
                        "elapsed_ms": elapsed,
                    }
                )
            )
            principal_hash = hashlib.sha256(state["principal"].encode()).hexdigest()[:20]
            self.ops.metrics.record(
                (
                    time.time(),
                    request_id,
                    route,
                    principal_hash,
                    status,
                    elapsed,
                    *state["usage"],
                    state["unknown_usage_calls"],
                )
            )
            request_id_context.reset(context_token)
