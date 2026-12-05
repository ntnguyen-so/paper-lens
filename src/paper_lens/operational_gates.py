"""Reproducible service load and operations database recovery gates."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import os
import platform
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

OPERATIONAL_GATE_TOOL_VERSION = "1.0"
DISPOSABLE_CERTIFICATES = r"""
$ErrorActionPreference = 'Stop'
$directory = $env:PAPER_LENS_FIXTURE_CERTS
$caKey = [System.Security.Cryptography.RSA]::Create(2048)
$caRequest = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new(
    'CN=Paper Lens disposable load fixture CA', $caKey,
    [System.Security.Cryptography.HashAlgorithmName]::SHA256,
    [System.Security.Cryptography.RSASignaturePadding]::Pkcs1)
$caRequest.CertificateExtensions.Add(
    [System.Security.Cryptography.X509Certificates.X509BasicConstraintsExtension]::new(
        $true, $false, 0, $true))
$caRequest.CertificateExtensions.Add(
    [System.Security.Cryptography.X509Certificates.X509KeyUsageExtension]::new(
        [System.Security.Cryptography.X509Certificates.X509KeyUsageFlags]::KeyCertSign, $true))
$ca = $caRequest.CreateSelfSigned([DateTimeOffset]::UtcNow.AddMinutes(-5),
    [DateTimeOffset]::UtcNow.AddDays(2))
$key = [System.Security.Cryptography.RSA]::Create(2048)
$request = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new(
    'CN=localhost', $key, [System.Security.Cryptography.HashAlgorithmName]::SHA256,
    [System.Security.Cryptography.RSASignaturePadding]::Pkcs1)
$san = [System.Security.Cryptography.X509Certificates.SubjectAlternativeNameBuilder]::new()
$san.AddDnsName('localhost')
$request.CertificateExtensions.Add($san.Build())
$request.CertificateExtensions.Add(
    [System.Security.Cryptography.X509Certificates.X509BasicConstraintsExtension]::new(
        $false, $false, 0, $true))
$usage = [System.Security.Cryptography.OidCollection]::new()
[void]$usage.Add([System.Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.1'))
$request.CertificateExtensions.Add(
    [System.Security.Cryptography.X509Certificates.X509EnhancedKeyUsageExtension]::new(
        $usage, $true))
$leaf = $request.Create($ca, [DateTimeOffset]::UtcNow.AddMinutes(-5),
    [DateTimeOffset]::UtcNow.AddDays(1),
    [System.Security.Cryptography.RandomNumberGenerator]::GetBytes(16))
[IO.File]::WriteAllText((Join-Path $directory 'ca.pem'), $ca.ExportCertificatePem())
[IO.File]::WriteAllText((Join-Path $directory 'server.pem'), $leaf.ExportCertificatePem())
[IO.File]::WriteAllText((Join-Path $directory 'server.key'), $key.ExportPkcs8PrivateKeyPem())
$leaf.Dispose(); $ca.Dispose(); $key.Dispose(); $caKey.Dispose()
"""

OPERATIONS_TABLES = ("daily_asks", "operations_counters", "requests")
COUNTER_NAMES = {
    "request_metrics_dropped",
    "request_metrics_storage_unavailable",
    "request_metrics_storage_write_failures",
}
NO_CHARGE_CODES = {
    "answer_busy",
    "corpus_unavailable",
    "daily_quota_exceeded",
    "principal_busy",
    "queue_timeout",
    "quota_unavailable",
    "rate_limited",
}
CHARGED_CODES = {"evidence_unavailable", "generator_unavailable"}
ADMISSION_CODES = {"answer_busy", "principal_busy", "queue_timeout"}


class SourceControlError(RuntimeError):
    """Raised when a release receipt cannot be tied to a Git identity."""


def _git(repository: Path, *arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SourceControlError("Git identity is unavailable") from error
    if result.returncode:
        raise SourceControlError(
            f"Git identity is unavailable: {result.stderr.strip() or arguments[0]}"
        )
    return result.stdout.rstrip("\r\n")


def operational_gate_provenance(
    repository: Path,
    tool_name: str,
    *,
    allow_dirty_non_release: bool = False,
) -> dict[str, Any]:
    """Return auditable tool/Git identity or reject an unqualified release run."""
    root = Path(_git(repository, "rev-parse", "--show-toplevel")).resolve()
    commit = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    status_text = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    tree_status = status_text.splitlines() if status_text else []
    clean = not tree_status
    if not clean and not allow_dirty_non_release:
        raise SourceControlError(
            "Git tree is dirty; commit/stash changes or pass --allow-dirty-non-release"
        )
    non_release = allow_dirty_non_release
    return {
        "tool": {
            "name": tool_name,
            "version": OPERATIONAL_GATE_TOOL_VERSION,
        },
        "source_control": {
            "commit": commit,
            "repository_root": str(root),
            "tree_status": tree_status,
            "clean": clean,
        },
        "qualification_mode": "non-release" if non_release else "release",
        "release_eligible": clean and not non_release,
        "dirty_override_used": allow_dirty_non_release,
    }


@dataclass(frozen=True)
class PrincipalCredential:
    name: str
    token: str

    def __post_init__(self) -> None:
        if not self.name or not self.token:
            raise ValueError("Principal names and tokens must not be empty")


@dataclass(frozen=True)
class LoadGateConfig:
    concurrency: int
    queue_size: int
    duration_seconds: float = 5
    max_requests: int = 100
    metrics_rows: int = 50_000
    request_timeout_seconds: float = 130
    metrics_wait_seconds: float = 5
    question: str = "Operational admission qualification request."
    target: str = "unspecified"
    provider_class: str = "fixture"

    def __post_init__(self) -> None:
        if not 1 <= self.concurrency <= 32 or not 0 <= self.queue_size <= 1000:
            raise ValueError("Admission configuration is outside supported bounds")
        if not 0 < self.duration_seconds <= 300:
            raise ValueError("Load duration must be between zero and 300 seconds")
        if not self.pressure <= self.max_requests <= 100_000:
            raise ValueError("max_requests must cover one 2x pressure wave and remain bounded")
        if not self.max_requests <= self.metrics_rows <= 1_000_000:
            raise ValueError("metrics_rows must retain every bounded load request")
        if not 0 < self.request_timeout_seconds <= 600:
            raise ValueError("Request timeout must be between zero and 600 seconds")
        if not 0 < self.metrics_wait_seconds <= 60:
            raise ValueError("Metrics wait must be between zero and 60 seconds")
        if not self.question:
            raise ValueError("The qualification question must not be empty")
        if self.provider_class not in {"fixture", "live"}:
            raise ValueError("provider_class must be fixture or live")

    @property
    def capacity(self) -> int:
        return self.concurrency + self.queue_size

    @property
    def pressure(self) -> int:
        return 2 * self.capacity


def _read_only_uri(path: Path) -> str:
    return f"file:{path.resolve().as_posix()}?mode=ro"


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def capture_operations_state(path: Path) -> dict[str, Any]:
    """Capture the exact logical state needed to prove an operations restore."""
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(_read_only_uri(path), uri=True, timeout=1)) as connection:
        names = _table_names(connection)
        missing = sorted(set(OPERATIONS_TABLES) - names)
        if missing:
            raise ValueError(f"Operations database is missing tables: {', '.join(missing)}")
        tables: dict[str, Any] = {}
        for name in OPERATIONS_TABLES:
            schema = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
            ).fetchone()
            columns = [row[1] for row in connection.execute(f"PRAGMA table_info({name})")]
            order = {
                "daily_asks": "principal,day",
                "operations_counters": "name",
                "requests": "id",
            }[name]
            rows = [
                list(row) for row in connection.execute(f"SELECT * FROM {name} ORDER BY {order}")
            ]
            tables[name] = {
                "schema": schema[0] if schema else None,
                "columns": columns,
                "rows": rows,
            }
    canonical = json.dumps(tables, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return {
        "sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "tables": tables,
        "row_counts": {name: len(table["rows"]) for name, table in tables.items()},
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _remove_sqlite_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{path}{suffix}")
        try:
            sidecar.unlink()
        except FileNotFoundError:
            pass


def copy_sqlite_database(source: Path, destination: Path, *, overwrite: bool = False) -> None:
    """Copy one consistent SQLite snapshot through the online backup API."""
    if source.resolve() == destination.resolve():
        raise ValueError("SQLite source and destination must be different")
    if not source.is_file():
        raise FileNotFoundError(source)
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.name}.{uuid4().hex}.partial")
    try:
        with (
            closing(sqlite3.connect(_read_only_uri(source), uri=True, timeout=5)) as source_db,
            closing(sqlite3.connect(staging)) as destination_db,
        ):
            source_db.backup(destination_db)
            integrity = destination_db.execute("PRAGMA integrity_check").fetchone()
            if integrity != ("ok",):
                raise RuntimeError(f"SQLite integrity check failed: {integrity!r}")
        if destination.exists():
            _remove_sqlite_sidecars(destination)
        os.replace(staging, destination)
    finally:
        try:
            staging.unlink()
        except FileNotFoundError:
            pass


def run_restore_drill(
    source: Path,
    backup: Path,
    restored: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Back up and restore the complete operational ledger, then compare exactly."""
    started = datetime.now(UTC)
    receipt: dict[str, Any] = {
        "kind": "operations-sqlite-backup-restore",
        "started_at": started.isoformat(),
        "status": "failed",
        "source": str(source.resolve()),
        "backup": str(backup.resolve()),
        "restored": str(restored.resolve()),
        "resources": resource_configuration(),
        "checks": [],
    }

    def check(name: str, condition: bool, **details: Any) -> None:
        receipt["checks"].append({"name": name, "passed": bool(condition), **details})
        if not condition:
            raise AssertionError(name)

    try:
        if len({source.resolve(), backup.resolve(), restored.resolve()}) != 3:
            raise ValueError("Source, backup, and restored paths must be distinct")
        source_state = capture_operations_state(source)
        check(
            "all_operational_ledgers_present",
            set(source_state["tables"]) == set(OPERATIONS_TABLES),
        )
        copy_sqlite_database(source, backup, overwrite=overwrite)
        backup_state = capture_operations_state(backup)
        check(
            "backup_captures_all_operational_ledgers",
            set(backup_state["tables"]) == set(OPERATIONS_TABLES),
        )

        if restored.exists() and not overwrite:
            raise FileExistsError(restored)
        restored.parent.mkdir(parents=True, exist_ok=True)
        if restored.exists():
            _remove_sqlite_sidecars(restored)
            restored.unlink()
        with closing(sqlite3.connect(restored)) as sentinel:
            sentinel.execute("CREATE TABLE restore_drill_sentinel(value TEXT NOT NULL)")
            sentinel.execute("INSERT INTO restore_drill_sentinel VALUES('must be replaced')")
            sentinel.commit()
        copy_sqlite_database(backup, restored, overwrite=True)
        restored_state = capture_operations_state(restored)
        check(
            "restored_state_matches_backup_exactly",
            restored_state["sha256"] == backup_state["sha256"],
        )
        with closing(sqlite3.connect(_read_only_uri(restored), uri=True)) as connection:
            check(
                "restore_replaced_destination",
                "restore_drill_sentinel" not in _table_names(connection),
            )
        receipt["state"] = {
            "logical_sha256": backup_state["sha256"],
            "row_counts": backup_state["row_counts"],
            "source_sample_sha256": source_state["sha256"],
            "source_stable_during_drill": source_state["sha256"] == backup_state["sha256"],
            "backup_file_sha256": file_sha256(backup),
            "restored_file_sha256": file_sha256(restored),
        }
        receipt["status"] = "passed"
    except Exception as error:
        receipt["failure"] = {"type": type(error).__name__, "message": str(error)}
    receipt["completed_at"] = datetime.now(UTC).isoformat()
    receipt["elapsed_seconds"] = round(
        (datetime.now(UTC) - started).total_seconds(),
        6,
    )
    return receipt


def _windows_memory_bytes() -> int | None:
    if sys.platform != "win32":
        return None

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("memory_load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    available = kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return int(status.total_physical) if available else None


def resource_configuration(extra: Mapping[str, str] | None = None) -> dict[str, Any]:
    memory = _windows_memory_bytes()
    if memory is None and hasattr(os, "sysconf"):
        try:
            memory = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (OSError, ValueError):
            memory = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "physical_memory_bytes": memory,
        "python": platform.python_version(),
        "provided": dict(sorted((extra or {}).items())),
    }


def write_receipt(path: Path, receipt: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    try:
        staging.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, path)
    finally:
        try:
            staging.unlink()
        except FileNotFoundError:
            pass


def generate_disposable_certificates(directory: Path) -> None:
    """Generate a short-lived CA and localhost leaf without changing OS trust."""
    directory.mkdir(parents=True, exist_ok=False)
    result = subprocess.run(
        [
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            DISPOSABLE_CERTIFICATES,
        ],
        env={**os.environ, "PAPER_LENS_FIXTURE_CERTS": str(directory.resolve())},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Disposable TLS generation failed: {result.stderr[-2000:]}")


def _available_port() -> int:
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        return int(available.getsockname()[1])


def _fixture_database(path: Path) -> None:
    from paper_lens.models import Chunk, Paper
    from paper_lens.retrieval import connect, initialize

    initialize(path)
    paper = Paper(
        id="load-fixture-paper",
        title="Synthetic operational load study",
        source_url="https://example.org/load-fixture",
        status="parsed",
    )
    chunk = Chunk(
        id="load-fixture-chunk",
        paper_id=paper.id,
        title=paper.title,
        text=(
            "The invented operational fixture uses the Adam optimizer. "
            "This is synthetic load-test evidence, not a research finding."
        ),
        source_url=paper.source_url,
        page_start=1,
        page_end=1,
    )
    with connect(path) as database:
        database.execute(
            "INSERT INTO papers VALUES (?,?,NULL)", (paper.id, paper.model_dump_json())
        )
        database.execute(
            "INSERT INTO chunks VALUES (?,?,?)",
            (chunk.id, paper.id, chunk.model_dump_json()),
        )
        database.execute(
            "INSERT INTO chunks_fts VALUES (?,?,?,?)",
            (chunk.id, chunk.title, "", chunk.text),
        )


async def run_self_contained_load_fixture(
    config: LoadGateConfig,
    workspace_root: Path,
    *,
    provider_delay_seconds: float = 0.2,
    resources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run real loopback HTTPS service/provider transport with no external credentials."""
    if config.provider_class != "fixture":
        raise ValueError("The self-contained load gate only supports fixture provider mode")
    if not 0.01 <= provider_delay_seconds <= 30:
        raise ValueError("Fixture provider delay must be between 0.01 and 30 seconds")

    import uvicorn

    from paper_lens import service_provider
    from paper_lens.app import create_app
    from paper_lens.operations import Settings
    from paper_lens.service_provider import OpenAIServiceProvider

    run_id = uuid4().hex[:12]
    workspace = workspace_root.resolve() / f"service-load-fixture-{run_id}"
    certificates = workspace / "tls"
    metrics_path = workspace / "operations.sqlite"
    database_path = workspace / "corpus.sqlite"
    token_a = f"fixture-a-{uuid4().hex}"
    token_b = f"fixture-b-{uuid4().hex}"
    principals = [
        PrincipalCredential("fixture-a", token_a),
        PrincipalCredential("fixture-b", token_b),
    ]
    provider_server: asyncio.AbstractServer | None = None
    application_server: uvicorn.Server | None = None
    application_task: asyncio.Task[None] | None = None
    provider_requests = 0
    provider_active = 0
    provider_maximum = 0
    original_provider = service_provider.OpenAIServiceProvider
    environment_names = ("PAPER_LENS_RETRIEVAL_MODE", "WEB_CONCURRENCY", "UVICORN_WORKERS")
    original_environment = {name: os.environ.get(name) for name in environment_names}
    cleanup_errors: list[str] = []
    application_task_errors: list[str] = []
    workspace_created = False
    outer_cancelled = False
    receipt: dict[str, Any] = {
        "kind": "service-load-admission-quota",
        "status": "failed",
        "fixture": {
            "run_id": run_id,
            "provider": "loopback HTTPS delayed disconnect",
            "provider_delay_seconds": provider_delay_seconds,
            "external_credentials": False,
            "paid_inference_calls": 0,
        },
    }

    async def disconnecting_provider(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal provider_requests, provider_active, provider_maximum
        provider_requests += 1
        provider_active += 1
        provider_maximum = max(provider_maximum, provider_active)
        try:
            header = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            content_length = 0
            for line in header.decode("latin1").split("\r\n")[1:]:
                name, separator, value = line.partition(":")
                if separator and name.lower() == "content-length":
                    content_length = int(value.strip())
            if content_length:
                await asyncio.wait_for(reader.readexactly(content_length), 5)
            await asyncio.sleep(provider_delay_seconds)
            writer.transport.abort()
        except (ConnectionError, TimeoutError, ValueError, asyncio.IncompleteReadError):
            writer.transport.abort()
        finally:
            provider_active -= 1

    try:
        workspace.mkdir(parents=True, exist_ok=False)
        workspace_created = True
        generate_disposable_certificates(certificates)
        _fixture_database(database_path)
        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.load_cert_chain(
            str(certificates / "server.pem"),
            str(certificates / "server.key"),
        )
        provider_server = await asyncio.start_server(
            disconnecting_provider,
            "127.0.0.1",
            0,
            ssl=server_context,
        )
        provider_port = int(provider_server.sockets[0].getsockname()[1])
        service_port = _available_port()
        origin = f"https://localhost:{service_port}"
        provider_origin = f"https://localhost:{provider_port}/v1"
        client_context = ssl.create_default_context(cafile=str(certificates / "ca.pem"))

        class FixtureOpenAIServiceProvider(OpenAIServiceProvider):
            def __init__(self, url: str, api_key: str):
                transport = httpx.AsyncHTTPTransport(verify=client_context)
                super().__init__(url, api_key, transport=transport)

        service_provider.__dict__["OpenAIServiceProvider"] = FixtureOpenAIServiceProvider
        os.environ.update(
            {
                "PAPER_LENS_RETRIEVAL_MODE": "bm25",
                "WEB_CONCURRENCY": "1",
                "UVICORN_WORKERS": "1",
            }
        )
        settings = Settings(
            mode="service",
            provider="openai",
            origin=origin,
            tokens={principal.name: principal.token for principal in principals},
            concurrency=config.concurrency,
            queue_size=config.queue_size,
            principal_pending=config.capacity,
            ask_per_minute=max(1000, config.max_requests * 2),
            ask_per_day=max(1000, config.max_requests * 2),
            queue_timeout=max(1, provider_delay_seconds * (config.queue_size + 1)),
            answer_timeout=max(2, provider_delay_seconds * 4),
            metrics_path=metrics_path,
            metrics_rows=config.metrics_rows,
            openai_url=provider_origin,
            openai_key="disposable-fixture-key",
        )
        application = create_app(database_path, settings=settings)
        uvicorn_config = uvicorn.Config(
            application,
            host="127.0.0.1",
            port=service_port,
            ssl_certfile=str(certificates / "server.pem"),
            ssl_keyfile=str(certificates / "server.key"),
            log_level="warning",
            access_log=False,
        )
        application_server = uvicorn.Server(uvicorn_config)
        application_task = asyncio.create_task(application_server.serve())
        async with httpx.AsyncClient(
            base_url=origin,
            verify=client_context,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=config.pressure,
                max_keepalive_connections=config.pressure,
            ),
        ) as client:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if application_task.done():
                    await application_task
                    raise RuntimeError("Fixture service stopped before becoming ready")
                try:
                    if (await client.get("/api/health", timeout=1)).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.05)
            else:
                raise RuntimeError("Fixture service did not become ready within 10 seconds")
            receipt = await run_load_gate(
                client,
                metrics_path,
                principals,
                config,
                resources=resources,
            )
        receipt["fixture"] = {
            "run_id": run_id,
            "provider": "loopback HTTPS delayed disconnect",
            "provider_origin": provider_origin,
            "service_origin": origin,
            "provider_delay_seconds": provider_delay_seconds,
            "provider_requests": provider_requests,
            "provider_maximum_active": provider_maximum,
            "bind_host": "127.0.0.1",
            "external_credentials": False,
            "paid_inference_calls": 0,
        }
        receipt["checks"].extend(
            (
                {
                    "name": "fixture_provider_received_requests",
                    "passed": provider_requests > 0,
                    "actual": provider_requests,
                },
                {
                    "name": "fixture_provider_concurrency_bounded",
                    "passed": 0 < provider_maximum <= config.concurrency,
                    "actual": provider_maximum,
                    "limit": config.concurrency,
                },
                {
                    "name": "fixture_transport_loopback_https",
                    "passed": provider_origin.startswith("https://localhost:")
                    and origin.startswith("https://localhost:"),
                },
            )
        )
        receipt["status"] = (
            "passed" if all(check["passed"] for check in receipt["checks"]) else "failed"
        )
    except asyncio.CancelledError:
        raise
    except BaseException as error:
        receipt["failure"] = {"type": type(error).__name__, "message": str(error)}
    finally:
        if application_server is not None:
            application_server.should_exit = True
        if application_task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(application_task), 10)
            except TimeoutError:
                application_task_errors.append("TimeoutError")
                application_task.cancel()
            except asyncio.CancelledError:
                if application_task.cancelled():
                    application_task_errors.append("CancelledError")
                else:
                    outer_cancelled = True
                    application_task.cancel()
            except BaseException as error:
                application_task_errors.append(type(error).__name__)
            finally:
                if not application_task.done():
                    application_task.cancel()
                settled = await asyncio.gather(application_task, return_exceptions=True)
                for result in settled:
                    if isinstance(result, BaseException):
                        name = type(result).__name__
                        if name not in application_task_errors:
                            application_task_errors.append(name)
        if provider_server is not None:
            provider_server.close()
            try:
                await provider_server.wait_closed()
            except Exception as error:
                cleanup_errors.append(type(error).__name__)
        service_provider.__dict__["OpenAIServiceProvider"] = original_provider
        for name, value in original_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if workspace_created:
            try:
                shutil.rmtree(workspace)
            except OSError as error:
                cleanup_errors.append(type(error).__name__)
        receipt.setdefault("fixture", {})["cleanup"] = {
            "complete": not cleanup_errors,
            "errors": cleanup_errors,
        }
        receipt["fixture"]["application_task_errors"] = application_task_errors
        receipt.setdefault("checks", []).append(
            {
                "name": "fixture_application_task_settled",
                "passed": not application_task_errors,
                "errors": application_task_errors,
            }
        )
        receipt.setdefault("checks", []).append(
            {
                "name": "fixture_cleanup_complete",
                "passed": not cleanup_errors,
                "errors": cleanup_errors,
            }
        )
        if cleanup_errors or application_task_errors:
            receipt["status"] = "failed"
        if outer_cancelled:
            raise asyncio.CancelledError
    return receipt


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((len(ordered) * percentile + 0.999999) - 1)))
    return round(ordered[index], 3)


def _database_baseline(
    path: Path, principals: Sequence[PrincipalCredential]
) -> tuple[dict[str, int], dict[str, int]]:
    quota = {principal.name: 0 for principal in principals}
    counters: dict[str, int] = {}
    if not path.exists():
        return quota, counters
    with closing(sqlite3.connect(_read_only_uri(path), uri=True, timeout=1)) as connection:
        names = _table_names(connection)
        if "daily_asks" in names:
            day = datetime.now(UTC).date().isoformat()
            for principal in principals:
                identity = hashlib.sha256(principal.name.encode()).hexdigest()
                row = connection.execute(
                    "SELECT used FROM daily_asks WHERE principal=? AND day=?",
                    (identity, day),
                ).fetchone()
                quota[principal.name] = int(row[0]) if row else 0
        if "operations_counters" in names:
            counters = {
                str(name): int(value)
                for name, value in connection.execute("SELECT name,value FROM operations_counters")
            }
    return quota, counters


def _quota_storage_accepts_writes(path: Path) -> bool:
    try:
        with closing(sqlite3.connect(path, timeout=0.1)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.rollback()
        return True
    except sqlite3.Error:
        return False


async def _wait_for_operations_baseline(
    path: Path,
    principals: Sequence[PrincipalCredential],
    timeout_seconds: float,
) -> tuple[dict[str, int], dict[str, int], float]:
    """Wait for the metrics worker schema before applying timed load."""
    started = time.monotonic()
    deadline = started + timeout_seconds
    while True:
        try:
            quota, counters = await asyncio.to_thread(_database_baseline, path, principals)
        except sqlite3.Error:
            quota, counters = {}, {}
        if COUNTER_NAMES <= set(counters) and await asyncio.to_thread(
            _quota_storage_accepts_writes, path
        ):
            return quota, counters, time.monotonic() - started
        if time.monotonic() >= deadline:
            raise RuntimeError("Operations metrics storage did not initialize before load")
        await asyncio.sleep(0.01)


def _response_code(response: httpx.Response) -> str | None:
    if 200 <= response.status_code < 300:
        return None
    try:
        detail = response.json().get("detail", {})
    except (ValueError, AttributeError):
        return None
    return detail.get("code") if isinstance(detail, dict) else None


def _expected_charge(status: int | None, code: str | None) -> int | None:
    if status is not None and 200 <= status < 300:
        return 1
    if status in {429, 503} and code in NO_CHARGE_CODES:
        return 0
    if status == 503 and code in CHARGED_CODES:
        return 1
    return None


def _request_metric_rows(path: Path, request_ids: Sequence[str]) -> dict[str, tuple[Any, ...]]:
    if not request_ids or not path.exists():
        return {}
    result: dict[str, tuple[Any, ...]] = {}
    with closing(sqlite3.connect(_read_only_uri(path), uri=True, timeout=1)) as connection:
        if "requests" not in _table_names(connection):
            return {}
        for offset in range(0, len(request_ids), 500):
            batch = request_ids[offset : offset + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = connection.execute(
                "SELECT request_id,route,principal,status,elapsed_ms,input_tokens,output_tokens,"
                f"unknown_usage_calls FROM requests WHERE request_id IN ({placeholders})",
                tuple(batch),
            )
            result.update({str(row[0]): tuple(row[1:]) for row in rows})
    return result


async def run_load_gate(
    client: httpx.AsyncClient,
    metrics_path: Path,
    principals: Sequence[PrincipalCredential],
    config: LoadGateConfig,
    *,
    resources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Apply repeated 2x admission waves and reconcile quota and telemetry exactly."""
    if not principals:
        raise ValueError("At least one principal credential is required")
    if len({principal.name for principal in principals}) != len(principals):
        raise ValueError("Principal names must be unique")
    if len({principal.token for principal in principals}) != len(principals):
        raise ValueError("Principal tokens must be unique")
    started_at = datetime.now(UTC)
    started = time.monotonic()
    quota_before, counters_before, startup_wait = await _wait_for_operations_baseline(
        metrics_path,
        principals,
        config.metrics_wait_seconds,
    )
    load_started = time.monotonic()
    load_deadline = load_started + config.duration_seconds
    results: list[dict[str, Any]] = []
    next_request = 0
    waves = 0
    deadline_cancelled = 0

    def consume_task(task: asyncio.Task[dict[str, Any]]) -> None:
        if task.cancelled():
            return
        try:
            task.exception()
        except asyncio.CancelledError:
            pass

    async def submit(sequence: int) -> dict[str, Any]:
        principal = principals[sequence % len(principals)]
        request_started = time.monotonic()
        try:
            response = await client.post(
                "/api/ask",
                json={"question": config.question},
                headers={"Authorization": f"Bearer {principal.token}"},
                timeout=config.request_timeout_seconds,
            )
            elapsed_ms = round((time.monotonic() - request_started) * 1000, 3)
            code = _response_code(response)
            return {
                "sequence": sequence,
                "principal": principal.name,
                "status": response.status_code,
                "code": code,
                "request_id": response.headers.get("x-request-id"),
                "latency_ms": elapsed_ms,
                "expected_quota_charge": _expected_charge(response.status_code, code),
            }
        except httpx.HTTPError as error:
            return {
                "sequence": sequence,
                "principal": principal.name,
                "status": None,
                "code": "transport_error",
                "request_id": None,
                "latency_ms": round((time.monotonic() - request_started) * 1000, 3),
                "expected_quota_charge": None,
                "error_type": type(error).__name__,
            }

    while next_request < config.max_requests and time.monotonic() < load_deadline:
        wave_size = min(config.pressure, config.max_requests - next_request)
        tasks = [
            (
                sequence,
                asyncio.create_task(submit(sequence)),
            )
            for sequence in range(next_request, next_request + wave_size)
        ]
        _done, pending = await asyncio.wait(
            [task for _sequence, task in tasks],
            timeout=max(0, load_deadline - time.monotonic()),
        )
        expired = set(pending)
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.wait(pending, timeout=0.1)
        wave = []
        for sequence, task in tasks:
            if task in expired:
                deadline_cancelled += 1
                if task.done():
                    consume_task(task)
                else:
                    task.add_done_callback(consume_task)
                principal = principals[sequence % len(principals)]
                wave.append(
                    {
                        "sequence": sequence,
                        "principal": principal.name,
                        "status": None,
                        "code": "deadline_cancelled",
                        "request_id": None,
                        "latency_ms": round((time.monotonic() - load_started) * 1000, 3),
                        "expected_quota_charge": None,
                        "error_type": "CancelledError",
                    }
                )
            else:
                wave.append(task.result())
        results.extend(wave)
        next_request += wave_size
        waves += 1
        if pending:
            break
    load_elapsed = time.monotonic() - load_started

    request_ids = [
        result["request_id"] for result in results if isinstance(result["request_id"], str)
    ]
    deadline = time.monotonic() + config.metrics_wait_seconds
    metric_rows: dict[str, tuple[Any, ...]] = {}
    while time.monotonic() < deadline:
        metric_rows = await asyncio.to_thread(_request_metric_rows, metrics_path, request_ids)
        if len(metric_rows) == len(request_ids):
            break
        await asyncio.sleep(0.02)
    quota_after, counters_after = await asyncio.to_thread(
        _database_baseline, metrics_path, principals
    )

    expected_quota = {principal.name: 0 for principal in principals}
    for result in results:
        charge = result["expected_quota_charge"]
        if charge is not None:
            expected_quota[result["principal"]] += charge
    actual_quota = {
        principal.name: quota_after[principal.name] - quota_before[principal.name]
        for principal in principals
    }
    counter_names = set(counters_before) | set(counters_after)
    counter_delta = {
        name: counters_after.get(name, 0) - counters_before.get(name, 0)
        for name in sorted(counter_names)
    }
    status_counts: dict[str, int] = {}
    code_counts: dict[str, int] = {}
    for result in results:
        status = str(result["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
        code = str(result["code"])
        code_counts[code] = code_counts.get(code, 0) + 1
    allowed_outcomes = all(
        result["expected_quota_charge"] is not None
        and (
            isinstance(result["status"], int)
            and (200 <= result["status"] < 300 or result["status"] in {429, 503})
        )
        for result in results
    )
    metric_status_exact = all(
        result["request_id"] in metric_rows
        and metric_rows[result["request_id"]][0] == "/api/ask"
        and metric_rows[result["request_id"]][2] == result["status"]
        and metric_rows[result["request_id"]][3] >= 0
        for result in results
        if result["request_id"] is not None
    )
    metric_principals_exact = all(
        metric_rows[result["request_id"]][1]
        == hashlib.sha256(result["principal"].encode()).hexdigest()[:20]
        for result in results
        if result["request_id"] in metric_rows
    )
    checks = [
        {
            "name": "two_x_admission_pressure_configured",
            "passed": config.pressure == 2 * config.capacity and len(results) >= config.pressure,
        },
        {
            "name": "only_designed_outcomes",
            "passed": allowed_outcomes,
        },
        {
            "name": "load_deadline_enforced",
            "passed": load_elapsed <= config.duration_seconds + 0.25,
            "configured_seconds": config.duration_seconds,
            "actual_seconds": round(load_elapsed, 3),
            "cancelled_requests": deadline_cancelled,
        },
        {
            "name": "admission_backpressure_observed",
            "passed": any(result["code"] in ADMISSION_CODES for result in results),
        },
        {
            "name": "admission_capacity_exercised",
            "passed": sum(
                result["expected_quota_charge"] == 1 or result["code"] == "queue_timeout"
                for result in results
            )
            >= config.capacity,
        },
        {
            "name": "quota_delta_exact",
            "passed": actual_quota == expected_quota,
            "expected": expected_quota,
            "actual": actual_quota,
        },
        {
            "name": "one_metric_per_response",
            "passed": len(request_ids) == len(results) and len(metric_rows) == len(results),
            "expected": len(results),
            "actual": len(metric_rows),
        },
        {
            "name": "metric_status_route_latency_exact",
            "passed": metric_status_exact,
        },
        {
            "name": "metric_principal_hash_exact",
            "passed": metric_principals_exact,
        },
        {
            "name": "durable_telemetry_counters_unchanged",
            "passed": all(value == 0 for value in counter_delta.values()),
            "delta": counter_delta,
        },
        {
            "name": "durable_telemetry_counters_healthy",
            "passed": COUNTER_NAMES <= set(counters_after)
            and all(value == 0 for value in counters_after.values()),
            "actual": counters_after,
        },
    ]
    latencies = [float(result["latency_ms"]) for result in results]
    completed_at = datetime.now(UTC)
    return {
        "kind": "service-load-admission-quota",
        "status": "passed" if all(check["passed"] for check in checks) else "failed",
        "started_at": started_at.isoformat(),
        "completed_at": completed_at.isoformat(),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "live_or_paid_inference_required": False,
        "provider_requests_performed": True,
        "configuration": {
            "origin": str(client.base_url).rstrip("/"),
            "target": config.target,
            "provider_class": config.provider_class,
            "concurrency": config.concurrency,
            "queue_size": config.queue_size,
            "admission_capacity": config.capacity,
            "pressure": config.pressure,
            "pressure_multiplier": 2,
            "duration_seconds": config.duration_seconds,
            "max_requests": config.max_requests,
            "metrics_rows": config.metrics_rows,
            "request_timeout_seconds": config.request_timeout_seconds,
            "metrics_wait_seconds": config.metrics_wait_seconds,
            "principal_count": len(principals),
        },
        "resources": resource_configuration(resources),
        "summary": {
            "requests": len(results),
            "waves": waves,
            "startup_wait_seconds": round(startup_wait, 3),
            "load_elapsed_seconds": round(load_elapsed, 3),
            "deadline_cancelled_requests": deadline_cancelled,
            "status_counts": status_counts,
            "code_counts": code_counts,
            "latency_ms": {
                "min": round(min(latencies), 3) if latencies else None,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
                "p99": _percentile(latencies, 0.99),
                "max": round(max(latencies), 3) if latencies else None,
            },
        },
        "accounting": {
            "quota_before": quota_before,
            "quota_after": quota_after,
            "expected_quota_delta": expected_quota,
            "actual_quota_delta": actual_quota,
            "counters_before": counters_before,
            "counters_after": counters_after,
            "counter_delta": counter_delta,
            "matched_request_metrics": len(metric_rows),
        },
        "checks": checks,
        "requests": results,
    }
