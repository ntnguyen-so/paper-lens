"""Offline Docker transport/operations qualification, not model-quality evaluation.

Run from the repository: uv run --no-sync python tools\\qualify-service.py --image IMAGE
Requires the Linux Docker daemon and PowerShell 7/.NET. Certificates are trusted
only through this run's explicit CA file; OS trust is never changed. Disposable
keys/tokens live under ignored runtime/, never in the JSON artifacts. Only this
run's UUID-named container, named volume, and workspace are removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from paper_lens.models import Chunk, Paper
from paper_lens.releases import create_release
from paper_lens.retrieval import build_embeddings, connect, initialize

ROOT = Path(__file__).resolve().parents[1]
CERTIFICATES = r"""
$ErrorActionPreference = 'Stop'
$directory = $env:PAPER_LENS_QUALIFY_CERTS
$caKey = [System.Security.Cryptography.RSA]::Create(2048)
$caRequest = [System.Security.Cryptography.X509Certificates.CertificateRequest]::new(
    'CN=Paper Lens disposable qualification CA', $caKey,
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


class FixtureEncoder:
    paper_lens_identity = {
        "repository": "qualification/synthetic-no-download",
        "revision": "v1",
        "artifacts": {
            "model": {"sha256": hashlib.sha256(b"synthetic").hexdigest(), "bytes": 9},
        },
    }

    def embed(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]


def command(*args: str, timeout: int = 120, env: dict | None = None) -> str:
    result = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}): {result.stderr[-3000:]}")
    return result.stdout.strip()


def fixture(workspace: Path) -> dict:
    database = workspace / "source.postgres"
    initialize(database)
    paper = Paper(
        id="qualification-paper",
        title="Synthetic optimizer study",
        source_url="https://example.org/synthetic-qualification",
        status="parsed",
    )
    chunk = Chunk(
        id="qualification-chunk",
        paper_id=paper.id,
        title=paper.title,
        text=(
            "The synthetic fixture study trains its neural network with the Adam optimizer "
            "at a learning rate of 0.001. The authors report validation accuracy of 91 percent "
            "on a synthetic evaluation split. This evidence is an invented transport-test "
            "fixture, not a real research finding."
        ),
        source_url=paper.source_url,
        page_start=1,
        page_end=1,
    )
    with connect(database) as db:
        db.execute("INSERT INTO papers VALUES (?,?,NULL)", (paper.id, paper.model_dump_json()))
        db.execute(
            "INSERT INTO chunks VALUES (?,?,?)", (chunk.id, paper.id, chunk.model_dump_json())
        )
        db.execute(
            "INSERT INTO chunks_fts VALUES (?,?,?,?)",
            (chunk.id, chunk.title, "", chunk.text),
        )
    build_embeddings(database, encoder=FixtureEncoder())
    return create_release(
        workspace / "releases",
        database,
        release_id="qualification-v1",
        activate=True,
    ).provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="paper-lens:production-v3")
    parser.add_argument("--expected-image", help="Require this exact docker image ID")
    parser.add_argument(
        "--database-url",
        default=os.getenv("PAPER_LENS_DATABASE_URL"),
        help="Host PostgreSQL URL used to build the fixture",
    )
    parser.add_argument(
        "--container-database-url",
        default=os.getenv("PAPER_LENS_CONTAINER_DATABASE_URL"),
        help="PostgreSQL URL reachable from the qualification container",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("eval", "results", "service-qualification-v3")
    )
    options = parser.parse_args()
    if not options.database_url or not options.container_database_url:
        parser.error(
            "--database-url/PAPER_LENS_DATABASE_URL and "
            "--container-database-url/PAPER_LENS_CONTAINER_DATABASE_URL are required"
        )
    os.environ["PAPER_LENS_DATABASE_URL"] = options.database_url
    run_id = uuid4().hex[:12]
    workspace = ROOT / "runtime" / f"service-qualification-{run_id}"
    output = (ROOT / options.output).resolve()
    workspace.mkdir(parents=True)
    output.mkdir(parents=True, exist_ok=True)
    container, volume = f"paper-lens-qualify-{run_id}", f"paper-lens-qualify-state-{run_id}"
    token, provider_key = f"synthetic-{uuid4().hex}", f"unusable-{uuid4().hex}"
    secrets = [token, provider_key, options.database_url, options.container_database_url]
    report: dict[str, Any] = {
        "kind": "transport-operations-only",
        "fixture_retrieval_mode": "lexical",
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(),
        "status": "failed",
        "image_reference": options.image,
        "paid_inference_calls": 0,
        "checks": [],
        "provider": "intentionally unreachable container-loopback HTTPS port 1",
    }
    stage = "setup"
    created_container = created_volume = False

    def check(name: str, condition: bool, **details: Any) -> None:
        report["checks"].append({"name": name, "passed": bool(condition), **details})
        if not condition:
            raise AssertionError(name)

    def status(client: httpx.Client, method: str, path: str, expected: int, **kwargs: Any):
        response = client.request(method, path, **kwargs)
        check(
            f"{method} {path.split('?')[0]} -> {expected}",
            response.status_code == expected,
            actual_status=response.status_code,
        )
        check(
            "request_id_and_security_headers",
            bool(response.headers.get("x-request-id"))
            and response.headers.get("x-content-type-options") == "nosniff"
            and response.headers.get("cache-control") == "no-store",
        )
        return response

    def wait_ready(client: httpx.Client) -> None:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            try:
                if client.get("/api/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise RuntimeError("HTTPS corpus health did not become ready within 40 seconds")

    try:
        report["image_id"] = command(
            "docker", "image", "inspect", options.image, "--format", "{{.Id}}"
        )
        if options.expected_image:
            check("exact_pinned_image", report["image_id"] == options.expected_image)
        stage = "fixture"
        report["corpus_release"] = fixture(workspace)
        stage = "disposable_certificate"
        certificates = workspace / "tls"
        certificates.mkdir()
        command(
            "pwsh",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            CERTIFICATES,
            env={**os.environ, "PAPER_LENS_QUALIFY_CERTS": str(certificates)},
        )
        report["ca_sha256"] = hashlib.sha256((certificates / "ca.pem").read_bytes()).hexdigest()
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        origin = f"https://localhost:{port}"
        report["origin"] = origin
        environment = workspace / "service.env"
        settings = {
            "PAPER_LENS_MODE": "service",
            "PAPER_LENS_PROVIDER": "openai",
            "PAPER_LENS_ORIGIN": origin,
            "PAPER_LENS_TOKENS": json.dumps({"fixture": token}),
            "PAPER_LENS_OPENAI_URL": "https://127.0.0.1:1/v1",
            "PAPER_LENS_OPENAI_KEY": provider_key,
            "PAPER_LENS_RELEASES": "/corpus",
            "PAPER_LENS_DATABASE_URL": options.container_database_url,
            "PAPER_LENS_OPERATIONS_SCHEMA": f"paper_lens_operations_{run_id}",
            "PAPER_LENS_ASK_PER_DAY": "1",
            "PAPER_LENS_ANSWER_TIMEOUT": "10",
            "PAPER_LENS_TLS_CERT": "/tls/server.pem",
            "PAPER_LENS_TLS_KEY": "/tls/server.key",
            "WEB_CONCURRENCY": "1",
            "UVICORN_WORKERS": "1",
        }
        report["configuration"] = settings
        environment.write_text(
            "".join(f"{key}={value}\n" for key, value in settings.items()),
            encoding="utf-8",
        )
        stage = "container_start"
        command(
            "docker", "volume", "create", "--label", f"paper-lens.qualifier.run={run_id}", volume
        )
        created_volume = True
        command(
            "docker",
            "create",
            "--name",
            container,
            "--label",
            f"paper-lens.qualifier.run={run_id}",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--add-host",
            "host.docker.internal:host-gateway",
            "--publish",
            f"127.0.0.1:{port}:8090",
            "--env-file",
            str(environment),
            "--mount",
            f"type=bind,source={workspace / 'releases'},target=/corpus,readonly",
            "--mount",
            f"type=bind,source={certificates},target=/tls,readonly",
            "--mount",
            f"type=volume,source={volume},target=/app/runtime",
            options.image,
        )
        created_container = True
        command("docker", "start", container)
        context = ssl.create_default_context(cafile=str(certificates / "ca.pem"))
        with httpx.Client(base_url=origin, verify=context, trust_env=False, timeout=15) as client:
            wait_ready(client)
            stage = "tls_and_isolation"
            for name, url, verify in (
                ("untrusted_CA_rejected", origin, True),
                ("wrong_hostname_rejected", f"https://127.0.0.1:{port}", context),
            ):
                rejected = False
                try:
                    with httpx.Client(verify=verify, trust_env=False, timeout=10) as invalid:
                        invalid.get(url + "/api/health")
                except httpx.ConnectError as error:
                    rejected = "CERTIFICATE_VERIFY_FAILED" in str(error)
                    certificate_error = str(error)
                else:
                    certificate_error = "No certificate verification failure"
                check(name, rejected, certificate_error=certificate_error)
            inspection = json.loads(command("docker", "inspect", container))[0]
            check("root_filesystem_read_only", inspection["HostConfig"]["ReadonlyRootfs"])
            check(
                "host_publish_loopback_only",
                all(
                    item["HostIp"] == "127.0.0.1"
                    for values in inspection["NetworkSettings"]["Ports"].values()
                    for item in (values or [])
                ),
            )
            mounts = {mount["Destination"]: mount for mount in inspection["Mounts"]}
            report["mounts"] = {
                name: {"type": mount["Type"], "read_only": not mount["RW"]}
                for name, mount in mounts.items()
            }
            check(
                "only_owned_fixture_and_state_mounts",
                set(mounts) <= {"/corpus", "/tls", "/app/runtime", "/tmp"},
            )
            check("immutable_release_mount", not mounts["/corpus"]["RW"])
            check("TLS_material_read_only", not mounts["/tls"]["RW"])
            check(
                "persistent_operations_mount",
                mounts["/app/runtime"]["RW"] and mounts["/app/runtime"]["Type"] == "volume",
            )
            probe = json.loads(
                command(
                    "docker",
                    "exec",
                    container,
                    "/app/.venv/bin/python",
                    "-c",
                    "import os,json,importlib.util,pathlib;"
                    "result={'uid':os.getuid(),'gid':os.getgid(),"
                    "'pdf_ingestor_absent':importlib.util.find_spec('pymupdf') is None,"
                    "'state_writable':os.access('/app/runtime',os.W_OK)};"
                    "\ntry:\n pathlib.Path('/corpus/qualification-write-probe').write_text('probe')"
                    "\nexcept OSError:\n result['source_write_rejected']=True"
                    "\nelse:\n result['source_write_rejected']=False"
                    "\nprint(json.dumps(result))",
                )
            )
            report["runtime_probe"] = probe
            check("non_root_uid_10001", probe["uid"] == 10001 and probe["gid"] == 10001)
            check("source_write_rejected", probe["source_write_rejected"])
            check("state_writable", probe["state_writable"])
            check("unnecessary_PDF_ingestor_absent", probe["pdf_ingestor_absent"])
            stage = "authentication_and_browser_session"
            health = status(client, "GET", "/api/health", 200).json()
            check(
                "configuration_not_fresh_provider_readiness",
                health["generator"]["configured"]
                and not health["generator"]["ready"]
                and health["generator"]["last_observed"] is None,
            )
            status(client, "GET", "/api/search?q=Adam&mode=lexical", 401)
            auth = {"Authorization": f"Bearer {token}"}
            status(client, "GET", "/api/ready", 200, headers=auth)
            hits = status(
                client, "GET", "/api/search?q=Adam&mode=lexical", 200, headers=auth
            ).json()
            check("actual_lexical_fixture_hit", hits[0]["chunk"]["id"] == "qualification-chunk")
            status(client, "GET", "/api/chunks/qualification-chunk", 200, headers=auth)
            status(
                client,
                "GET",
                "/api/chunks/qualification-chunk?release_id=qualification-v1",
                200,
                headers=auth,
            )
            status(
                client,
                "POST",
                "/api/session",
                403,
                json={"token": token},
                headers={"Origin": "https://attacker.example"},
            )
            login = status(
                client,
                "POST",
                "/api/session",
                200,
                json={"token": token},
                headers={"Origin": origin},
            )
            cookie = login.headers["set-cookie"]
            secrets.append(cookie.split(";", 1)[0].split("=", 1)[1])
            csrf = login.json()["csrf_token"]
            secrets.append(csrf)
            check(
                "cookie_security_attributes",
                all(
                    part in cookie for part in ("__Host-", "HttpOnly", "Secure", "SameSite=strict")
                ),
            )
            status(client, "GET", "/api/search?q=Adam&mode=lexical", 200)
            question = {
                "question": "What optimizer does the synthetic fixture study use?",
                "mode": "lexical",
            }
            status(client, "POST", "/api/ask", 403, json=question, headers={"Origin": origin})
            status(
                client,
                "POST",
                "/api/ask",
                403,
                json=question,
                headers={
                    "Origin": "https://attacker.example",
                    "X-CSRF-Token": csrf,
                },
            )
            status(client, "DELETE", "/api/session", 403, headers={"Origin": origin})
            status(
                client,
                "DELETE",
                "/api/session",
                200,
                headers={
                    "Origin": origin,
                    "X-CSRF-Token": csrf,
                },
            )
            status(client, "GET", "/api/search?q=Adam&mode=lexical", 401)
            stage = "durable_budget_and_provider_failure"
            status(client, "POST", "/api/ask", 503, json=question, headers=auth)
            observed = status(client, "GET", "/api/health", 200).json()["generator"]
            check(
                "failed_provider_observation_is_honest",
                observed["last_observed"]["success"] is False and not observed["ready"],
            )
            status(client, "GET", "/api/ready", 503, headers=auth)
            exhausted = status(client, "POST", "/api/ask", 429, json=question, headers=auth)
            check(
                "failure_retains_daily_charge",
                exhausted.json()["detail"]["code"] == "daily_quota_exceeded",
            )
            # Flush queued request metrics by stopping gracefully before restarting.
            command("docker", "stop", "--time", "15", container)
            command("docker", "start", container)
            wait_ready(client)
            exhausted = status(client, "POST", "/api/ask", 429, json=question, headers=auth)
            check(
                "daily_allowance_survives_restart",
                exhausted.json()["detail"]["code"] == "daily_quota_exceeded",
            )
            persisted = status(client, "GET", "/api/metrics", 200, headers=auth).json()
            report["persisted_metrics"] = persisted
            check(
                "failed_request_metric_survives_restart",
                any(
                    group["route"] == "/api/ask"
                    and group["status"] == 503
                    and group["requests"] >= 1
                    for group in persisted["groups"]
                ),
            )
            counts = json.loads(
                command(
                    "docker",
                    "exec",
                    container,
                    "/app/.venv/bin/python",
                    "-c",
                    "import json,os,psycopg;"
                    "s=os.environ['PAPER_LENS_OPERATIONS_SCHEMA'];"
                    "c=psycopg.connect(os.environ['PAPER_LENS_DATABASE_URL']);"
                    "daily=c.execute(f'SELECT SUM(used) FROM {s}.daily_asks').fetchone()[0];"
                    "requests=c.execute(f'SELECT COUNT(*) FROM {s}.requests')"
                    ".fetchone()[0];"
                    "print(json.dumps({'daily_used':daily,'requests':requests}));c.close()",
                )
            )
            report["persisted_counters"] = counts
            check("one_durable_reservation_only", counts["daily_used"] == 1)
            report["status"] = "passed"
    except Exception as error:
        report["failure"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
        if created_container:
            try:
                # Uvicorn writes diagnostics to stderr; capture both without printing secrets.
                logs = subprocess.run(
                    ["docker", "logs", "--tail", "80", container],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                report["container_logs"] = logs.stdout + logs.stderr
            except Exception:
                report["container_logs"] = "unavailable"
    finally:
        cleanup_errors = []
        if created_container:
            try:
                command("docker", "rm", "--force", container)
            except Exception as error:
                cleanup_errors.append(type(error).__name__)
        if created_volume:
            try:
                command("docker", "volume", "rm", volume)
            except Exception as error:
                cleanup_errors.append(type(error).__name__)
        try:
            shutil.rmtree(workspace)
        except OSError as error:
            cleanup_errors.append(type(error).__name__)
        report["cleanup"] = {"complete": not cleanup_errors, "errors": cleanup_errors}
        report["completed_at"] = datetime.now(UTC).isoformat()
        if cleanup_errors:
            report["status"] = "failed"
        serialized = json.dumps(report, indent=2)
        for secret in secrets:
            serialized = serialized.replace(secret, "[redacted]")
        if report["status"] != "passed":
            (output / f"failure-{run_id}.json").write_text(serialized + "\n", encoding="utf-8")
        (output / "qualification.json").write_text(serialized + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "artifact": str(output / "qualification.json")}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
