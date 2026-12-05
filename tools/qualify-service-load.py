"""Run the bounded 2x service admission/quota load gate and write its JSON receipt."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import ssl
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from paper_lens.operational_gates import (
    LoadGateConfig,
    PrincipalCredential,
    SourceControlError,
    operational_gate_provenance,
    run_load_gate,
    run_self_contained_load_fixture,
    write_receipt,
)

ROOT = Path(__file__).resolve().parents[1]


def assignment(value: str) -> tuple[str, str]:
    name, separator, assigned = value.partition("=")
    if not separator or not name or not assigned:
        raise argparse.ArgumentTypeError("Use NAME=VALUE")
    return name, assigned


async def run(options: argparse.Namespace) -> dict:
    resources = dict(options.resource)
    max_requests = options.max_requests
    if max_requests is None:
        max_requests = (
            2 * (options.concurrency + options.queue_size)
            if options.self_contained_fixture
            else 100
        )
    duration = options.duration
    if duration is None:
        duration = 5
    target = options.target or (
        "self-contained-loopback-fixture" if options.self_contained_fixture else "unspecified"
    )
    config = LoadGateConfig(
        concurrency=options.concurrency,
        queue_size=options.queue_size,
        duration_seconds=duration,
        max_requests=max_requests,
        metrics_rows=options.metrics_rows,
        request_timeout_seconds=options.request_timeout,
        metrics_wait_seconds=options.metrics_wait,
        question=options.question,
        target=target,
        provider_class=options.provider_class,
    )
    if options.self_contained_fixture:
        return await run_self_contained_load_fixture(
            config,
            options.fixture_work_root,
            provider_delay_seconds=options.fixture_delay,
            resources=resources,
        )

    verify: ssl.SSLContext | bool = True
    if options.ca_file:
        verify = ssl.create_default_context(cafile=str(options.ca_file))
    principals = []
    for name, environment_name in options.principal:
        token = os.getenv(environment_name)
        if not token:
            raise ValueError(
                f"Required principal token environment variable is unset: {environment_name}"
            )
        principals.append(PrincipalCredential(name, token))
    limits = httpx.Limits(
        max_connections=config.pressure,
        max_keepalive_connections=config.pressure,
    )
    async with httpx.AsyncClient(
        base_url=options.origin,
        verify=verify,
        trust_env=False,
        limits=limits,
    ) as client:
        return await run_load_gate(
            client,
            options.database_url,
            principals,
            config,
            operations_schema=options.operations_schema,
            resources=resources,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-contained-fixture",
        action="store_true",
        help="Start disposable loopback HTTPS provider and service fixtures",
    )
    parser.add_argument("--origin", help="HTTPS service origin")
    parser.add_argument(
        "--principal",
        action="append",
        type=assignment,
        metavar="NAME=TOKEN_ENV",
        help="Dedicated test principal and token environment variable; repeat as needed",
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("PAPER_LENS_DATABASE_URL"),
        help="PostgreSQL connection URL for the service operations ledger",
    )
    parser.add_argument(
        "--operations-schema",
        default=os.getenv("PAPER_LENS_OPERATIONS_SCHEMA", "paper_lens_operations"),
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--queue-size", type=int, default=2)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument(
        "--metrics-rows",
        type=int,
        default=50_000,
        help="Configured PAPER_LENS_METRICS_ROWS retention limit",
    )
    parser.add_argument("--request-timeout", type=float, default=130)
    parser.add_argument("--metrics-wait", type=float, default=5)
    parser.add_argument("--question", default="Operational admission qualification request.")
    parser.add_argument("--ca-file", type=Path)
    parser.add_argument("--target")
    parser.add_argument(
        "--provider-class",
        choices=("fixture", "live"),
        default="fixture",
        help="Classify the configured service provider; fixture is the no-cost default",
    )
    parser.add_argument(
        "--confirm-live-provider-load",
        action="store_true",
        help="Explicitly allow a load run against a live provider",
    )
    parser.add_argument(
        "--allow-dirty-non-release",
        action="store_true",
        help="Allow a dirty tree and mark the receipt ineligible for release",
    )
    parser.add_argument(
        "--fixture-delay",
        type=float,
        default=0.2,
        help="Seconds before the disposable provider closes each connection",
    )
    parser.add_argument(
        "--fixture-work-root",
        type=Path,
        default=Path("runtime"),
        help="Ignored parent for disposable fixture state",
    )
    parser.add_argument(
        "--resource",
        action="append",
        type=assignment,
        default=[],
        metavar="NAME=VALUE",
        help="Target hardware metadata to retain in the receipt",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Machine-readable JSON receipt path",
    )
    options = parser.parse_args()
    if not options.database_url:
        parser.error("--database-url or PAPER_LENS_DATABASE_URL is required")
    os.environ["PAPER_LENS_DATABASE_URL"] = options.database_url
    if options.self_contained_fixture:
        if options.provider_class != "fixture":
            parser.error("--self-contained-fixture requires --provider-class fixture")
        if any((options.origin, options.principal, options.ca_file)):
            parser.error(
                "--self-contained-fixture cannot be combined with "
                "--origin, --principal, or --ca-file"
            )
    else:
        if not options.origin or not options.principal or not options.database_url:
            parser.error(
                "external mode requires --origin, --principal, and "
                "--database-url/PAPER_LENS_DATABASE_URL"
            )
        parsed_origin = urlsplit(options.origin)
        if (
            parsed_origin.scheme != "https"
            or not parsed_origin.hostname
            or parsed_origin.path not in {"", "/"}
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            parser.error("--origin must be an HTTPS origin without a path, query, or fragment")
    if options.provider_class == "live" and not options.confirm_live_provider_load:
        parser.error("--provider-class live requires --confirm-live-provider-load")
    try:
        provenance = operational_gate_provenance(
            ROOT,
            "qualify-service-load",
            allow_dirty_non_release=options.allow_dirty_non_release,
        )
    except SourceControlError as error:
        parser.error(str(error))
    receipt: dict
    try:
        receipt = asyncio.run(run(options))
    except Exception as error:
        receipt = {
            "kind": "service-load-admission-quota",
            "status": "failed",
            "failure": {"type": type(error).__name__, "message": str(error)},
        }
    receipt.update(provenance)
    write_receipt(options.output, receipt)
    print(json.dumps({"status": receipt["status"], "artifact": str(options.output)}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
