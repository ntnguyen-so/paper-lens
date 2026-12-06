# Running and maintaining Paper Lens

I keep corpus preparation separate from serving requests. A release contains a
verified database and its matching vector snapshot. Each investigation borrows
one release through retrieval, generation and review. The acquisition,
extraction, chunking, indexing and publication design is documented in
[Corpus and Data Pipeline](03_CORPUS_PIPELINE.md).

## Supported operations profile

Paper Lens supports two maintained profiles: a loopback workstation application
using the owner's authenticated Copilot client, and a single-instance HTTPS
service using service-owned provider credentials. The retained qualification
covers release verification and rollback, authentication, browser sessions,
CSRF, read-only corpus access, non-root execution, bounded admission, persistent
quotas and metrics across restart.

The service runs one worker and one instance by design. Health, readiness and
authenticated metrics expose configuration, provider outcomes, request latency,
reported usage and accounting gaps without issuing fresh inference calls.

Agent evaluation remains separate and uses evidence recall, scientific source
completeness, the frozen supported-complete gate and abstention. Operations
provide the consistent business-evaluation proxies:

| Proxy | Retained evidence |
| --- | --- |
| Reviewability and traceability | Exact quotations and release, paper, page and chunk identities remain resolvable across rollback. |
| Release reliability | **61/61** HTTPS service checks passed, including restart persistence. |
| Cleanup | **367/367** held-out calls acknowledged disconnect and deletion; zero cleanup errors. |
| Latency and provider usage | Scientific-pair p95 was **73.31s** and **75.59s**; provider dollar cost is unknown. |
| Follow-up burden | Each historical workflow abstained on only **5/10** human-labeled unanswerable questions; errors and accounting gaps remain explicit. |

These are operational signals, not estimates of ROI, adoption or time saved.

## Current production candidate

Commit `8234d5b` passed Windows, Ubuntu, browser and Docker qualification jobs in
one [CI run](https://github.com/ntnguyen-so/paper-lens/actions/runs/47513622317).
The Docker job rebuilt the image and reran the 61-check HTTPS qualification.
This is operational evidence for that commit and image build; it does not prove
live provider connectivity or semantic answer quality.

Release-eligible local receipts tied to the same clean commit also passed the
self-contained load gate and operations backup/restore drill. The load gate
sent eight requests at twice configured admission capacity, observed only the
designed four `429` and four `503` outcomes, reconciled every quota and metrics
row, recorded zero telemetry loss and cleaned up its disposable TLS/provider
workspace. The restore drill reproduced two quota rows, three durable telemetry
counters and two request rows exactly. These are fixture-backed operational
checks; target-hardware and real-provider qualification remain separate.

The shipped configuration also completed a 20-case development run with zero
runtime errors, 17 supported-complete answers, two correct abstentions and one
conservative abstention. Because the cohort is public development data and the
semantic judge is an AI proxy, the result must not be presented as production
qualification. A public service deployment still requires the live-provider
qualification below with operator-owned credentials, followed by a new sealed
expert-labelled quality cohort.

## Local inference

The workstation application uses the authenticated, project-local Copilot CLI.
It binds to loopback. The inference sessions have no tools, MCP servers or
repository instructions. An answer can use one query plan, a draft and a
separate review, with one shared contract-repair allowance. History rewriting
shares the same four-attempt, 110-second application budget.

The default answer model is `gpt-6.1-sol`; the separate reviewer is
`claude-haiku-5.5`. Receipts record actual observed calls, models and usage.
Provider-internal activity and dollar cost are reported only when observed.
Failed or cancelled later stages retain earlier usage; unknown usage remains
explicit.

Run `uv sync --locked` before starting the application. On Windows, stop the
running console application before updating its editable installation.
`tools\check.ps1` uses the existing environment with `uv run --no-sync`.

## Prepare a corpus release

PDF ingestion is the optional `corpus` extra; the development environment
already includes it. The serving image leaves out PyMuPDF.

```powershell
uv sync --locked --extra corpus
uv run --no-sync python tools\setup-ocr.py
uv run --no-sync python tools\setup-ocr.py --verify-only
$env:PAPER_LENS_TESSDATA = (Resolve-Path runtime\ocr\tessdata).Path

# Prepare a separate database; keep the serving release unchanged.
uv run --no-sync paper-lens corpus parse `
  --database data\index\corpus-next.postgres --data data `
  --ocr auto --allow-partial --limit 1000
uv run --no-sync paper-lens corpus index `
  --database data\index\corpus-next.postgres `
  --previous-database data\index\corpus.postgres

uv run --no-sync paper-lens release publish `
  --root data\releases --database data\index\corpus-next.postgres `
  --release-id corpus-next
uv run --no-sync paper-lens release verify `
  --root data\releases --release-id corpus-next
uv run --no-sync paper-lens release activate `
  --root data\releases --release-id corpus-next
$env:PAPER_LENS_RELEASES = (Resolve-Path data\releases).Path
uv run --no-sync paper-lens serve --port 8090
```

The setup helper supports the maintained Windows and Ubuntu environments. The
locked PyMuPDF wheel supplies its integrated OCR runtime; the helper installs
the exact English model and license from a pinned `tessdata_fast` revision into
the ignored project-local `runtime/ocr/tessdata` directory. It does not change
machine environment variables or install a system package. On Ubuntu, configure
the invoking shell with:

```bash
uv run --no-sync python tools/setup-ocr.py
uv run --no-sync python tools/setup-ocr.py --verify-only
export PAPER_LENS_TESSDATA="$(pwd)/runtime/ocr/tessdata"
```

Both artifact sizes and SHA-256 checksums are required. Setup refuses malformed
pin metadata, unexpected existing files, checksum mismatches and a conflicting
manifest rather than overwriting them. Downloads, installation verification and
the generated raster-only OCR smoke test fail explicitly. `--verify-only`
performs the same complete verification and smoke test without network access,
and fails if any pinned file or the manifest is missing.

The staging PostgreSQL schema needs the discovered paper records and download
metadata. Populate it from a verified logical export or run discovery/download
against that schema first. Keep published release files and release schemas
immutable.

Parsing resumes from per-paper keys containing the PDF checksum, parser and OCR
configuration. Each paper commits atomically. Native tables preserve rows,
columns and page locators where extraction can be qualified. Complex or
unqualified layouts retain native text and explicit warnings. OCR handles
raster-only pages using pinned local language data.

`--allow-partial` records `parsed_partial`, selected-page warnings and the
remaining extraction gap. Without that flag, incomplete extraction fails
explicitly. Figures, equations and difficult reading order still benefit from
opening the original page. Source-panel notes and model evidence carry the
recorded qualifications.

Incremental indexing reuses vectors only when the exact embedding input and
pinned encoder identity match. Changed IDs alone do not force re-embedding;
changed text does. Publication verifies checksums, database integrity, source
signature and vector alignment before an atomic active-pointer change.

```powershell
uv run --no-sync paper-lens release active --root data\releases
uv run --no-sync paper-lens release rollback --root data\releases
```

In-flight requests finish against their borrowed release. Citation requests
include its `release_id`, so an older answer can still open its original
evidence after activation or rollback.

## Authenticated service

Service mode uses an owned HTTPS, OpenAI-compatible endpoint supporting the
configured model IDs and strict structured output. It requires separate
provider credentials. The owner's Copilot login stays on the workstation.

The service serves one shared public-paper corpus. Principal tokens control
access and accounting; every authenticated principal sees the same collection.
Browser login exchanges a token for an opaque, expiring, Secure/HttpOnly session
cookie. Cookie-authenticated writes require the configured origin and CSRF
checks. Bearer clients use the API directly. Authenticated service APIs require
HTTPS at the ASGI scope before credentials are checked. The application does
not trust forwarded headers itself; isolate a trusted TLS proxy's plaintext
backend rather than exposing it publicly.

Create an ignored `.env.service` with operator-supplied values:

```dotenv
PAPER_LENS_MODE=service
PAPER_LENS_PROVIDER=openai
PAPER_LENS_OPENAI_URL=https://owned-provider.example/v1
PAPER_LENS_OPENAI_KEY=REPLACE_WITH_OWNED_PROVIDER_KEY
PAPER_LENS_MODEL=REPLACE_WITH_PROVIDER_MODEL_ID
PAPER_LENS_REVIEW_MODEL=REPLACE_WITH_PROVIDER_REVIEW_MODEL_ID
PAPER_LENS_TOKENS={"reader":"REPLACE_WITH_A_RANDOM_TOKEN_OF_AT_LEAST_32_CHARACTERS"}
PAPER_LENS_ORIGIN=https://localhost:8443
PAPER_LENS_RELEASES=/corpus
PAPER_LENS_DATABASE_URL=postgresql://paper_lens:REPLACE@postgres:5432/paper_lens
PAPER_LENS_OPERATIONS_SCHEMA=paper_lens_operations
PAPER_LENS_ASK_PER_DAY=100
PAPER_LENS_TLS_CERT=/tls/server.pem
PAPER_LENS_TLS_KEY=/tls/server.key
WEB_CONCURRENCY=1
UVICORN_WORKERS=1
```

Dense is the application/browser/CLI default. `PAPER_LENS_RETRIEVAL_MODE`
overrides the API and CLI default; an explicit request mode or CLI `--mode`
takes precedence. `lexical` selects PostgreSQL full-text ranking; the legacy
`bm25` identifier is only a compatibility alias.

Build the pinned image and run one instance. Mount releases and TLS files
read-only, and pre-populate the model cache at `/app/data/index/models` before
mounting it read-only. Keep a separate persistent writable volume at `/app/runtime`.
Prefer a Linux-native named-volume copy for the model cache: cold model reads
through Windows bind mounts proved very slow (`p9_client_rpc`). Model-backed
dense/rerank CLI calls were qualified using a Linux-native copy without inference.
The image runs as UID/GID 10001. Give that identity appropriate private-key
read access. Publish the TLS port on loopback for local qualification; public
DNS, routing and trusted certificates are deployment inputs.

Admission control bounds active requests, queued requests, queue waiting and
per-principal pending work. Daily per-principal UTC-day quotas reserve atomically
after admission and before provider creation. Reservations survive restarts and
are retained after dispatched failures, cancellation or retrieval-only abstention.
The metrics worker initializes the PostgreSQL quota/telemetry schema at startup;
an immediate first ask waits for that initialization, and quota reservations use
bounded PostgreSQL lock waits. Persistent contention or unavailable storage
rejects asks with 503, never an in-memory fallback.
Reads, search and metrics do not spend the daily answer allowance. Provider-side
spending limits complement these request quotas; request ceilings are not dollar
cost estimates.

`/api/health` is public; `/api/ready` and `/api/metrics` require service
authentication. They distinguish local configuration from the last observed
provider outcome, without fresh provider probes or inference. Plain HTTP allows
public UI/health access only and ignores credentials there.

Metrics store request IDs, outcomes, latency, observed usage and explicit
accounting gaps in PostgreSQL. Buffered request telemetry is best-effort and may be
dropped when saturated; durable daily quota reservations are never buffered.
Metrics snapshots report the current worker liveness separately from storage
availability. Re-entering the application lifespan clears prior shutdown
deadlines, stale sentinels and cached availability before starting a new writer.
Only reported token counts are summed; `unknown_usage_calls` and
`missing_call_ledgers` identify gaps rather than zero usage or dollar estimates.
Logs use safe error categories.

Sessions, per-minute rate windows and admission queues reset on restart.
Daily reservations and request metrics survive in the persistent operations
volume. Deleting that database resets its budgets; protect and back it up.
Single-process ownership locks also live beside the operations database, never
inside read-only releases.

This deployment supports one worker and one service instance. Shared admission
control, database topology and routing need a separate design when moving to
multiple replicas.

## Reproduce the service qualification

```powershell
docker build --tag paper-lens:qualification .
uv run --no-sync python tools\qualify-service.py `
  --image paper-lens:qualification `
  --output runtime\service-qualification-fresh
```

The harness uses disposable certificates with explicit client-side CA trust,
synthetic credentials and an intentionally unreachable local provider. It
explicitly requests PostgreSQL lexical search for its synthetic fixture; it does not
qualify dense models or embedding quality. It
checks actual HTTPS, access control, browser sessions, read-only corpus access,
non-root execution, persisted quota and metrics across a container restart.
It cleans up its own containers, volumes and keys.

Service qualification and agent-quality evaluation remain separate records.
Passing transport and operations checks does not override a failed semantic
quality gate. Live answer observations are retained under `eval\results`.

## Run the bounded load and accounting gate

The 61-check fixture proves container transport and restart behavior. Run the
separate load gate on the intended service host to prove bounded admission under
2x pressure and to reconcile every test request against an isolated PostgreSQL
operations schema. Use dedicated principals and configure
`PAPER_LENS_ASK_PER_MINUTE` and `PAPER_LENS_ASK_PER_DAY` above `--max-requests`.

The default reproducible path is self-contained and no-cost. It creates a
synthetic PostgreSQL lexical corpus, disposable CA and localhost certificate, a loopback-only
HTTPS OpenAI transport fixture, and a loopback-only HTTPS Paper Lens service.
The provider reads each request, waits for the configured delay, and closes the
TLS connection without a response. The production provider adapter therefore
reports the designed application-level 503 while admission slots remain
occupied. No external credentials, OS trust changes, ports outside loopback, or
paid inference are used. The complete workspace, keys and servers are removed
before the command returns.

Operational-gate receipts include the full Git commit, repository root,
porcelain tree status, clean flag, tool name and tool version. Default runs are
release-mode and refuse a dirty tree or unavailable Git identity before
starting any service, provider, backup or restore work. For local development
only, `--allow-dirty-non-release` permits a dirty tree and labels the receipt
`qualification_mode: non-release` and `release_eligible: false`.

```powershell
uv run --no-sync python tools\qualify-service-load.py `
  --self-contained-fixture `
  --concurrency 2 --queue-size 2 `
  --duration 2 --max-requests 8 `
  --fixture-delay 0.2 `
  --target "local-ci-loopback-fixture" `
  --output runtime\service-load-qualification.json
```

This is also the CI-safe smoke path and is covered end to end by
`tests\test_operational_gates.py`. It requires PowerShell 7/.NET for the same
disposable-certificate pattern used by `qualify-service.py`.

Testing an already deployed service remains available as external mode. Point
that service at an operator-owned fixture provider, or pass
`--provider-class live --confirm-live-provider-load` only for an explicitly
approved paid/live run. The one-call live-provider qualification below remains
the connectivity gate.

The harness opens exactly `2 * (concurrency + queue_size)` clients per wave,
waits for the metrics schema and a successful quota-store write-lock probe
before starting the load timer,
stops launching work at the monotonic duration/request bound, and cancels any
in-flight request at the duration deadline instead of waiting for its request
timeout. A deadline cancellation is recorded and fails the gate rather than
being treated as a designed service response. The gate accepts only designed
2xx, 429 and 503 outcomes. It requires observed admission backpressure,
then verifies exact per-principal quota deltas, one durable metrics row per
response, status/route/principal identity, and unchanged healthy telemetry-loss
counters. Its receipt includes per-request and percentile latency, local runner
resources, supplied target-hardware metadata and all test limits.

`--database-url` and `--operations-schema` must identify the same operations
ledger used by the service and be reachable by the harness. Do not share the
dedicated test principals or schema with other traffic during the run.

External-service example:

```powershell
uv run --no-sync python tools\qualify-service-load.py `
  --origin https://service-under-test.example `
  --ca-file runtime\qualification-ca.pem `
  --principal "load-a=PAPER_LENS_LOAD_TOKEN_A" `
  --principal "load-b=PAPER_LENS_LOAD_TOKEN_B" `
  --database-url $env:PAPER_LENS_DATABASE_URL `
  --operations-schema paper_lens_operations_load_gate `
  --concurrency 2 --queue-size 2 `
  --duration 5 --max-requests 32 --metrics-rows 50000 `
  --target "production-shape-linux-host" `
  --resource "cpu=4 dedicated vCPU" `
  --resource "memory=8 GiB" `
  --output runtime\service-load-qualification.json
```

The target run still needs the actual deployment's CPU, memory, storage,
network/TLS path and a service-owned fixture or approved live provider. Local
ASGI tests prove deterministic accounting logic, not target-hardware latency,
provider capacity or public routing.

## Drill operations database backup and restore

Daily quota, durable telemetry counters and request metrics all live in the
configured PostgreSQL operations schema; losing it resets budgets and operational
evidence. The restore drill writes a canonical logical JSON backup, restores it
into an isolated schema and compares every row of all three ledgers by SHA-256.

The source may remain online for the backup. The restored schema must be isolated
from the active service schema. Existing backup and receipt paths are refused
unless `--overwrite` is explicit. The same clean-tree release rule applies; use
`--allow-dirty-non-release` only for explicitly non-release drills.

```powershell
uv run --no-sync python tools\drill-operations-backup.py `
  --database-url $env:PAPER_LENS_DATABASE_URL `
  --source-schema paper_lens_operations `
  --backup runtime\operations-drill\operations.backup.json `
  --restored-schema paper_lens_operations_restore_drill `
  --output runtime\operations-drill\receipt.json
```

Retain the JSON receipt and protected backup according to the service recovery
policy. For a real recovery, stop the single service process, preserve the
damaged schema, restore the verified backup into the configured schema, and start
the service. The drill intentionally restores to a separate schema so routine
qualification cannot overwrite production state.

## Qualify one live provider call

Use the separate live-provider probe only with operator approval. It makes
exactly one structured-output request against an invented, fixed evidence
fixture and may incur provider cost. It does not run the offline Docker
transport qualification, retrieval evaluation, or the **15/20 semantic quality
gate**.

```powershell
$env:PAPER_LENS_OPENAI_URL = "https://owned-provider.example/v1"
$env:PAPER_LENS_OPENAI_KEY = "REPLACE_WITH_OWNED_PROVIDER_KEY"
$env:PAPER_LENS_MODEL = "REPLACE_WITH_PROVIDER_MODEL_ID"
uv run --no-sync python tools\qualify-live-provider.py `
  --confirm-live-provider-call `
  --output runtime\live-provider-qualification.json
```

The command fails nonzero for provider, schema, grounding, or cleanup failures.
Its JSON stdout and output file record requested/observed model, latency, usage,
cleanup, validation, and outcome. They do not include the API key, prompt, or
model response. A pass establishes connectivity and one valid controlled
grounded answer only; it is not evidence that the 15/20 quality gate passes.
