# Paper Lens

Paper Lens is a grounded scientific-paper question-answering and evidence review
system. Given a question over a bounded corpus, it returns either an answer with
verbatim source quotations and page locators or an explicit abstention when the
retrieved passages do not support the claim. Reviewers inspect exact evidence
alongside the answer.

Core guarantees:

- every factual claim carries chunk IDs, verbatim quotations, and page links;
- unsupported or incomplete questions return `insufficient_evidence` instead of a
  guessed answer;
- multi-paper questions keep evidence scoped to explicitly selected papers; and
- immutable corpus releases keep historical citations resolvable across
  activation and rollback.

Application code controls the paper set, source identity, evidence budgets,
stopping limits, and quotation checks. The model plans bounded search intents,
drafts claims, and runs a separate sufficiency review.

[Measured results](eval/RESULTS.md) retain the full technical evaluation.

![Paper Lens with hybrid retrieval and reranking selected](docs/assets/paper-lens-rerank-desktop.png)

[Mobile layout](docs/assets/paper-lens-rerank-mobile.png)

## 60-Second Quickstart

Requirements: Python 3.11 or 3.12, `uv`, and Docker (or local PostgreSQL 16+).
Seeding, search, stats, the browser UI, and offline tests run without live LLM
credentials or PDF downloads.

### Linux / macOS (bash)

```bash
uv sync --locked
docker compose up -d postgres
uv run paper-lens demo-seed --database postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens

export PAPER_LENS_DATABASE_URL="postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens"
uv run paper-lens stats
uv run paper-lens search "retrieval" --mode lexical
uv run paper-lens serve --port 8090
```

### Windows (PowerShell)

```powershell
uv sync --locked
docker compose up -d postgres
uv run paper-lens demo-seed --database postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens

$env:PAPER_LENS_DATABASE_URL="postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens"
uv run paper-lens stats
uv run paper-lens search "retrieval" --mode lexical
uv run paper-lens serve --port 8090
```

Open <http://127.0.0.1:8090>. `demo-seed` is idempotent: it creates the
PostgreSQL schema and loads 6 bundled open-access papers (18 passages) in under
3 seconds. Pass `--reset` to clear existing rows before seeding, or
`--with-embeddings` to build the local dense vector snapshot for `dense`,
`hybrid`, and `rerank` modes.

## Live answering providers

Both `paper-lens ask` and `paper-lens serve` share one provider configuration
(`PAPER_LENS_PROVIDER`):

- **OpenAI-compatible HTTPS API** (OpenAI, Azure OpenAI, LiteLLM, or
  HTTPS-fronted vLLM/Ollama):

  ```bash
  export PAPER_LENS_PROVIDER="openai"
  export PAPER_LENS_OPENAI_URL="https://api.openai.com/v1"
  export PAPER_LENS_OPENAI_KEY="sk-..."
  export PAPER_LENS_MODEL="gpt-4.1-mini"
  export PAPER_LENS_REVIEW_MODEL="gpt-4.1-mini"
  uv run paper-lens ask "What problem does AnglE address in text embeddings?" --mode lexical
  ```

- **GitHub Copilot CLI** (default `PAPER_LENS_PROVIDER=copilot`, loopback-only
  workstation mode):

  ```powershell
  # Windows: install the checksum-verified project-local Copilot CLI
  pwsh -File tools\setup-copilot.ps1
  uv run paper-lens ask "What problem does AnglE address in text embeddings?" --mode lexical
  ```

  [Inference setup and accounting](docs/04_INFERENCE_LIBRARY.md) documents the
  SDK compatibility boundary and `PAPER_LENS_COPILOT`.

Run commands from the repository root. `.env.example` lists all supported
variables; export them explicitly because Paper Lens does not auto-load `.env`
files.

### Optional full PDF corpus build

To ingest real arXiv CC BY / CC0 PDFs instead of the bundled sample corpus
(requires `uv sync --extra corpus` and internet access):

```bash
uv run paper-lens corpus discover --limit 50
uv run paper-lens corpus download --limit 50
uv run paper-lens corpus parse --limit 50
uv run paper-lens corpus index
```

## Architecture

```mermaid
flowchart LR
    P[Permitted papers] --> I[Qualified extraction and OCR]
    I --> S[Verified corpus and vector release]
    Q[Question and selected papers] --> R[Route direct or planned retrieval]
    S --> R
    R --> D[At most 3 scoped search intents]
    D --> E[Deterministic selection and one corrective lookup]
    E --> G{Evidence gate}
    G -->|Missing selected paper| X[Explicit abstention]
    G -->|Covered| A[Grounded draft]
    A --> V[Exact quotation checks and separate review]
    V --> C[Answer, source panel and call ledger]
```

One Python process serves the FastAPI backend and browser client. PostgreSQL
`tsvector`/GIN search with `ts_rank_cd` handles lexical retrieval; pinned
FastEmbed models and exact NumPy cosine search handle semantic retrieval.
Parsing and index construction run offline, outside request handling.

Selectable retrieval modes are `lexical`, `dense`, `hybrid`, and `rerank`
(`bm25` stays as an API alias for PostgreSQL `ts_rank_cd` lexical search). Each
branch retrieves up to 50 candidates independently of the answer context.
Unscoped questions use 8 passages; selected papers receive 16 each, capped at 32
passages within a 32,000-byte payload. Dense is the development-selected
default.

Qualified tables are indexed as standalone units with repeated captions and
headers across row-aligned continuation chunks. Dense table queries receive a
bounded lexical rescue that gathers all continuation chunks for the matched
table, and min/max predicates run deterministically over the complete grid.
Figure captions are searchable, while pixels, axes, and diagram geometry are
marked uninterpreted.

The model proposes at most three scoped search intents; deterministic code
enforces paper scope, limits, duplicate removal, one corrective lookup,
stopping, and validation under a four-call ceiling and a 110-second request
budget. Exact-quotation checks reject altered witness text and invented chunk
IDs. A separate review call checks claim entailment and requirement coverage and
logs its decision on every request receipt.

Immutable releases bind a PostgreSQL corpus schema, vector snapshot, extraction
reports, and encoder identity. Requests borrow one pinned release; activation is
atomic and prior citations remain openable after rollback. See
[Corpus and Data Pipeline](docs/03_CORPUS_PIPELINE.md) and
[Retrieval Design](docs/05_RETRIEVAL_DESIGN.md).

`paper_lens.inference` isolates the Copilot CLI transport behind a tool-free
session boundary with no MCP servers, no repository instructions, and
disconnect-before-delete cleanup. Service mode (`PAPER_LENS_MODE=service`)
enforces HTTPS, bearer/browser authentication, CSRF protection, bounded
admission, persistent PostgreSQL daily quotas, and service-owned
OpenAI-compatible credentials. See [Operations](docs/06_OPERATIONS.md).

## Evaluation and operational status

The verified corpus release contains **997 papers** and **57,860 passages**
(114 complete parses and 883 partial parses with explicit table/layout warnings).
Offline tests, static analysis, browser checks, and the 61-check HTTPS container
service qualification run in [GitHub Actions](.github/workflows/checks.yml).

| Benchmark / Gate | Scope | Measured result | Status |
| --- | --- | --- | --- |
| Original-human retrieval (dev) | 50 QASPER + HotpotQA cases | Dense 83.46% recall@8 (20/20 HotpotQA sources); Lexical 75.62% | Dense default selected |
| Original-human held-out (test) | 70 cases (dense, adaptive vs flat) | Adaptive F1 0.3715 vs Flat 0.3497; 80.17% vs 77.67% evidence recall; 5/10 unanswerable abstention | Complete-evidence gain; answerability gap remains |
| Scientific multi-paper held-out | Two frozen 20-case cohorts (v6, v8) | **9/20 supported-complete** on both runs (target: 15/20) | **Failed semantic gate** |
| Post-hardening dev check | 20 public dev cases (dense, adaptive) | **17/18** answerable supported-complete, **2/2** unanswerable refused, 0 runtime errors, p50/p95 21.62/31.36s | Dev check only; does not replace held-out gate |
| Operations and service checks | HTTPS container, 2x load fixture, backup/restore | 61/61 HTTPS checks; 367/367 held-out calls cleaned up; exact quota/restore reconciliation | Fixture-backed operational pass |

Transport, release, and service-control layers are verified. Semantic answer
quality on multi-paper synthesis has **not** passed held-out qualification
(**9/20** against the **15/20** target); the **17/20** post-hardening result
(17/18 answerable, 2/2 unanswerable) is dev-set evidence only and requires a
fresh sealed expert-labelled cohort. See [full results](eval/RESULTS.md),
[evaluation methods](eval/README.md), and the
[frozen v3 protocol](eval/protocol-v3.json).

```bash
# Rebuild the licensed human benchmark database and run retrieval evaluation
uv run python tools/evaluate-human-retrieval.py \
  --output runtime/eval/human-retrieval-dev-001

# Opt-in live answering evaluation
uv run python -m paper_lens.quality \
  --pipeline adaptive --mode dense --split dev \
  --review-model claude-haiku-5.5 --enable-live \
  --output runtime/eval/human-answers-dev-001
```

## Checks

Start PostgreSQL before running the offline test suite (`tests/conftest.py`
connects to `PAPER_LENS_DATABASE_URL` and fails fast if PostgreSQL is
unreachable).

### Linux / macOS (bash)

```bash
docker compose up -d postgres
export PAPER_LENS_DATABASE_URL="postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens"
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy src
uv run --no-sync pytest -m "not live" -q

# Optional browser checks:
npm ci
npx playwright install --with-deps chromium
npm run test:browser
```

### Windows (PowerShell)

```powershell
docker compose up -d postgres
$env:PAPER_LENS_DATABASE_URL="postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens"
pwsh -File tools\check.ps1

# Optional browser checks using installed Chrome:
npm ci
pwsh -File tools\check.ps1 -Browser
```

The offline regression suite uses deterministic fixtures and excludes live model
calls (`-m "not live"`). Browser tests verify source navigation, session reset,
error paths, safe rendering, and mobile layout.

## Corpus, licensing, and scope

The research collection covers retrieval, grounded generation, evaluation, and
efficient adaptation. Acquisition records source metadata, Creative Commons or
CC0 permissions, SHA-256 hashes, and parse failures. Original PDFs and generated
indexes stay outside Git. Source licenses govern paper excerpts independently of
application code.

Chunking is section-aware with a 350-token target for title, section, and
passage text combined, zero fixed overlap, row-atomic table splits, and a hard
512-token encoder ceiling. `paper-lens stats` and `/api/stats` expose these
constants directly from `src/paper_lens/corpus_policy.py`.

Application code is licensed under the [MIT License](LICENSE). Optional PDF
ingestion (`--extra corpus`) depends on PyMuPDF, which is dual-licensed under
AGPL-3.0 or an Artifex commercial license; the serving Docker image omits
PyMuPDF. Review PyMuPDF's licensing terms before distributing or publicly
hosting an application that includes the `corpus` extra.
