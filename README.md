# Paper Lens

Paper Lens helps a research reviewer decide whether the available papers support
an answer. It turns a question into an answer or explicit abstention, exact source
quotations and links to the cited paper pages, so the reviewer can accept,
challenge or inspect the evidence rather than trust an opaque summary.

The reviewer gets:

- an answer linked to exact quotations, pages and papers;
- a clear "not enough evidence" result instead of a forced answer;
- one view for checking claims across selected papers; and
- citations that remain openable when a corpus release is rolled back.

The model may plan a small number of focused searches and review its draft.
Application code controls the paper set, source identity, limits, stopping and
validation.

[Measured results](eval/RESULTS.md) retain the full technical evaluation.

![Paper Lens with hybrid retrieval and reranking selected](docs/assets/paper-lens-rerank-desktop.png)

[Mobile layout](docs/assets/paper-lens-rerank-mobile.png)

## Run locally

Requirements: Windows, Python 3.11 or 3.12, `uv`, PostgreSQL 16+, and an
authenticated GitHub Copilot account. Corpus acquisition and first-time embedding
setup need internet access. The browser application runs on your workstation.

```powershell
uv sync --locked
pwsh -File tools\setup-copilot.ps1
docker compose up -d postgres
$env:PAPER_LENS_DATABASE_URL="postgresql://paper_lens:paper_lens@127.0.0.1:55432/paper_lens"

# Start small. These commands resume from existing metadata and downloads.
uv run paper-lens corpus discover --limit 50
uv run paper-lens corpus download --limit 50
uv run paper-lens corpus parse --limit 50
uv run paper-lens corpus index

uv run paper-lens serve --port 8090
```

Open <http://127.0.0.1:8090>. The UI distinguishes indexed papers from metadata
records, shows live retrieval results and opens citation evidence alongside
the answer. Search works independently of generation.

The setup script installs a checksum-verified, project-local Copilot CLI
compatible with the reused SDK. It leaves the global CLI unchanged.
[Inference setup and accounting](docs/04_INFERENCE_LIBRARY.md) explains the
compatibility boundary and optional executable override.

```powershell
uv run paper-lens stats
uv run paper-lens search "text embedding cosine saturation" --mode lexical
uv run paper-lens ask "What problem does AnglE address in text embeddings?"
```

Run commands from the repository root. `.env.example` lists supported variables;
set them in your shell rather than assuming a dotenv file is automatically read.

## How it works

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

One Python process serves the API and a small browser client. PostgreSQL
`tsvector`/GIN search with `ts_rank_cd` handles lexical retrieval; pinned
FastEmbed models and exact NumPy cosine search handle semantic retrieval.
Parsing and index construction run separately from requests.

The collection contains approximately 1,000 full-text AI/ML papers. PostgreSQL
lexical, dense, hybrid and hybrid-plus-rerank are explicit alternatives. The
legacy `bm25` API identifier remains an alias for lexical search; it does not
claim PostgreSQL uses the BM25 scoring function. Each branch retrieves up to 50
candidates independently of the answer context. Unscoped questions use eight
passages; selected papers receive 16 each, capped at 32 passages within the same
32,000-byte ceiling. Dense is the development-selected default.

Qualified tables are indexed as standalone evidence with their caption and header;
long tables split only between complete rows and repeat that context in every
continuation chunk. Dense table questions receive a bounded lexical rescue that
collects all continuation chunks for the matched table. Minimum and maximum
predicates run deterministically over the complete qualified grid and retain the
original source row for citation. Figure captions are searchable, but figure pixels,
axes, plotted marks and diagram geometry are not interpreted. Paper Lens must abstain
when a question depends on visual content that is not stated in qualified text or a
table.

This is agentic retrieval, not an open-ended autonomous or role-playing
multi-agent system. The model may plan scoped searches; deterministic code owns
retrieval, limits, source identity, correction, stopping and validation.
The workflow has a four-call ceiling and a 110-second generation deadline.
Question planning receives source previews, while drafting and review receive
bounded evidence. Exact-quotation validation rejects invented citations and
altered witness text. The model review assesses claim support; its judgments
remain fallible.

Immutable releases bind the corpus, extraction reports and encoder identity.
Requests pin one release; activation is atomic and previous citations remain
resolvable. Partial table extraction and OCR limitations travel with evidence.
The complete acquisition, extraction, chunking, indexing and publication path is
documented in [Corpus and Data Pipeline](docs/03_CORPUS_PIPELINE.md).

Generation reuses the owner's inference module from
[inspection-finding-triage](https://github.com/ntnguyen-so/inspection-finding-triage).
Each inference session has no tools, MCP connections or repository instructions.
Receipts retain the observed model, usage and cleanup outcome. The project makes
no Azure calls; Copilot account usage still applies.

Local demo mode binds to loopback and uses your Copilot login. A separate
single-instance service mode adds HTTPS enforcement, bearer/browser
authentication, CSRF protection, bounded admission, persistent daily quotas and
sanitized request metrics. Its provider uses service-owned credentials.
[Operations](docs/06_OPERATIONS.md) covers configuration, release verification,
rollback, the reproducible Docker qualification, a bounded 2x admission/load
gate with a self-contained loopback HTTPS provider fixture, and an exact
PostgreSQL operations-schema backup/restore drill.

## Operational status

Paper Lens is public, runnable and release-engineered around a verified
997-paper release. Local and single-instance service profiles cover immutable
corpus releases, atomic activation and rollback, authentication, bounded
admission, persistent quotas, restart recovery and sanitized metrics.

Commit `8234d5b` passes Windows and Ubuntu regression jobs, browser checks and
the Docker service qualification in one
[GitHub Actions run](https://github.com/ntnguyen-so/paper-lens/actions/runs/47513622317).
This establishes a reproducible production candidate, not a production-quality
answering claim. Public service qualification still requires service-owned
provider credentials and a load receipt from the target hardware. Paid/live
inference remains a separate opt-in probe. Answer quality still requires a new
sealed cohort and independent expert review.

On the clean candidate commit, the self-contained HTTPS load gate passed at
twice configured admission capacity with exact quota/metrics reconciliation,
zero telemetry loss and complete fixture cleanup. The operations database
backup/restore drill also reproduced quota, telemetry and request rows exactly.
These fixture-backed checks establish operational behavior, not real-provider
capacity or answer quality.

## Evaluation

The verified release contains **997 papers** and passed its deployment checks.
Model sessions cleaned up correctly, and every answer keeps its quotations,
pages and source papers available for review.

On 20 difficult questions that required comparing multiple papers, **9 answers**
had complete sources, supported claims and exact quotations. For a researcher,
the meaning is straightforward: Paper Lens accelerates evidence review, while
the original papers remain the basis for the final decision.
[Full results](eval/RESULTS.md) retain the technical protocol and evaluation
history.

After the production-hardening changes, a separate 20-case development run
using the shipped dense/adaptive configuration completed without errors. It
answered 17 questions; the independent AI judge marked all 17
supported-complete, two unanswerable questions were correctly refused and one
answerable question was conservatively refused. This is encouraging development
evidence, but it does not replace the failed frozen test result or qualify a
production release.

Every answering mode uses the same review rules and evidence limit. Failed
requests remain visible. Search coverage, answer similarity, citation validity
and claim support are measured separately. Evaluation summaries also reconcile
every case into one explicit outcome category; missing semantic artifacts remain
unclassified rather than being guessed.

```powershell
uv run python tools\evaluate-human-retrieval.py `
  --output runtime\eval\human-retrieval-dev-001

# Explicitly enables real Copilot inference:
uv run python -m paper_lens.quality `
  --pipeline adaptive --mode dense --split dev `
  --review-model claude-haiku-5.5 --enable-live `
  --output runtime\eval\human-answers-dev-001
```

The benchmark database is rebuilt from the licensed
[human corpus export](eval/human-v1). Dense methods additionally require its
pinned embedding snapshot. Each run writes an exclusive manifest, per-case
outputs, call receipts and summary. Choose a fresh output directory.
[Evaluation methods](eval/README.md) explains preparation and scoring.

Public historical data may occur in model pretraining. Original human references
provide independent annotations; fresh expert assessment of this application's
answers remains a separate requirement. Scientific multi-paper coverage is an
independent release criterion tracked in the evaluation record.

[The frozen v3 protocol](eval/protocol-v3.json) records the selected configuration
before held-out evaluation. The original AI-draft BM25 selection stays preserved.

## Checks

```powershell
pwsh -File tools\check.ps1

# Optional browser behavior checks using installed Chrome:
npm ci
pwsh -File tools\check.ps1 -Browser
```

The normal regression suite uses deterministic fixtures. Browser tests cover
source navigation, session reset, errors, safe rendering and mobile layout.
Live model calls stay separate from ordinary CI.

## Corpus and scope

The collection focuses on retrieval, grounded generation, evaluation and
efficient adaptation. Acquisition records source metadata, permissions, hashes
and failures; parsing failures remain visible. Original PDFs and generated
indexes stay outside Git. Source licenses govern paper excerpts independently
of application code.

PyMuPDF preserves page/block/bounding-box locators. Native tables are retained
when their token coverage can be checked; uncertain layouts carry
partial-extraction warnings. Project-local OCR recovers scanned text. Figures,
equations and experimental table associations still require source inspection.

Chunking is section-aware and targets 350 tokens for the title, section and
passage together. It uses no fixed overlap, prefers table-row split boundaries
and rejects final embedding inputs above 512 tokens. `paper-lens stats` and
`/api/stats` expose this policy from the same constants used by the parser. See
[Corpus and Data Pipeline](docs/03_CORPUS_PIPELINE.md) for the full data path and
its quality boundaries.

PyMuPDF is dual-licensed under AGPL 3.0 or an Artifex commercial license.
Review those terms before distributing or publicly hosting an application that
uses it.

[The research and delivery plan](docs/PLAN.md) records the source research,
design alternatives and original targets. The service qualification exercises
an isolated HTTPS container, authentication, quotas and restart persistence.
Public hosting still requires an owned provider, valid deployment credentials
and routing; no owner's Copilot login is shared with public clients.
