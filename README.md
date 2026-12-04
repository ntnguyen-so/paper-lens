# Paper Lens

Paper Lens helps a research reviewer decide whether the available papers support
an answer. It turns a question into an answer or explicit abstention, exact source
quotations and links to the cited paper pages, so the reviewer can accept,
challenge or inspect the evidence rather than trust an opaque summary.

The agent is evaluated as a bounded decision workflow, not just as an
implementation demo:

- **Retrieval and sources:** evidence recall and scientific source completeness.
- **Answer gate:** supported-complete results combine source coverage, answer
  support and valid witness quotations against a frozen threshold.
- **Abstention:** answerability errors and failed attempts remain visible.
- **Bounded operation:** at most three search intents, one corrective lookup per
  missing comparison paper, four inference calls and a 110-second deadline.

Business value is evaluated with defensible operational proxies: whether an
answer is reviewable, whether every citation remains traceable to a release and
page, whether releases activate and roll back reliably, whether provider sessions
clean up, observed latency and provider usage, and the follow-up burden exposed
by abstentions and failures.

[Measured results](eval/RESULTS.md) preserve development selection, held-out
evaluation, failed attempts and the failed scientific multi-paper qualification.

![Paper Lens with hybrid retrieval and reranking selected](docs/assets/paper-lens-rerank-desktop.png)

[Mobile layout](docs/assets/paper-lens-rerank-mobile.png)

## Run locally

Requirements: Windows, Python 3.11 or 3.12, `uv`, and an authenticated GitHub
Copilot account. Corpus acquisition and first-time embedding setup need internet
access. The browser application runs on your workstation.

```powershell
uv sync --locked
pwsh -File tools\setup-copilot.ps1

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
uv run paper-lens search "text embedding cosine saturation" --mode bm25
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

One Python process serves the API and a small browser client. SQLite FTS5 handles
lexical retrieval; pinned FastEmbed models and exact NumPy cosine search handle
semantic retrieval. This corpus fits an in-process index. Parsing and index
construction run separately from requests.

The collection contains approximately 1,000 full-text AI/ML papers. BM25, dense,
hybrid and hybrid-plus-rerank are explicit alternatives. Each branch retrieves
up to 50 candidates independently of the answer context. Unscoped questions use
eight passages; selected papers receive 16 each, capped at 32 passages within
the same 32,000-byte ceiling. Dense is the development-selected default.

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
rollback and the reproducible Docker qualification.

## Operational status

Paper Lens is public, runnable and release-engineered. The verified 997-paper
release passed 358 offline tests, 12 browser fixtures, 61 HTTPS container checks
and independent Windows/Linux CI. Local and single-instance service profiles
cover immutable corpus releases, atomic activation and rollback, authentication,
CSRF protection, bounded admission, persistent quotas, restart persistence and
sanitized metrics.

## Evaluation

Agent quality is versioned separately from service qualification. Two fresh,
family-disjoint scientific-pair cohorts each recorded **9/20
supported-complete answers**, below the frozen **15/20** minimum. Both also
missed the frozen support/precision gates; the second cohort additionally missed
source-completeness and cited-recall thresholds. Thresholds were not changed,
consumed rows were not used for tuning, and the fresh main held-out was left
untouched because pair failure already blocked release.

The repository publishes its benchmark artifacts for auditability. The untouched
status above records what was observed before publication; those rows are no
longer a confidential future hold-out. Any new qualification must use a freshly
prepared, family-disjoint cohort that was not available during development.

Business evaluation uses measured proxies:

| Proxy | Current evidence |
| --- | --- |
| Reviewability and traceability | Exact quotations and release-, paper- and page-bound citations remain openable across rollback. |
| Release reliability | **61/61** HTTPS service checks passed, including restart persistence. |
| Cleanup | **367/367** held-out inference calls acknowledged disconnect and deletion; zero cleanup errors. |
| Latency and provider usage | Scientific-pair p95 was **73.31s** and **75.59s**; provider dollar cost is unknown. |
| Follow-up burden | Both workflows abstained on only **5/10** human-labeled unanswerable questions, leaving five answers for reviewer scrutiny. |

The current benchmark uses **120 original human-annotated QASPER and HotpotQA
cases**, split into 50 development and 70 test cases by source family. A separate
20-case scientific cohort pairs original QASPER questions and evidence; those
compound questions are programmatic and have no new human review. Historical
AI-authored cases remain a disclosed regression set.

On the frozen original-human test, adaptive answering reached **80.17% evidence
recall and 0.3715 token F1**, against 77.67% and 0.3497 for flat answering.
Scientific pairs improved complete-source coverage from **3/10 to 7/10**.
Both answer-F1 intervals include zero, and both workflows abstained on only 5/10
human-labeled unanswerable questions. [Full results](eval/RESULTS.md) retain
failures, denominators, latency, usage and the separate benchmark/deployment
corpora.

Flat and adaptive answering use the same answer/review contract and evidence
budget. Failed requests stay in the all-attempt denominator. Retrieval evidence,
human-reference token F1, citation validity and semantic correctness are separate
measurements.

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

PyMuPDF preserves page/block locators. Native tables are retained when their
token coverage can be checked; uncertain layouts carry partial-extraction
warnings. Project-local OCR recovers scanned text. Figures, equations and
experimental table associations still require source inspection.

PyMuPDF is dual-licensed under AGPL 3.0 or an Artifex commercial license.
Review those terms before distributing or publicly hosting an application that
uses it.

[The research and delivery plan](docs/PLAN.md) records the source research,
design alternatives and original targets. The service qualification exercises
an isolated HTTPS container, authentication, quotas and restart persistence.
Public hosting still requires an owned provider, valid deployment credentials
and routing; no owner's Copilot login is shared with public clients.
