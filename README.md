# Paper Lens

I built Paper Lens to make research answers inspectable: ask a question, read
the supporting passages and open the original paper at the cited page.

The application combines lexical and dense retrieval, offers an explicit
reranking comparison and generates source-linked answers through Copilot CLI.
It explains missing evidence and preserves the experimental conditions attached
to reported numbers.

The local collection contains **995 indexed papers and 56,866 passages**.
BM25 is the default selected from the development comparison; dense, hybrid
and reranked retrieval remain available. [Measured results](eval/RESULTS.md)
record the comparisons, evidence controls and remaining limitations.

BM25 is the fast default, rather than a universal winner. Hybrid search and
hybrid plus reranking are available for both search and answers. Each branch
retrieves up to 50 candidates independently of the eight-passage answer context.
[Retrieval design](docs/05_RETRIEVAL_DESIGN.md) explains the pipeline, the reel
review and the measured tradeoffs.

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
    P[Permitted papers] --> I[Page and block extraction]
    I --> S[SQLite metadata and BM25]
    I --> V[Exact dense index]
    Q[Question] --> R[BM25, dense or hybrid retrieval]
    S --> R
    V --> R
    R --> A[Bounded evidence and Copilot CLI]
    R --> X[Optional cross-encoder]
    X --> A[Bounded evidence and Copilot CLI]
    A --> C[Citation-ID checks and source panel]
```

One Python process serves the API and a small browser client. SQLite FTS5 handles
lexical retrieval; FastEmbed and NumPy provide the dense baseline. Parsing and
index construction run through separate commands.

Generation reuses the owner's inference module from
[inspection-finding-triage](https://github.com/ntnguyen-so/inspection-finding-triage).
Each inference session has no tools, MCP connections or repository instructions.
Receipts retain the observed model, usage and cleanup outcome. The project makes
no Azure calls; Copilot account usage still applies.

The source panel verifies where a citation points. Semantic support is assessed
separately against source evidence.

## Evaluation

The evaluator compares `bm25`, `dense`, `hybrid` and `rerank`. Evaluator-only
no-evidence and annotated-evidence conditions help separate retrieval failures
from synthesis failures. Runtime answering never reads evaluation labels.

```powershell
uv run paper-lens evaluate retrieval `
  --database data\index\corpus.sqlite `
  --cases eval\cases\papers.jsonl `
  --output runtime\eval\retrieval-dev-001 `
  --split dev --modes bm25,dense,hybrid,rerank --limit 8
```

Evaluation commands write a manifest, per-case outputs and a summary. Run
directories preserve failed and partial observations. Hosted generation requires
an explicit `--enable-live`. Choose a fresh output directory for each run;
the example uses the reported eight-passage context budget.

[The frozen selection](eval/selection.json) records the development-only choice
before test retrieval. The benchmark contains 160 source-aligned AI drafts,
split into 60 development and 100 test questions by supporting-paper family.
Independent human review remains outstanding.

On the original frozen test set, BM25 retrieves 75.00% of annotated evidence at eight
passages and answers 66/87 questions labeled answerable. Cached warm retrieval
p95 was 0.997 seconds in the original cached run. Multi-paper comparisons remain
the main limitation: 18/25 cause abstention. These are preliminary measurements
against AI-authored labels.

Rerank achieves 78.74% on that original test set, ahead of BM25. Development
results favor BM25 instead. A subsequent 50-candidate development comparison
keeps that recall ordering: 77.99% BM25, 76.73% hybrid and 75.79% rerank.
Hybrid's candidate union covers more annotated evidence, but fusion and final
ranking lose some of that coverage. More stages alone do not guarantee better
answers.

[Evaluation methods](eval/README.md) explains evidence coverage, ranking,
answerability, citation-ID checks and AI-judge limits. Human review is recorded
only when it actually happens. AI-authored drafts remain clearly labeled.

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

PyMuPDF preserves page/block locators. Complex tables, equations and reading
order require additional scrutiny. Interpret experimental findings in their
reported setting.

PyMuPDF is dual-licensed under AGPL 3.0 or an Artifex commercial license.
Review those terms before distributing or publicly hosting an application that
uses it.

[The research and delivery plan](docs/PLAN.md) records the source research,
design alternatives and original targets. The workstation demo binds
to loopback; a public deployment needs its own service-authentication and usage
review.
