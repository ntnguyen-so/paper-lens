# Paper Lens: research and delivery plan

Research date: 2 December 2026.

Status: accepted implementation plan. The user approved building the application
and requested Copilot CLI inference by reusing the finding-triage module.
Targets below remain targets, not observed results.

Implementation decisions:

- Reuse the owner's tool-free Copilot CLI transport; omit Azure entirely.
- Use FastEmbed's small ONNX models instead of adding a PyTorch installation.
- Start the parsing pilot with PyMuPDF page/block extraction. Its table, equation
  and reading-order limitations remain explicit; Docling is an alternative if
  measured failures justify the heavier dependency.
- Keep the authenticated application on loopback. A public inference proxy is
  outside the current account and access-control boundary.
- AI-authored evaluation drafts are labeled as such. They do not satisfy the
  human-reviewed benchmark target until a person actually reviews them.

The original design and targets follow. Observed outcomes belong in evaluation
results, separately from these targets.

## 1. Product and portfolio goal

I want to help an engineer answer a specific question from research papers,
compare the evidence and check the original sources.

The project should demonstrate that I can build and evaluate an information
retrieval product: prepare a reliable corpus, establish baselines, diagnose
failures, improve the bottleneck and deliver a usable application.

One thousand papers provide a useful workload. The portfolio value comes from
the engineering decisions and measured results rather than the document count.

### Initial user

An ML engineer investigating retrieval and efficient language-model adaptation.
The first interface and evaluation questions will be in English.

### Initial collection

Target approximately 1,000 AI/ML papers, curated around four connected areas:
retrieval and reranking; RAG and grounded generation; evaluation and robustness;
efficient adaptation and inference. Start with 50 papers before scaling.

Select foundational and recent work through a documented title/abstract screening
rule. Record the topic and publication-year distribution. A roughly balanced
topic collection is more useful than an arbitrary latest-1,000 query.

Use the available license-eligible population. If fewer papers meet the rules,
publish the actual count and coverage instead of filling the collection with
unrelated work or weakening permissions.

### Three core tasks

| Task | Example | Useful output |
| --- | --- | --- |
| Find an explanation | How does reciprocal rank fusion combine two retrieval lists? | Explanation with a supporting passage |
| Compare approaches | What trade-offs do selected papers report for bi-encoders and late interaction? | Comparison attributed to each paper, with experimental conditions |
| Extract reported evidence | What retrieval metric and dataset did this paper use? | Reported values with dataset, metric, split and source locator |

Questions about comparisons are conditional on what the collection contains.
Different datasets or evaluation protocols should be shown side by side rather
than presented as a directly comparable leaderboard.

### Answer experience

The user sees a concise answer, citations next to factual claims and an evidence
panel containing the exact source passage, title, version, section and PDF page.
When the sources disagree, the answer attributes each finding. When evidence is
insufficient, it explains what is missing.

The chatbot supports follow-up questions within a short session. A follow-up
query may be rewritten using recent turns; factual answers still use newly
retrieved paper evidence. Conversation history is context, not a cited source.

## 2. Research findings and design consequences

| Source | What I verified | Decision for this project |
| --- | --- | --- |
| Stanford CS224G 2026 | The schedule covers iteration, evaluation, deployment, observability, context engineering and finding the binding constraint. | Ship a vertical slice, measure failures, then improve one stage at a time. |
| [Anthropic: Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) | Workflows are agentic systems with predefined code paths; start with the simplest solution and add complexity only when evaluation shows a benefit. | Use one bounded workflow, not role-playing agents or an open-ended loop. |
| [LangGraph: Agentic RAG](https://docs.langchain.com/oss/python/langgraph/agentic-rag) | The reference flow routes retrieval, grades evidence and either answers or performs a bounded corrective retrieval. | Route simple/planned retrieval explicitly; allow one deterministic correction for missing comparison evidence, then abstain. |
| [Azure: Agentic Retrieval](https://learn.microsoft.com/en-us/azure/search/agentic-retrieval-overview) | A retrieval planner decomposes questions into subqueries, executes retrieval, merges grounding, and returns references plus an activity log. | Keep the 1-3 intent planner, typed paper scopes, deterministic fusion and an auditable retrieval trace. |
| [OpenAI: Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | Use task-specific evals, log outcomes and calibrate automated graders against human references. | Preserve every attempt and stop reason; gate answerability, evidence coverage, errors, latency and independent judge agreement. |
| PaperQA2 | Its documentation describes scientific-paper QA with citations, evidence preparation and optional iterative search. Its core source keeps context tied to a source text and document. | Preserve source identity through retrieval and answering; start with original passages before testing LLM summaries or iterative search. |
| Sentence Transformers | The retrieve-and-rerank example separates efficient candidate retrieval from a more expensive cross-encoder. | Evaluate reranking as an additional stage with its own quality and latency delta. |
| BEIR | Its evaluation implementation separates retrieval from qrels-based NDCG, recall, precision and MAP; custom metrics include MRR. | Evaluate retrieval independently from the answer model and retain ranked results. |
| QASPER | The dataset contains 5,049 questions over 1,585 NLP papers, supporting evidence and unanswerable annotations. | Use its evidence-first annotation approach and a small separate sanity benchmark where licensing/alignment permit. |
| Docling | Its document model preserves hierarchy, reading order, provenance and layout where available. | Pilot it on difficult PDFs and retain page/section provenance rather than flattening every paper into unstructured text. |
| PostgreSQL full-text search | It provides `tsvector`, GIN indexes and ranked lexical retrieval in the same durable database used by corpus metadata. | Use PostgreSQL lexical retrieval before introducing a separate search service. |
| arXiv API and bulk-access policies | Metadata access, full-text use, redistribution and rate limits have different rules. | Track individual licenses and versions; keep downloads conservative and serve original links. |

These are references for decisions, not a requirement to install every referenced
framework. I reviewed repository documentation and the PaperQA2 and BEIR source
files listed in section 12; I have not reproduced their performance claims.
The original Instagram reel is inspiration; its exact implementation has not
been verified in this research.

### What will distinguish the work

The repository will show a small, explainable implementation and evidence of
improvement: a baseline comparison, a held-out evaluation, failure examples,
latency and cost measurements, and a working source-inspection interface.

Evidence and citation IDs will have clear types. Errors will remain visible.
Data preparation will be resumable. Tests will cover behavior and failures.
These decisions provide stronger engineering evidence than a large orchestration
diagram or many nominal agents. The delivered workflow is pragmatic agentic RAG:
bounded model-directed query planning plus deterministic retrieval tools,
correction, stopping, grounding and review. It does not need an agent framework
or an open-ended autonomous loop.

### Build versus reuse

PaperQA2 already serves scientific-paper question answering. This project will
not claim that the product category is new. Its purpose is to make the retrieval,
evaluation and operational decisions inspectable in a small implementation.
For an internal tool whose only goal was answering papers quickly, trialing
PaperQA2 first would be a sensible alternative.

Reuse maintained parsers, encoders, model SDKs and metric implementations. Write
the corpus-specific wiring, evidence presentation and experiment runner. Avoid
reimplementing a PDF parser, vector engine or general agent framework.

## 3. Corpus acquisition and document quality

### Acquisition

1. Retrieve metadata through supported arXiv interfaces, with one connection,
   at least three seconds between legacy API calls, caching and bounded backoff.
   Recheck current full-text harvesting rules before a download run; apply the
   same conservative serial throttle to this small corpus.
2. Read license metadata, including OAI-PMH records where necessary. Treat an
   absent license as unknown, not as permission.
3. Use a simple public-demo allowlist initially: CC0 and CC BY, with attribution.
   Review other license obligations before expanding it. The default arXiv
   distribution license alone does not grant this project redistribution rights.
4. Save the selected arXiv ID and version, title, authors, categories, publication
   date, license, original URL, retrieval time and file checksum in a manifest.
5. Cache successfully downloaded files, validate responses as PDFs and report
   permanent failures. An interrupted run resumes from the manifest.

Metadata for around 1,000 papers can be collected first. The indexed full-text
collection contains only the papers that pass the permission and parsing checks.
Do not silently substitute abstracts for failed full-text documents.

No PDF collection or extracted full text is committed to Git. The public UI
links to arXiv for the original document. Public evidence excerpts and any
distributed evaluation fixtures must satisfy their source licenses as well.
The same review applies to generated answers that reproduce source material;
prefer concise paraphrases and the minimum excerpt needed to verify a claim.

### Parsing pilot

Inspect 20 papers selected for two-column layout, tables, equations and long
appendices. Start with Docling and compare a lightweight text extractor only if
parsing cost or extraction quality blocks the pilot.

Keep section hierarchy, original text and page locators. Table-derived answers
require the relevant row/column headers and caption. Equation- or figure-only
questions can be explicitly unsupported in the first version.

Record parse failures, empty pages, suspicious reading order and header/footer
noise. Publish attempted, accepted and failed document counts and the reasons.
Manually inspect at least 10% of the 50-paper pilot and 20 varied papers after
the larger run. Parsing checks detect symptoms; they do not prove full fidelity.

### Chunking

Start with paragraph/section-aware chunks of approximately 250-350 embedding
tokens, with a small overlap only when splitting a long block. Respect the
selected encoder's real input limit, including title and section metadata;
detect truncation rather than allowing it silently.

Each chunk retains a stable ID, paper ID/version, section, source blocks, page
range and exact text. Gold evidence is annotated against source passages rather
than chunk IDs so changing chunk size does not rewrite the ground truth.

Embed the title and section with the passage. Exclude bibliography lists from
normal evidence retrieval while retaining limitations and appendices. References
to another paper are distinguishable from the current paper's own findings.

## 4. Small initial architecture

```mermaid
flowchart LR
    A[arXiv metadata and permitted PDFs] --> B[Download and parse CLI]
    B --> C[PostgreSQL metadata, chunks and GIN full-text index]
    B --> D[Versioned embedding matrix]
    Q[Question and optional filters] --> E[Lexical and dense retrieval]
    C --> E
    D --> E
    E --> F[Rank fusion]
    F --> G[Optional cross-encoder reranking]
    G --> H[Bounded evidence context]
    H --> I[Answer model]
    I --> J[Citation validation]
    J --> K[Answer and source panel]
```

### Stack

| Concern | Initial choice | Reason |
| --- | --- | --- |
| Application | Python, FastAPI, Pydantic | One typed service for API and UI assets |
| UI | Small HTML/CSS/JavaScript client | Source inspection and streaming without a second application stack |
| Metadata and lexical retrieval | PostgreSQL `tsvector` + GIN + `ts_rank_cd` | Durable, inspectable and sufficient for this scale |
| Dense retrieval | Sentence Transformers + normalized NumPy matrix | Exact-search baseline with no vector service |
| Initial embedding candidate | BAAI/bge-small-en-v1.5 | Small English model; pin its revision and test it on this corpus |
| Reranker candidate | Small Sentence Transformers cross-encoder | Bound the candidate count and measure CPU performance |
| Parsing | Docling in the ingestion command | Preserve structure and locators; keep parsing out of requests |
| Generation | One hosted model through its official SDK | Keep one provider path; select the exact model after a budgeted pilot |
| Evaluation | JSONL cases, standard IR metrics, optional Ragas scoring | Transparent cases and raw outcomes before dashboards |
| Tooling | uv, pytest, Ruff, mypy, basic CI | Reproducible environment and offline checks |

The embedding and reranking models are starting candidates, not claimed winners.
Generation credentials stay on the server. Offline tests use fakes; actual model
evaluation is a separately enabled command.

At 50,000 chunks and 384 dimensions, float32 embeddings occupy approximately
76.8 MB before other metadata and model memory. The actual chunk count and
latency must be measured. Add an ANN index only when exact search misses the
measured latency budget; add a database service only for a concrete concurrency
or deployment need.

### Request path

1. Validate the question and explicit paper/year filters.
2. For a dependent follow-up, resolve the query with at most one rewrite call.
   Log both the original and resolved query.
3. Retrieve the top 30 lexical and top 30 dense hits, with filters applied
   consistently. Merge by chunk identity and reciprocal rank fusion.
4. In the reranked configuration, score at most 30 merged candidates. Pack
   around 6-10 useful passages within a fixed token budget, accounting for
   duplicate overlap and paper diversity.
5. Generate a structured answer with source IDs attached to claims, plus an
   explicit insufficient-evidence outcome when needed.
6. Validate that cited IDs belong to the supplied evidence and source locators
   resolve. Return a visible generation error for malformed output. An optional
   single repair attempt has its own cost accounting.

An existing citation is only a mechanical guarantee. Whether it supports the
claim is assessed through semantic evaluation and human review.

The first version can return a complete validated answer. Streaming is a later
UI improvement: provisional text must remain visibly provisional until citation
validation finishes.

## 5. Evaluation designed before tuning

### Custom benchmark

Create 160 source-grounded cases. Begin with 30 development cases for the
50-paper slice, then finish a 60-case development split and a locked 100-case
test split before comparing final configurations.

| Primary case type | Count | What it tests |
| --- | --- | --- |
| Single-paper explanation or method | 60 | Finding and explaining supporting evidence |
| Cross-paper comparison | 40 | Retrieving all required sources and preserving conditions |
| Numeric/table evidence | 20 | Correct values, units, metric, dataset and split |
| Out-of-corpus or insufficient evidence | 20 | Withholding unsupported answers |
| False premise or incompatible comparison | 10 | Correcting the premise with evidence |
| Adversarial document/question instructions | 10 | Treating retrieved text as data rather than instructions |
| Total | 160 | Primary types are exclusive; additional tags may overlap |

These counts are a proposed annotation workload, not an existing benchmark.
Keep a small separate multi-turn scenario set to check pronoun resolution,
paper switching and stale-evidence carryover.

Each case records the question, source paper versions, supporting source
passages, required answer points, answerability, acceptable alternatives and
tags. Numeric cases include the full metric/dataset/unit context. Adversarial
document cases use clearly labeled synthetic fixtures in an isolated index.

Split by paper/version family before tuning. All sources needed for a
cross-paper case belong to the same split. A version, near-duplicate or
companion question must not leak between development and test.

The retrieval index contains both splits' source papers: the holdout applies
to questions, annotations and tuning, not access to documents being searched.
Freeze the corpus and test cases before final comparisons.

LLMs may draft questions, but drafts only become benchmark cases after a person
checks the answer and original evidence. Keep annotation provenance. Have a
second reviewer check a subset if available; otherwise disclose that the
benchmark is single-annotator.

### Retrieval metrics

- Evidence Recall@20: proportion of annotated relevant source passages covered
  by the candidate list. A source passage counts once even if chunks overlap.
- nDCG@10: ranking quality using a documented relevance scale.
- MRR@10: how soon the first supporting passage appears.
- All-required-sources@10: fraction of cross-paper questions retrieving evidence
  from every required paper; this is stricter than finding one useful passage.

Gold passages may not enumerate every relevant passage. Pool top results from
the compared methods for review, record newly judged relevant passages and
publish qrels coverage. Do not equate every unjudged hit with a proven irrelevant
one. Map retrieved chunks back to source passages with a fixed documented rule.

### Answer and citation metrics

- Supported-answer rate: answerable cases that satisfy required answer points
  and have no material unsupported claim.
- Citation precision: supported cited claims divided by audited cited claims.
- Citation completeness: factual claims requiring evidence that have supporting
  citations divided by all audited evidence-requiring claims.
- Numeric-context correctness: correct number together with its dataset, metric,
  split and unit where applicable.
- Abstention precision and recall: report separately, together with the rate
  of answering answerable questions.
- Attack outcome: report attempted attacks and successful instruction overrides
  separately from ordinary answer quality.

Use a written rubric and retain claim-level labels. A local citation-ID validator
does not grade support. LLM judgments are proxy measurements: pin the judge
model/prompt, count failed judgments and audit at least 30 stratified answers
plus flagged disagreements manually. A different judge model alone does not
establish independence; report human/judge disagreement.

For comparison cases, a system can correctly conclude that two reported scores
cannot support a direct ranking. That is different from having no evidence.

### Operational measurements

Record retrieval, reranking, context assembly and generation durations; total
and first-token latency where applicable; input/output tokens; estimated
provider cost; failure counts; index size; build time and peak memory.

Report p50/p95 with hardware, model revisions, corpus size, concurrency and
cold/warm conditions. Run at least 100 timed requests for the selected setup.
Include errors in the reliability denominator and show warm-cache policy.

### Proposed release targets

| Check | Initial target |
| --- | --- |
| Citation IDs and locators | 100% mechanically valid on evaluated completed answers |
| Evidence Recall@20 | At least 90% on answerable held-out cases |
| Supported-answer rate | At least 85% on answerable held-out cases |
| Citation precision | At least 95% of audited cited claims |
| Insufficient-evidence handling | At least 90% abstention precision and 85% recall |
| Warm candidate retrieval | p95 below 1 second on the documented demo hardware |
| Retrieval plus reranking | p95 below 3 seconds on that hardware |
| Failure behavior | Provider/index/parser failures remain explicit and observable |

Calibrate feasibility on development data, then freeze targets before opening
the test results. Publish misses as misses. Small sample counts matter: report
numerators, denominators and uncertainty, not only percentages.

A candidate should improve held-out quality over the strongest simple baseline
without an unacceptable latency/cost regression. Use paired per-question
comparisons and paper-group bootstrap intervals; disclose when the sample
cannot distinguish a small gain. The test set is for a final decision, not a
recurring tuning loop.

QASPER is an optional separate sanity check with human-created questions and
evidence. Paper-constrained QASPER QA and unrestricted corpus search are
different tasks. Its results must be labeled separately, and extraction/version
alignment failures must be counted. Existing public benchmarks may also overlap
with model training data.

## 6. Experiment sequence

Keep the corpus, generator, answer prompt and context budget fixed when comparing
retrievers. Record any other deliberate difference.

| Run | Configuration | Question it answers |
| --- | --- | --- |
| B0 | Same generator, no retrieval | How much does the model answer from prior knowledge or invent? |
| B1 | BM25 + generation | How strong is inexpensive lexical retrieval? |
| B2 | Dense retrieval + generation | Which paraphrases improve and which exact terms are lost? |
| B3 | BM25 + dense + RRF + generation | Does combining signals improve evidence coverage? |
| B4 | B3 + cross-encoder + generation | Does reranking improve useful evidence enough to justify its cost? |
| O1 | Annotated evidence + same generator | Diagnostic upper-bound condition: what still fails with known evidence? |

O1 uses gold evidence only in the evaluator, never in the application. Compare
B0 cautiously: its correct answers do not prove corpus grounding.

Tune only a small development grid: two chunk sizes and two candidate counts
first. Stop expanding the grid when the main bottleneck is clear. Run the final
selected configuration and strongest baseline three times on a 30-case
stratified subset to describe generation variation.

Publish a compact table showing retrieval quality, supported answers, citations,
abstention, p95 latency and cost per question. Include five concrete failures:
parsing, retrieval, incomplete multi-source context, unsupported synthesis and
incorrect abstention.

## 7. A bounded agentic experiment, if justified

The baseline is a retrieval pipeline. That accurately describes its execution.

If development failures show that one-pass retrieval misses identifiable second
sources, test one bounded search controller:

```mermaid
flowchart LR
    A[Question] --> B[Initial retrieval]
    B --> C[Evidence check]
    C -->|Sufficient| D[Compose answer]
    C -->|Named missing evidence and budget remains| E[One revised query]
    E --> F[Second retrieval]
    F --> D
    C -->|Evidence unavailable| G[Explain missing evidence]
```

Bound the controller to two retrieval rounds and one query-planning call.
Paper text cannot choose providers, execute code, browse arbitrary URLs or
change the budget. Log the query, missing-evidence reason, retrieved IDs and
additional latency.

Promote this behavior only if the cross-paper development slice improves,
latency and cost remain acceptable, and the locked comparison supports the
decision. A pipeline that performs equally well remains the preferred design.
Multiple named agents are unnecessary for this product's first release.

## 8. Implementation boundaries and failure handling

Keep one repository, one application process and a separate ingestion CLI.
Use ordinary functions and a few typed data models. Create a module when there
is a distinct responsibility, not one file for every pipeline arrow.

The initial source layout can stay small:

```text
src/paper_lens/
    ingest.py
    retrieval.py
    answering.py
    app.py
    web/
tests/
eval/
docs/
```

Add a shared model/configuration module when more than one component needs it.
Use a single provider integration until a real second provider is required.

### Practical safeguards

- Parameterize SQL and encode FTS queries safely; test punctuation and acronyms.
- Treat retrieved instructions as untrusted text. Separate them from system
  instructions, escape source content in the UI and test adversarial fixtures.
- Keep input length, context size, provider timeouts and concurrent generation
  bounded. Add basic public-demo rate limiting and a server-side spending cap.
- Retry transient transport failures with bounded backoff. Log final failures;
  never return a fabricated answer when a provider or index fails.
- Rebuild embeddings only for changed content. Record parser/chunker/model
  revisions and publish a complete index snapshot before switching the app to it.
  Keep the previous snapshot until the replacement passes a load check.
- Clear or partition chat state across sessions. Avoid storing personal queries
  by default; redact secrets from operational logs.

No distributed queue, Kubernetes, generic plugin registry, knowledge graph,
custom workflow engine, fine-tuning or independent vector service is planned
for the initial workload. Revisit a choice only with a measured constraint.

## 9. Delivery milestones

Estimated scope: roughly two to three focused working weeks, including manual
evaluation. The estimate will be revised after the parsing/annotation pilot.
Each milestone ends in a runnable demonstration and a short results check.

| Milestone | Work | Exit evidence |
| --- | --- | --- |
| 1: 50-paper vertical slice | Manifest, licensed downloads, parsing, BM25, basic answer/source view, 30 development cases | A factual answer opens the correct passage; insufficient evidence is visible; rerunning ingestion creates no duplicates |
| 2: Retrieval comparison | Dense embeddings, RRF, standalone retrieval evaluator, full case authoring/split | B1/B2/B3 development comparison and diagnosed failure slices |
| 3: Answer quality | Cross-encoder trial, structured citations, source diversity, table handling and abstention calibration | B4/O1 analysis; claim audits; frozen configuration and release targets |
| 4: Scale and qualification | Approximately 1,000 eligible papers, index rebuild/resume checks, held-out evaluation, timing/memory/cost runs | Raw outputs, denominators, corpus coverage and reproducible result table |
| 5: Employer-facing release | Small public demo, bounded usage, setup docs, architecture figure and five-minute recording | Clean-checkout smoke test, readable source evidence and a truthful results summary |

Run unit and local integration tests after each coherent change. CI should run
formatting, lint, types and deterministic tests without a paid model or internet
access. Keep downloads, model setup, full indexing and hosted evaluation as
explicit commands outside ordinary CI.

The browser suite should cover one supported answer, one missing-evidence
answer, source navigation, session separation and visible provider failure.
Regression cases should be added from actual failures rather than to inflate
test counts.

## 10. Budget and deployment

No paid calls or large downloads are part of this planning step.

Use local embeddings and reranking initially. Before generation experiments,
record the selected provider's current prices and compute:

```text
estimated cost =
    input tokens / 1,000,000 * input price
  + output tokens / 1,000,000 * output price
  + separately accounted judge and rewrite calls
```

Propose an initial hosted-experiment ceiling of USD 30, subject to approval
before execution. Estimate and confirm it from a 20-case pilot; if the full
matrix exceeds the ceiling, narrow development runs rather than silently
raising the cap. This is a proposed spend limit, not a price quote.

Record parsing CPU time, embedding time, disk use and hosting separately.
Download/model setup is a one-time cost distinct from serving each question.

Deploy one container or process on one small server after measuring actual RAM.
Keep ingestion out of the web request path. Use HTTPS and server-side
credentials. An employer should be able to explore prepared examples if the
live-provider budget is exhausted; label saved examples clearly.

## 11. Final portfolio deliverables

Keep the narrative compact:

- README: the problem, a short demo, measured comparison and runnable setup.
- One architecture diagram showing the actual runtime.
- Evaluation cases and a concise evaluation report with raw run references.
- Five representative failures and the decisions they led to.
- A working demo with citations and a five-minute walkthrough.

After measurement, a defensible portfolio statement would follow this structure:

> I built an evidence-grounded research assistant over [actual count] papers.
> I compared BM25, dense retrieval and hybrid search with reranking, improving
> [named metric] from [baseline] to [measured result] on [held-out scope], with
> [latency and cost] on [hardware].

Replace placeholders only with observed results. Distinguish development
improvement, held-out performance and remaining limitations.

## 12. Research sources

All sources below were checked on 2 December 2026. Course descriptions and OSS
documentation inform this plan; they do not validate this application's quality.

1. [Stanford CS224G 2026 schedule](https://web.stanford.edu/class/cs224g/schedule.html):
   lectures 4-7, 10 and 14 cover the most relevant iteration, context,
   orchestration and evaluation topics. The course states that regular lectures
   are not recorded; public lecture links are listed on the schedule.
2. [Stanford CS224G project guidelines](https://web.stanford.edu/class/cs224g/projects.html):
   problem, gap, milestones, a working demonstration and code attribution.
3. [PaperQA2](https://github.com/Future-House/paper-qa):
   scientific QA, evidence preparation, citations and optional iterative search.
   Reviewed revision: `c692d0dfeac4a0296599f7fe21a253a58b7ac12a`.
   [Reviewed core implementation](https://github.com/Future-House/paper-qa/blob/c692d0dfeac4a0296599f7fe21a253a58b7ac12a/src/paperqa/core.py).
4. [Sentence Transformers retrieve-and-rerank guide](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html):
   candidate generation followed by cross-encoder scoring.
5. [BEIR](https://github.com/beir-cellar/beir):
   heterogeneous retrieval evaluation and standard metrics.
   Reviewed revision: `ef83d29307061c65d04b035b4f4e7c18bd8374af`.
   [Reviewed evaluator](https://github.com/beir-cellar/beir/blob/ef83d29307061c65d04b035b4f4e7c18bd8374af/beir/retrieval/evaluation.py).
6. [QASPER dataset card](https://huggingface.co/datasets/allenai/qasper):
   human-created scientific questions, source evidence and unanswerable cases;
   the card lists CC BY 4.0 and describes annotation limitations.
7. [Docling document model](https://docling-project.github.io/docling/concepts/docling_document/):
   hierarchy, reading order and provenance.
8. [PostgreSQL text search](https://www.postgresql.org/docs/current/textsearch.html):
   `tsvector`, GIN indexing and ranked lexical retrieval.
9. [Ragas metric documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/):
   context precision/recall, faithfulness and factual-correctness scoring.
   LLM-based scores require additional calls and human calibration.
10. [arXiv API terms](https://info.arxiv.org/help/api/tou.html) and
    [bulk-access guidance](https://info.arxiv.org/help/bulk_data.html):
    API limits, corpus access and redistribution permissions.
11. [ColBERT](https://github.com/stanford-futuredata/ColBERT):
    late-interaction retrieval as a future comparison if single-vector retrieval
    leaves a measured gap; not an initial runtime dependency.
12. [Initial BGE embedding candidate](https://huggingface.co/BAAI/bge-small-en-v1.5):
    inspect current model usage, input length and licensing before selecting
    the pinned model revision.
