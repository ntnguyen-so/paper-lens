# Retrieval design

Paper Lens separates candidate retrieval, ranking, and evidence packing sent to
the answer model. Each stage has a bounded input, an inspectable trace, and its
own measurement.

## Architectural separation and control boundaries

Ingestion runs offline, separate from request handling, and preserves immutable
release versions. At request time, follow-up rewriting, retrieval planning,
candidate ranking, citation verification, and sufficiency review are distinct
stages with explicit state transitions.

The answer model has no tools. A fixed request workflow bounds call count,
latency, and paper scope. An open-ended autonomous agent loop would increase
latency and variance without solving the primary failure mode observed in
evaluation: locating complete multi-paper evidence within a fixed context
budget.

## Candidate depth and method selection

Early builds tied candidate depth to the display limit: requesting eight results
fetched only 24 candidates per branch and capped the merged pool at 30 before
reranking. Changing the display limit altered upstream rankings and obscured
where relevant passages were lost.

Candidate depth is now independent of the bounded answer context:

```mermaid
flowchart TD
    Q[Question and explicit paper scope] --> H{Dependent follow-up?}
    H -->|Yes| W[One bounded standalone-query rewrite]
    H -->|No| M[Selected retrieval method]
    W --> M
    M --> B[Lexical: up to 50 candidates]
    M --> D[Dense: up to 50 candidates]
    B --> F[Hybrid: deduplicate by chunk ID and apply RRF]
    D --> F
    F --> R[Optional pinned cross-encoder: up to 50 candidates]
    B --> P[Optional bounded plan and scoped searches]
    D --> P
    F --> P
    R --> P
    P --> C[Source-scoped context and 32000-byte evidence budget]
    C --> A[Tool-free answer or explicit missing evidence]
    A --> V[Exact witness checks and separate answer review]
```

The selected method determines which branches execute. Lexical and dense remain
standalone baselines; hybrid combines them via reciprocal rank fusion (RRF);
rerank adds cross-encoder scoring after fusion. The diagram shows selectable
execution paths; one request executes only its configured path.

The reranker resolves an explicit repository revision and records hashes of its
ONNX model, tokenizer, and configuration instead of tracking a floating default
branch. Request traces record candidate IDs, branch counts, stage durations,
and the pinned reranker identity. Corpus changes during reranking produce an
explicit error.

The browser's method selection applies to answers as well as search. The answer
receipt identifies the method used, and per-request overrides leave subsequent
requests and the configured server default unchanged.

## Bounded multi-source answering

The adaptive workflow plans at most three independently searchable intents.
Explicit paper scopes remain enforced throughout planning and retrieval.
Missing subjects receive their own search; a source catalog supplies identity
without requiring a title-heavy query.

Evidence selection reserves distinct passages per intent. Hybrid selection also
preserves lexical and dense branch candidates so fusion consensus cannot consume
every reserved slot. For a planned comparison, discovery results identify
subjects while scoped searches drive final ranking. Duplicate passages and
near-identical text are removed before context packing. The budget starts at
eight passages and allows 16 per explicitly selected paper, capped at 32.
The same 32,000-byte ceiling bounds drafting and review evidence. Flat and
adaptive conditions share this policy.

The complete workflow shares a four-call ceiling and a 110-second deadline.
A single repair allowance covers malformed answer or review output. Generation
and review receive source-qualified evidence and must provide exact quotations.
Literal validation checks quotation identity; the separate model review assesses
semantic support. Both stages retain receipts and failures.

The flat control uses one retrieval query with the same answer/review contract
and evidence budget. Development measurements therefore separate retrieval
planning from changes to the generation prompt.

## Why a more complex method can lose

Lexical search preserves exact names, acronyms, and technical terminology. Dense
retrieval recovers paraphrases and can also introduce plausible, irrelevant
neighbors. RRF combines rank positions without proving either list correct. A
cross-encoder can only reorder the candidate pool it receives.

The small general-purpose embedding model and MS MARCO reranker are starting
points for scientific papers. Domain mismatch is a plausible contributor, though
diagnosing it requires a model ablation.

In the original AI-draft experiment, lexical search (`bm25` alias) had higher
development recall: 77.99%, compared with 76.73% for hybrid and 75.79% for
rerank. On the original test set, rerank scored 78.74%, ahead of lexical's
75.00%. Lexical search was the original development-selected quality/latency
default for that cohort, not a universal winner. On the subsequent independent
human-labeled benchmark (QASPER + HotpotQA), dense retrieval led at 83.46%
recall@8 and became the shipped default.

[The revised development comparison](../eval/results/retrieval-dev-candidates50)
uses the same source-aligned cases and a wider fixed candidate pool. Original
observations and the original selection record stay unchanged. Because the
original test results have already been inspected, subsequent results on those
cases are regression measurements, not a fresh holdout.

## Production boundary

At this collection's scale, exact dense search and PostgreSQL lexical search
provide a measurable baseline. A separate vector service or agent framework
would need a measured scaling or recall bottleneck to justify its operational
cost. Query expansion follows the same rule: reformulations use a small general
academic-question taxonomy and must earn their extra searches through measured
evidence coverage.

The [single-instance service](06_OPERATIONS.md) provides authentication,
HTTPS enforcement, CSRF protection, bounded admission, persistent daily quotas,
and request metrics. Its container qualification exercises actual HTTPS
requests, provider failures, and restart persistence. The service uses one
shared corpus; document-level tenant isolation and distributed scheduling
require a separate design.

Independent human annotations come from QASPER and HotpotQA. A separate
human-label-derived cohort measures scientific two-paper questions. The
[evaluation record](../eval/RESULTS.md) keeps these populations separate.
Scientific complete-evidence coverage and fresh expert answer review remain
explicit limits on the product's claims.

## References

- [Sentence Transformers: retrieve and rerank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
  separates a broad candidate set from a small final result set.
- [Microsoft: hybrid search](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview)
  explains lexical precision, vector recall, and RRF; its semantic-ranker
  example also distinguishes candidate depth from returned results. This is a
  design reference; Paper Lens makes no Azure calls.
- [Recorded experiments](../eval/RESULTS.md) retain quality, latency, failures,
  and the limitations of AI-authored labels.
