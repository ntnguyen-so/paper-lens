# Retrieval design

I separate candidate retrieval, ranking and the evidence sent to the answer
model. Each stage has a bounded input, an inspectable output and its own
measurement.

## What the reel gets right

The [referenced reel](https://www.instagram.com/reels/Dga8JhzS3Rm/) contrasts a
basic chunk/embed/retrieve application with a more deliberate implementation.
Its technical segment at roughly 10-17 seconds shows hybrid retrieval,
reranking, query reformulation and retrieval evaluation. The query diagram also
shows multi-query fusion. Around 28-30 seconds, the agent discussion emphasizes
scoped tools and explicit state.

I inspected the public playable embed and its visible subtitles and diagrams.
These are architectural ideas, rather than evidence that one retrieval method
wins on this collection. The later coaching promotion is separate from the
technical review.

Paper Lens already separates ingestion from requests, preserves source versions,
resolves follow-ups, checks citation IDs and evaluates retrieval separately from
generation. The answer model has no tools. A fixed request workflow provides its
control boundary; an autonomous agent loop would add cost without addressing the
observed retrieval failure.

## Gaps corrected

Previously, requesting eight results retrieved only 24 candidates per branch.
Changing the display limit changed the upstream search and could change an
existing result's rank. The merged pool was then capped at 30 before reranking.
This made the first stage unnecessarily narrow and obscured where evidence was
lost.

Candidate depth is now independent of the eight-passage answer context:

```mermaid
flowchart TD
    Q[Question and explicit paper scope] --> H{Dependent follow-up?}
    H -->|Yes| W[One bounded standalone-query rewrite]
    H -->|No| M[Selected retrieval method]
    W --> M
    M --> B[BM25: up to 50 candidates]
    M --> D[Dense: up to 50 candidates]
    B --> F[Hybrid: deduplicate by chunk ID and apply RRF]
    D --> F
    F --> R[Optional pinned cross-encoder: up to 50 candidates]
    B --> C[Top 8 passages and 32000-character evidence budget]
    D --> C
    F --> C
    R --> C
    C --> A[Tool-free answer or explicit missing evidence]
    A --> V[Validate supplied citation IDs]
```

The selected method determines which branches execute. BM25 and dense remain
standalone baselines; hybrid combines them; rerank adds cross-encoder scoring
after fusion. The diagram shows alternatives, rather than running every branch
for every request.

The reranker now resolves an explicit repository revision and records hashes of
its ONNX model, tokenizer and configuration. It no longer relies on whichever
revision happens to be the model repository's default. Request-local traces
record candidate IDs, branch counts, stage durations and the actual reranker
identity. Corpus changes during reranking produce an explicit error.

The browser's method selection now applies to answers as well as search.
The answer receipt identifies the method actually used. Per-request overrides
leave subsequent requests and the configured server default unchanged.

## Why a more complex method can lose

BM25 preserves exact names, acronyms and technical terminology. Dense retrieval
can recover paraphrases but can also introduce plausible, irrelevant neighbors.
RRF combines ranks rather than proving either list correct. A cross-encoder can
only reorder the candidate evidence it receives.

The small general-purpose embedding model and MS MARCO reranker are starting
points for scientific papers. Domain mismatch is a plausible contributor, not
an established diagnosis without a model ablation.

In the original experiment, BM25 had higher development recall: 77.99%, compared
with 76.73% for hybrid and 75.79% for rerank. On the original test set, rerank
scored 78.74%, ahead of BM25's 75.00%. BM25 was the development-selected
quality/latency default, rather than a universal winner.

[The revised development comparison](../eval/results/retrieval-dev-candidates50)
uses the same source-aligned cases and a wider fixed candidate pool. Original
observations and the original selection record stay unchanged. Because the
original test results have already been inspected, subsequent results on those
cases are regression measurements, not a new untouched holdout.

## Production boundary

At 56,866 passages, exact dense search and SQLite remain a useful, measurable
baseline. A separate vector service or agent framework should address a measured
constraint. Query expansion is also an experiment: useful reformulations must
earn their extra calls through better evidence coverage and answer quality.

This is a single-user workstation application. Public service delivery still
requires authentication, per-tenant access control, shared admission control,
deployment operations and dependency-license review. Human review of benchmark
labels and answers remains outstanding. More retrieval stages alone establish
neither production readiness nor expert accuracy.

## References

- [Sentence Transformers: retrieve and rerank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
  separates a broad candidate set from a small final result set.
- [Microsoft: hybrid search](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview)
  explains lexical precision, vector recall and RRF; its semantic-ranker example
  also distinguishes candidate depth from returned results. This is a design
  reference; Paper Lens makes no Azure calls.
- [Recorded experiments](../eval/RESULTS.md) retain quality, latency, failures and
  the limitations of AI-authored labels.
