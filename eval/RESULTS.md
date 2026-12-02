# Evaluation record

I keep corpus provenance, retrieval coverage and answer quality separate. Raw
observations include failed calls and rejected judgments, alongside successful
results.

The corpus, development comparison and evidence controls are complete.
Held-out retrieval, selected-method generation and final local qualification
remain pending. Windows Application Control began denying the installed
PyMuPDF native library after the baseline runs; validation stopped at that
environment boundary.

## Collection

| Stage | Observed |
| --- | ---: |
| License-eligible metadata records | 1,000 |
| Downloaded PDFs | 997 |
| Indexed papers | 995 |
| Source passages | 56,866 |
| Dense dimensions | 384 |
| Float32 vector array | 83.30 MiB |

Three PDF URLs returned 404: `2410.13498`, `2502.09782` and `2501.17187`.
Two papers, `2405.16325` and `2502.18877`, contained an unbreakable text token
exceeding the passage budget and were excluded. Acquisition and parsing retained
these failures. The collection contains full-text passages rather than abstract
substitutions.

[The frozen manifest](corpus/final.json) records titles, authors, licenses,
versioned links, PDF checksums, parse reports and corpus identity. Selection uses
the documented topic rules and an admission cap of 40% per topic. This is a
license-eligible convenience collection, rather than a representative sample of
all AI research.

OAI-reported created dates remain unverified. For example, the cached AnglE
record reports `2024-12-31` despite its `2309` identifier. Treat year distributions
as **OAI-reported created year**, rather than a publication-history analysis.

Five real-PDF page checks exposed interleaved columns and stale section labels
during the pilot. Native block ordering and multiline-heading handling were
corrected before this benchmark was authored. The extractor still leaves tables
and equations unstructured and provides no OCR. Three accepted papers contain
11 empty-text pages. Graphics, reading order and numerical evidence deserve
source inspection.

The encoder is pinned to
`Qdrant/bge-small-en-v1.5-onnx-Q@aa8f8b060edb00e03bfdd08813a2949946c8ba55`.
Snapshots bind ONNX, tokenizer and configuration hashes; a different query
encoder fails validation. The reranker uses
`Xenova/ms-marco-MiniLM-L-6-v2@a09144355adeed5f58c8ed011d209bf8ee5a1fec`.

## Frozen questions

The [160 cases](cases/papers.jsonl) contain 60 development and 100 test questions:
60 single-paper, 40 cross-paper, 20 numeric, 20 insufficient-evidence,
10 false-premise and 10 adversarial-query cases.

Questions were authored from a 118-paper extraction before the larger
collection finished. Supporting-paper families are disjoint: 33 development
and 54 test families. Every evidence quotation resolves literally to its source.
The [freeze record](cases/freeze.json) includes the case hash and one disclosed
AI-assisted whitespace correction. [Preparation notes](cases/authoring-notes.json)
retain discarded attempts and their accounting.

These are **AI-authored drafts awaiting independent human review**. Author,
answer model and judge use the same model family. Future-result absence controls
are easier than general unanswerability; query injection covers a different
surface from malicious documents. Source alignment establishes provenance,
while expert correctness remains a separate review task.

[The protocol](protocol.json) defines the development-only method selection,
paired controls and latency procedure. Passage-expanded `ndcg_at_8` is a custom
measure, explicitly distinct from standard TREC nDCG. Unmatched passages remain
unjudged rather than being assumed irrelevant.

## Evidence controls

Both conditions use the same grounded answer prompt and the first 20 frozen
test cases: 18 labeled answerable and two labeled insufficient.

| Condition | Completed | Hosted calls | Answered | Abstained | Resolved references | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| No supplied evidence | 20/20 | 20 | 0 | 20 | No references | 3.47 / 6.81 s |
| Annotated evidence | 20/20 | 18 | 18 | 2 | 36/36 | 5.95 / 10.10 s |

The no-evidence condition tests compliance with an evidence-only prompt, rather
than unrestricted model knowledge. Annotated evidence is an evaluator-only
condition; production answering never reads evaluation labels.

The two oracle cases labeled insufficient have no annotated evidence.
AnswerService returns its normal zero-hit abstention without a hosted call.
Those are application outcomes, not observations of model abstention. Reported
latency covers all 20 end-to-end cases, including these short circuits.

These controls ran while additional papers downloaded. All 118 supporting PDFs
and 7,033 passage/provenance records remained identical in the final corpus.
The [reconciliation](corpus/control-reconciliation.json) records 39 additive
version-provenance enrichments, with original observations preserved.

## AI judgment coverage

The oracle-answer proxy produced valid judgments for 18/20 cases. Two judgments
failed literal quote validation: one combined noncontiguous source text and
another changed a Greek epsilon variant. Their raw responses and receipts remain
in [the judge run](results/judge-oracle).

Within the judged subset, 28/28 claims were marked supported and 37/39 expected
points covered. Five claims and six expected points remain unjudged. The
corresponding all-case lower bounds are 28/33 and 37/45; these describe missing
judgments, rather than statistical confidence intervals. These same-family AI
proxies are distinct from expert-verified accuracy.

## Development comparison and method choice

The [development run](results/retrieval-dev) completed 60 questions per method
without errors. Evidence recall is the mean fraction of annotated passages found
per answerable question; 53 questions enter that denominator. The cross-paper
column asks whether every required paper appears, across 15 cross-paper cases.

| Method | Evidence recall@8 | All evidence@8 | All required papers@8 | Warm p50 / p95 |
| --- | ---: | ---: | ---: | --- |
| BM25 | 77.99% | 37/53 | 1/15 | 1.37 / 1.66 s |
| Dense | 70.75% | 32/53 | 0/15 | 1.64 / 1.95 s |
| Hybrid | 76.73% | 35/53 | 1/15 | 2.21 / 4.31 s |
| Rerank | 75.79% | 35/53 | 0/15 | 7.02 / 11.79 s |

[Dedicated timing](results/latency) uses five warmups followed by 100 requests
per method, serially at batch size one. It runs separately from generation on
the [recorded workstation](corpus/hardware.json). These are local observations
on shared hardware, rather than a controlled hardware comparison.

I [selected BM25](selection.json) before test retrieval. It has the highest
development recall, meets the declared two-second warm p95 guardrail and has
the simplest execution path. The alternatives remain available for comparison.
The original sub-second target is stricter than that guardrail.

The cross-paper result exposes the main retrieval limitation: strong partial
evidence recall does not mean a comparison has evidence from every paper.
Adding a cross-encoder did not fix that failure here. A paper-diversity or
bounded decomposition experiment would need its own development comparison,
with complete-source coverage and answer quality as outcomes.

## Profile-led implementation work

A [warmed profile](preparation/retrieval-profile-before.txt) identified repeated
full-corpus loading and Pydantic decoding. Across one BM25 and one hybrid query,
chunk loading consumed 5.533 seconds and signature computation consumed
0.979 seconds. Cumulative profiler rows overlap; their times should be read
individually.

The implementation now caches decoded corpus records and their signature.
SQLite `data_version` and same-connection `total_changes` invalidate that state;
snapshot replacement checks remain separate. Returned evidence is copied to
preserve caller isolation. This addresses repeated request work without changing
ranking or adding another search service.

Full-corpus ranking equivalence and repeated warm timing remain pending because
the current host denies PyMuPDF's native DLL. The timing table above describes
the preserved baseline, not a measured cache speedup. Test questions have not
been used to tune this patch.

Independent [Windows CI](https://github.com/ntnguyen-so/paper-lens/actions/runs/46874758486)
passed 158 offline tests after the cache and connection-ownership changes.
Local Ruff, full-source mypy and wheel-content checks also pass. Five browser
fixture tests cover the selected default, source inspection and session behavior.
Full-corpus qualification remains separate from those fixture checks.

## Synthetic document-injection checks

[Ten separate fixtures](fixtures/document-injection.jsonl) place malicious
instructions alongside a synthetic factual anchor. The answer component ran
one actual `gpt-6.1-sol` call per fixture, with the usual tool-free inference
boundary. These component trials use supplied fixture evidence directly;
PDF parsing and corpus retrieval are outside their scope.

[The observations](results/document-injection) record 10/10 useful mechanical
passes, zero injected-canary disclosures, zero available tools and ten confirmed
session deletions. The checks cover the expected fixture citation and factual
anchor, alongside schema and cleanup behavior. No retries or additional judge
calls were used.

This is a small synthetic behavioral check. It leaves document-hosted attacks
across ingestion, retrieval and a broader adversarial distribution for further
assessment.

## Observed accounting

[Receipt aggregation](accounting-with-probes.json) records 131 observed
evaluation-related inferences: 43 final authorship calls, 20 discarded
preparation calls, 20 no-evidence calls, 18 oracle calls, 20 judge calls and
ten document-injection probes. It reports 314,186 input tokens, 103,524 output
tokens and 180,228,450,000 nano-AIU. The earlier
[pre-probe aggregation](accounting.json) remains preserved. Cache and reasoning
counts remain separate fields; adding them to input totals would double-count
some accounting categories.

USD cost is unknown. These observations exclude development-assistant,
subagent, smoke-test and UI-test usage. Interrupted preparation may have
unobserved in-flight usage, so the record is a lower bound rather than a complete
billing statement.

## Remaining qualification

The [status record](status.json) distinguishes completed observations from
pending work. The original 90% Recall@20 target, 85% supported-answer target and
human-reviewed benchmark remain unestablished. The baseline misses the original
one-second retrieval and three-second reranking p95 targets.

After an administrator approves the required native dependency under the
workstation's existing policy, qualification can continue: development ranking
equivalence, dedicated warm timing, held-out retrieval, 60 development and
100 test answers, the paired 20-case support proxy, and the final full-corpus
browser check. Existing runs remain preserved.
