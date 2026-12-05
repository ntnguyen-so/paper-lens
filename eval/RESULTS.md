# Evaluation record

This record separates agent quality from operational business-value proxies.
Agent evaluation covers evidence recall, scientific source completeness, the
supported-complete gate, abstention and bounded execution. Business evaluation
uses reviewability and traceability, release reliability, cleanup,
latency/provider usage and follow-up burden. Raw observations include failed
calls and rejected judgments alongside successes.

| Business proxy | Measured evidence |
| --- | --- |
| Reviewability and traceability | Exact quotations and release-bound citations remain resolvable across activation and rollback. |
| Release reliability | **61/61** actual HTTPS service checks passed. |
| Cleanup | **367/367** held-out inference calls acknowledged disconnect and deletion; zero cleanup errors. |
| Latency and provider usage | Scientific-pair qualification p95 was **73.31s** and **75.59s**; provider dollar cost is unknown. |
| Follow-up burden | Both historical workflows abstained on only **5/10** human-labeled unanswerable questions. |

These proxies do not assert ROI, adoption, time savings or scientific
correctness.

## Qualification record

The current candidate is **not production-qualified**. Corpus,
activation/rollback, browser and single-instance service checks passed, but the
separate scientific multi-paper semantic gate failed. Two fresh,
family-disjoint pair held-outs were each run once under frozen protocols and
each recorded **9/20 supported-complete**, below the frozen **15/20** minimum.
Production-v6 passed source completeness (0.95), cited recall (0.534), error rate
(0) and latency (p95 73.31s), but failed supported coverage and precision.
Production-v8 also failed source completeness (0.70) and cited recall (0.465);
it recorded zero runtime or judge errors and p95 75.59s.

The [aggregate qualification record](production-qualification-v6-v8.json) pins
protocol, case and implementation identities without exposing held-out content.
Thresholds were not weakened, consumed test rows were not used for tuning, and
the fresh main held-out remains untouched because pair failure already blocked a
release. Do not describe this system as production-ready.

Publication note (2026-12-04): repository publication makes committed benchmark
artifacts available for audit. “Untouched” describes their pre-publication
execution history, not continued secrecy. A future qualification must use a new
family-disjoint cohort that was unavailable during development.

### Production-candidate development evidence

Commit `8234d5b` is the current operational candidate. Windows, Ubuntu, browser
and Docker service-qualification jobs all passed in one
[CI run](https://github.com/ntnguyen-so/paper-lens/actions/runs/47513622317).
The deterministic suite recorded **601 passing tests** and the browser suite
recorded **14 passing scenarios**.

A fresh-output development run on answer-path commit `8527372` used the shipped
configuration:
adaptive dense retrieval, `gpt-6.1-sol` answers, `claude-haiku-5.5` review, the
four-call ceiling and the 110-second budget. All **20/20** cases completed with
zero runtime errors, zero review failures and complete accounting for all 50
inference calls. The workflow answered 17 of 18 answerable questions, correctly
refused both unanswerable questions, produced no false answers, and had observed
p50/p95 latency of **21.62/31.36 seconds**.

The independent `gemini-4-neon` proxy judge marked **17/17 answered cases
supported-complete**, with zero judge errors and zero label conflicts. This
exceeds the numeric 15/20 target on development data, but it is not a production
qualification: the cohort is public development data, the judge is fallible,
and no fresh expert-labelled deployed-corpus cohort was sealed before the run.
The historical frozen test failures remain authoritative until a new protocol
and cohort are declared and run once.

## Current hardening qualification

The current workflow has bounded query planning, source-scoped evidence
selection, exact witness quotations and a separate review. The
[v3 protocol](protocol-v3.json) freezes the selected configuration before its
held-out comparison. Historical AI-authored experiments remain below as a
separate record.

### Corpus and operations

The [v6 data qualification](results/data-qualification-v6-v1/summary.json)
accepted **997 papers and 57,860 passages**, with aligned FTS/provenance rows,
18,965 pages and 2,612 qualified native tables. Three source URLs returned 404;
no downloaded paper failed parsing. Incremental indexing reused 44,186 vectors
and encoded 13,674 changed inputs in 2,482.3 seconds.

Extraction reports mark **114 papers complete and 883 partial**, primarily
because complex table layouts could not be qualified. Native text remains
available with selected-page warnings. OCR recovered text from 10 of the 11
previously empty pages; the remaining page renders white and is explicitly
flagged. Seventy-one unscoped MuPDF engine log warnings remain in the retained
process log. These extraction checks establish traceability, rather than
scientific or semantic correctness.

[Actual activation and rollback](results/release-activation-v3/qualification.json)
used both full corpus releases. Borrowed investigations retained their original
sources across pointer changes, and citations from both releases remained
resolvable after rollback.

The current integrated gate passed **585 offline tests**, Ruff, formatting and
mypy. Service qualification passed **14 browser fixtures and 61 actual HTTPS
container checks**, including authentication, CSRF, read-only/non-root execution,
provider failures, quota accounting and restart persistence. The service test
uses a synthetic lexical fixture and an unreachable provider; it makes no
answer-quality claim.

[Independent Windows and Linux CI](https://github.com/ntnguyen-so/paper-lens/actions/runs/47513622317)
passed against `8234d5b`, including the browser suite and a fresh 61-check HTTPS
container qualification. Historical retained CI and service artifacts remain
under `eval/results`.

Separate [model-backed Linux checks](results/container-retrieval-v3)
exercised actual dense and cross-encoder search against the original 995-paper
release, without inference. On a two-CPU container, one persistent process took
26.03 seconds to open/inspect the release. Its first/warm dense searches took
13.01/1.03 seconds; first/warm reranked searches took 37.30/39.63 seconds.
These are individual cold/warm observations, not p95 estimates. Slow Windows
bind-mounted I/O was retained as a failed attempt; the measured runs used a
Linux-native volume.

### Independent development evidence

The [original-human cohort](human-v1) has 50 development and 70 test cases.
QASPER supplies scientific questions over explicitly selected papers; HotpotQA
supplies pooled Wikipedia comparison/bridge diagnostics. The
[scientific two-paper cohort](human-derived-cross-v1) has ten development and ten
test pairs, with original human facts/evidence and programmatic compound
questions. Its outcomes stay separate.

The final-code [direct retrieval comparison](results/human-retrieval-dev-v5)
used all 50 original-human development cases:

| Method | Human evidence recall@8 | Complete HotpotQA sources | Errors |
| --- | ---: | ---: | ---: |
| BM25 | 75.62% | 17/20 | 0 |
| Dense | 83.46% | 20/20 | 0 |
| Hybrid | 82.28% | 19/20 | 0 |
| Rerank | 83.04% | 19/20 | 0 |

Dense is the development-selected default. Its independent-label result differs
from the original AI-draft BM25 ranking. Reranking had similar recall with much
higher CPU latency; extra stages earn their place through measured outcomes.

Earlier eight-passage dense generation completed 49/50 cases per condition:
flat/adaptive all-attempt token F1 was 0.3629/0.3725, with evidence recall
0.8123/0.8346. These are development observations from the recorded v4 source.
The [v5 hybrid run](results/human-dev-adaptive-hybrid-v5) retained eight cleanup
failures in 50 attempts, reducing all-attempt F1 to 0.2924. Those failures are
transport outcomes, rather than evidence that hybrid ranking itself caused the
loss.

Completed Copilot sessions now disconnect before deletion. A subsequent
[six-question real smoke](results/human-dev-runtime-smoke-v6) completed every
case; all 15 observed calls acknowledged both disconnect and deletion. This
small qualification preserves the earlier failures and supplies no reliability
guarantee.

Scientific two-paper answering remains harder. The earlier dense adaptive
development run found complete annotated sources in 0/10 cases; the hybrid v5
run found 2/10. A separate verbatim-subquestion reranking diagnostic reached
4/10 with no planning or generation calls. It measures the supplied original
subquestions, rather than fresh model planning or answer quality.

Development context probes exposed unused byte capacity. The final protocol
allocates eight passages per explicitly selected paper, capped at 24, within
the same 32,000-byte ceiling for flat and adaptive conditions. Original-human
cases retain eight passages; scientific pairs use sixteen. Earlier results
remain labeled with their original cutoff.

The final matched scientific development ablation used that sixteen-passage
policy:

| Adaptive method | Completed | Human evidence recall@16 | Complete sources@16 | All-attempt answer F1 |
| --- | ---: | ---: | ---: | ---: |
| [Dense](results/scientific-cross-dev-dense-scoped-v6) | 10/10 | 45.83% | 3/10 | 0.2088 |
| [Hybrid](results/scientific-cross-dev-hybrid-scoped-v6) | 10/10 | 50.83% | 4/10 | 0.1883 |

All 61 observed calls acknowledged cleanup. Dense stays the default based on
the combined development evidence; hybrid retains a scientific evidence-coverage
advantage in this small sample. Neither result supports a claim of strong
scientific comparison accuracy. The website and product scope keep that
limitation visible.

### Frozen held-out comparison

The implementation was committed before test execution. Each flat/adaptive
condition ran once against all 70 original-human test cases and all ten
scientific pairs. Errors remain in the denominator with zero credit; no failed
test attempt was replaced. Both conditions use dense retrieval and the frozen
answer/review models.

These runs use the independent frozen benchmark corpora: 557 sources and 4,200
passages for the original-human cohort, and 40 papers with 1,943 passages for the
scientific cohort. They measure answering over those corpora, separately from
extraction qualification and the full arXiv deployment.

Original-human test, eight-passage context:

| Condition | Completed | Answer token F1 | Evidence recall | Complete HotpotQA sources | Cited evidence recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Flat](results/human-test-flat-v6) | 69/70 | 0.3497 | 77.67% | 29/30 | 70.44% |
| [Adaptive](results/human-test-adaptive-v6) | 70/70 | 0.3715 | 80.17% | 30/30 | 75.44% |

Evidence and cited-evidence recall have 60 answerable cases. Both conditions
abstained on only **5/10 human-labeled unanswerable questions** and
answered the other five. Separate review and literal quotation checks therefore
leave a substantial answerability gap. Flat additionally abstained on four
answerable cases and failed one request; adaptive abstained on three answerable
cases.

Scientific human-derived test, sixteen-passage context:

| Condition | Completed | Answer token F1 | Evidence recall | Complete sources | Cited evidence recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Flat](results/scientific-test-flat-v6) | 10/10 | 0.2647 | 41.50% | 3/10 | 32.67% |
| [Adaptive](results/scientific-test-adaptive-v6) | 9/10 | 0.2904 | 71.67% | 7/10 | 65.83% |

The [original-human comparison](results/human-test-comparison-v6.json) estimates
an adaptive-minus-flat F1 difference of +0.0217, with a descriptive paired
95% interval of **[-0.0085, 0.0610]**. The
[scientific comparison](results/scientific-test-comparison-v6.json) gives
+0.0257 **[-0.0803, 0.1159]**. Both F1 intervals include zero. Scientific
evidence recall improved by 0.3017 [0.0200, 0.5933] in this small, programmatically
paired sample. These intervals use 10,000 dataset-stratified paired bootstrap
samples, seed 2026; they estimate neither provider variance nor expert correctness.

One flat original-human request exhausted strict-JSON validation/repair. One
adaptive scientific request exhausted exact-witness validation. Their raw
responses, receipts and zero-credit outcomes remain recorded. Across all
**160 case attempts and 367 observed inference calls**, every call acknowledged
session disconnect and deletion; no cleanup error or unknown inference count
was observed. [Deduplicated accounting](results/heldout-accounting-v6.json)
retains the reported usage, with dollar cost unknown.

Observed flat/adaptive p50 was 11.65/14.89 seconds on the original-human cohort,
and 22.09/29.01 seconds on scientific pairs. Corresponding p95 was
23.18/24.89 and 30.27/47.57 seconds, including failures. Two independent
sequential condition streams shared the workstation. These are observations,
rather than a service-level latency promise.

The adaptive workflow improves observed evidence coverage, with additional
latency and calls. Its answer-quality advantage remains uncertain. Scientific
comparisons and answerability remain experimental; exact quotations and a
successful review do not establish that an answer is correct or complete.

### Activated local release

The persistent [loopback deployment](http://127.0.0.1:8090) now serves the
verified 997-paper release with dense retrieval by default.
[Live qualification](results/deployment-v6/qualification.json) obtained a real
Copilot answer, validated its witness quotation and resolved citations from both
the current and archived releases. The
[unmocked browser check](results/deployment-v6/browser.json) verified the corpus
count, semantic search and mobile layout with zero browser errors and no
additional inference requests.

The [wheel inspection](results/wheel-v6.json) verified packaged browser assets
and runtime modules. Public hosting still needs operator-owned provider
credentials, trusted TLS and deployment routing.

### Seen-corpus regression

The qualified 997-paper release also ran the original 160 AI-authored questions
through BM25 and dense retrieval: **320 attempts, zero execution errors**.
The [development](results/corpus-v6-ai-regression-dev) and
[seen test](results/corpus-v6-ai-regression-test) observations retain the original
annotations against the re-extracted corpus. On the 87 eligible seen-test
questions, evidence recall@8 was 65.61% for BM25 and 64.18% for dense; complete
cross-paper sources were 2/25 and 3/25.

These are seen, AI-authored regression checks over changed passage boundaries.
They provide neither a fresh holdout nor a controlled before/after estimate.
They do not change the development-selected method or establish scientific
comparison quality.

## Historical AI-authored qualification

The following measurements describe the original implementation, corpus and
AI-authored benchmark. Their original observations and failed judgments stay
unchanged.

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

The [selected-answer judge](results/judge-test-bm25-20) used the same first
20 test questions. It produced 18 valid judgments, marking 31/32 emitted claims
supported and 30/42 expected points covered. The two failed rubrics had incorrect
array lengths: `test-insufficient-013` and `test-cross-022`. Their answers contain
zero claims; three expected points remain unjudged. The all-case lower bound for
point coverage is 30/45.

The valid subsets differ between conditions. A
[descriptive common-valid comparison](results/paired-judge-comparison.json)
keeps 17 paired cases: oracle evidence covered 37/39 reference points, compared
with 27/39 for BM25. Conditioning on valid judgments can introduce selection bias;
this comparison accompanies the full judgment-coverage counts.

The single unsupported-claim proxy label also needs scrutiny. For
`test-cross-010`, the judge objected to describing a change from 50.94% to 71.96%
as 21.02 percentage points because the source used "21.02%". The arithmetic
supports a percentage-point difference, while interpretation of the source's
wording needs human review. The original 31/32 judgment is retained unchanged.

## Development comparison and method choice

The [development run](results/retrieval-dev) completed 60 questions per method
without errors. Evidence recall is the mean fraction of annotated passages found
per answerable question; 53 questions enter that denominator. Complete-source
coverage requires a hit matching an annotated evidence passage from every
required paper, across 15 cross-paper cases. Paper-ID presence alone is
insufficient; quote, page and section constraints also apply.

| Method | Evidence recall@8 | All evidence@8 | All required source evidence@8 | Baseline warm p50 / p95 |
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

## Held-out retrieval and answers

[Test retrieval](results/retrieval-test-k8) completed 100 questions per method
with zero errors. The evidence denominator is 87 answerable drafts; 25
multi-paper questions enter complete-source coverage.

| Method | Evidence recall@8 | All evidence@8 | All required source evidence@8 | MRR@8 | Custom nDCG@8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 75.00% | 58/87 | 2/25 | 0.600 | 0.619 |
| Dense | 71.46% | 56/87 | 3/25 | 0.491 | 0.542 |
| Hybrid | 74.52% | 59/87 | 3/25 | 0.566 | 0.602 |
| Rerank | 78.74% | 61/87 | 4/25 | 0.675 | 0.677 |

Reranking has higher recall on this test set, reversing its development ranking.
The BM25 choice stays frozen; this test result does not select a new default.
Reranking remains an explicit option with a higher measured CPU cost. Generation
was evaluated with the selected BM25 method only.

The separate [BM25 k=20 diagnostic](results/retrieval-test-bm25-k20) reaches
81.51% mean evidence recall, below the original 90% target. It finds every
annotated span in 65/87 answerable cases. Production context remains eight
passages.

[Selected generation](results/generation-test-bm25) completed every case without
an application or provider error:

| Split | Completed | Answered | Abstained | Resolved citation references | End-to-end p50 / p95 |
| --- | ---: | ---: | ---: | ---: | --- |
| [Development](results/generation-dev-bm25) | 60/60 | 40 | 20 | 115/115 | 7.24 / 11.06 s |
| [Test](results/generation-test-bm25) | 100/100 | 66 | 34 | 185/185 | 6.48 / 11.43 s |

On test, 66/87 questions labeled answerable received an answer and 21 received
an abstention. All 13 questions labeled insufficient received an abstention.
These are agreements with AI-authored labels, not expert correctness scores.
Citation resolution verifies the supplied source identity; claim support and
answer completeness remain separate measurements.

Eighteen of the 25 comparison questions caused abstention, compared with three
of 37 single-paper questions. Seven comparisons received an answer, which can
still be partial. Returning claims does not establish that every requested
comparison point was covered.

[Failure analysis](results/failure-analysis.json) retains category counts and
the first matching examples in frozen test order. In `test-cross-024`, retrieval
found the medical-coding paper but missed FACTS Grounding evidence, so the model
abstained. In `test-single-030`, it found the correct translation paper but
missed the LASER selection and evaluation-protocol passage. These expose
different problems: finding the right paper and selecting its relevant passage.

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

The [full-corpus equivalence check](results/retrieval-dev-cached/equivalence.json)
compared all 240 development observations: 1,920 ranked hits, their scores,
per-case metrics and aggregate quality metrics match exactly. Dedicated warm
timing is measured separately. The table above preserves the original baseline.
Test questions have not been used to tune this patch.

[The repeated warm run](results/latency-cached) completed another 100 timed
requests per method, after five warmups each, with zero failures:

| Method | Before p50 / p95 | Cached p50 / p95 |
| --- | --- | --- |
| BM25 | 1.368 / 1.665 s | 0.596 / 0.997 s |
| Dense | 1.638 / 1.953 s | 0.132 / 0.223 s |
| Hybrid | 2.212 / 4.306 s | 0.721 / 1.018 s |
| Rerank | 7.019 / 11.791 s | 4.634 / 6.288 s |

These are sequential workstation observations with an intervening native-library
approval. CPU contention and OS state remain uncontrolled. The unchanged ranked
results establish functional equivalence; the timing delta is an observed
before/after comparison. Integrity inspection precedes timing and can prime the
corpus cache, so these distributions describe warm requests.

BM25's observed p95 is just below one second, with little margin. Dense search
is faster here but loses development evidence coverage; the frozen BM25 choice
remains unchanged. Reranking still misses the original three-second budget.

The original release's local gate passed 164 offline tests and five browser fixture tests.
Ruff, full-source mypy and wheel-content checks also pass. The
[Windows CI workflow](https://github.com/ntnguyen-so/paper-lens/actions/workflows/checks.yml)
runs the offline checks on publication. Full-corpus qualification remains
separate from fixture checks.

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

## Live application qualification

The [full-corpus browser observation](results/live-ui/qualification.json) used
the actual 995-paper index and Copilot model. A first AnglE question and a
rewritten follow-up used three model calls, all with confirmed session deletion.
Source inspection resolved AnglE v9, with cited pages 1, 2 and 4-5. The 390-pixel
layout and session reset passed.

That observation also caught a missing favicon. A real SVG asset, explicit HTML
link and legacy redirect corrected it.
[The follow-up verification](results/live-ui/favicon-verification.json)
confirmed real health, search, source counts and asset responses with zero
console, page or resource errors. It made no additional model call. The actual
desktop/mobile screenshots retain their original capture provenance.

[Persistent-deployment verification](results/live-ui/deployment-verification.json)
made one further actual answer request on `http://127.0.0.1:8090`, checked its
source IDs and confirmed generator readiness. The server remains bound to
loopback. This is a workstation demo, with public deployment requiring separate
authentication, usage and dependency-license review.

## Retrieval pipeline review

The [reel review and implementation design](../docs/05_RETRIEVAL_DESIGN.md)
separate production engineering from assuming a particular method must win.
The earlier implementation tied candidate depth to the requested result count:
eight results meant 24 candidates per branch, with at most 30 merged candidates
reaching the cross-encoder.

The revised implementation retrieves up to 50 candidates per branch, independently
of the result count, and reranks up to 50 fused candidates. It pins the
cross-encoder revision and records actual artifact hashes, candidate IDs and
stage timings. The browser's selected method now controls answers as well as
search. Corpus changes during reranking fail explicitly.

[The revised development run](results/retrieval-dev-candidates50) completed
all 240 observations without errors:

| Method | Mean evidence recall@8 | All required source evidence@8 |
| --- | ---: | ---: |
| BM25 | 77.99% | 1/15 |
| Dense | 70.75% | 0/15 |
| Hybrid | 76.73% | 1/15 |
| Hybrid + rerank | 75.79% | 0/15 |

The wider pool preserves the original mean-recall values; it does not produce a
quality improvement on these labels. All 60 BM25 and dense rankings remain
identical. Hybrid changes ten rankings and rerank changes 26; their unchanged
aggregate recall does not mean every ranked result is identical.

[Stage-level diagnosis](results/retrieval-dev-candidates50/stage-diagnostic.json)
locates the evidence loss:

| Stage | Mean annotated-evidence coverage | Complete required source evidence |
| --- | ---: | ---: |
| BM25 candidates, up to 50 | 88.74% | 6/15 |
| Hybrid branch union, up to 100 | 91.26% | 8/15 |
| Hybrid fused candidates, up to 50 | 90.31% | 7/15 |
| Final hybrid top 8 | 76.73% | 1/15 |
| Final reranked top 8 | 75.79% | 0/15 |

Candidate coverage is an upper bound, not an answer-quality score. Hybrid
does recover additional evidence upstream. Fusion loses some of it, and final
ranking fails to preserve evidence from every required paper. The small
general-purpose models and passage selection deserve further development
experiments; adding a reranker alone does not establish a quality gain.

BM25 remains the default. The original test already showed a different ordering:
rerank 78.74%, compared with BM25 75.00%. Neither split establishes a universal
winner. This implementation review uses development observations; the original
test is already exposed and cannot become a fresh holdout for another claim.
Original cases, protocol, selection and observations remain unchanged.

The revised gate passes 169 offline tests and six browser fixture tests,
including candidate-depth independence, late-evidence recovery, reranker artifact
pinning, corpus mutation detection and end-to-end UI method selection.

[The revised warm timing](results/latency-candidates50) uses five warmups and
20 serial timed requests per method, with zero failures:

| Method | Warm p50 / p95 |
| --- | --- |
| BM25 | 0.973 / 1.248 s |
| Dense | 0.159 / 0.210 s |
| Hybrid | 0.772 / 1.119 s |
| Hybrid + rerank | 8.622 / 10.594 s |

This smaller shared-workstation check supplements the original 100-request
runs; it is not a controlled causal comparison or a robust tail-latency SLO.
The broader reranking stage has a substantial CPU cost here.

[Actual browser qualification](results/pipeline-review-live-verified/qualification.json)
selected hybrid plus reranking, sent that selection to the answer endpoint,
scored 50 candidates with the pinned reranker and generated one source-linked
AnglE answer through the observed Copilot model. Citation navigation, the
390-pixel layout, reset and generator readiness passed, with zero browser errors.
The session was deleted and no inference tools were available.

[An earlier startup observation](results/pipeline-review-live/qualification.json)
retains a five-second browser expectation timeout before any answer request.
The subsequent health request responded in 0.264 seconds. The successful run
allowed 30 seconds for live startup; it did not repeat a failed model call.

The [incremental receipt](results/pipeline-review-live-verified/accounting.json)
records exactly one additional inference: 2,806 input tokens, 75 output tokens
and 776,350,000 nano-AIU, with USD unknown. The retrieval experiments use local
models and make no hosted generation calls. The original 315-call inventory
below stays unchanged.

## Observed accounting

[Original release receipt aggregation](accounting-final.json) records 315 observed
evaluation and qualification inferences: 43 final authorship calls, 20 discarded
preparation calls, 20 no-evidence calls, 18 oracle calls, 160 selected-generation
calls, 40 judge calls, ten document-injection probes and four live
browser/deployment calls. It reports 884,467 input tokens, 136,435 output tokens
and 355,669,700,000 nano-AIU. The earlier
[pre-probe](accounting.json) and [component-stage](accounting-with-probes.json)
aggregations remain preserved. Cache and reasoning
counts remain separate fields; adding them to input totals would double-count
some accounting categories.

USD cost is unknown. These observations exclude development-assistant,
subagent and earlier pilot/smoke usage. Interrupted preparation may have
unobserved in-flight usage, so the record is a lower bound rather than a complete
billing statement.

## Scope and next bottleneck

The [status record](status.json) records completed local qualification and its
limits. BM25 misses the original 90% Recall@20 target. The original
85% expert-supported-answer target and human-reviewed benchmark remain
unestablished. The cached BM25 run narrowly meets the original one-second warm
p95 target on this workstation; reranking exceeds its three-second target.

The next retrieval experiment should test evidence diversity and passage
selection on development cases, with complete-source coverage and answer
completeness as outcomes. Expert review and a broader independent benchmark
would strengthen the quality evidence.
