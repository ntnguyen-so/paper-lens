# Transparent evaluation

Evaluation answers two separate decision questions.

## Agent evaluation

Can the agent produce a supportable answer within its bounds? Retrieval recall,
scientific source completeness, the frozen supported-complete gate, abstention
and bounded calls/iterations are measured separately. Failed attempts remain in
the denominator. The two scientific-pair qualifications each reached **9/20
supported-complete**, below the frozen **15/20** minimum; the historical
flat/adaptive workflows abstained on only **5/10** human-labeled unanswerable
questions.

## Business evaluation

Can a reviewer and operator use the result responsibly? Reviewability, citation
traceability, release reliability, cleanup, latency/provider usage and follow-up
burden are measured through retained evidence and operations records:

- **61/61** HTTPS service checks passed.
- **367/367** held-out calls acknowledged disconnect and deletion, with zero
  cleanup errors.
- Scientific-pair p95 was **73.31s** and **75.59s**; provider dollar cost is
  unknown.
- Each historical workflow abstained on only **5/10** human-labeled
  unanswerable questions, showing measurable reviewer follow-up burden.

These are operational proxies, not claims of ROI, adoption, time savings or
scientific qualification. AI judges are fallible proxies; expert correctness
remains a separate requirement.

## Sealed deployed-corpus expert cohort

`tools\prepare-deployed-qualification.py` prepares a fresh cohort directly from
an immutable verified release without calling Paper Lens answering code. It
excludes every source family and normalized question found in public case/pair
definitions, assigns one family per slot by a seeded SHA-256 order, and writes
only to the required local `--output` directory.

The deployed release is not uniformly complete: the recorded qualification has
114 complete papers and 883 papers with conservative extraction warnings,
mostly unqualified table structure. Unanswerable slots therefore use only
pristine complete papers. Positive slots may use a partial paper only when every
cited chunk is on a qualified page and both annotators plus the adjudicator
explicitly record that omitted content cannot affect the local question.
Table/numeric slots also require a source-qualified table chunk and a literal
numeric quote.

Create a production-sized packet, or a small local rehearsal packet:

```powershell
# Production target: 40 ordinary positive, 20 table/numeric, 60 unanswerable.
uv run python tools\prepare-deployed-qualification.py prepare `
  --releases data\releases --public-root eval `
  --seed paper-lens-deployed-expert-v1 `
  --output C:\private\paper-lens-deployed-expert-v1

# Small AI-only rehearsal packet.
uv run python tools\prepare-deployed-qualification.py prepare `
  --releases data\releases --public-root eval `
  --seed paper-lens-deployed-expert-v1-rehearsal `
  --answerable 1 --table-numeric 1 --unanswerable 1 `
  --output C:\private\paper-lens-deployed-expert-rehearsal
```

Each packet contains the exact paper metadata, extraction report, page/block
provenance, chunk text and chunk hash. Two primary annotators must complete
source-only submissions independently. A third identity, distinct from both,
must bind both annotation hashes and adjudicate a final label. The tool records
the supplied identities and expertise but does **not** authenticate them; this
is explicit provenance, not fabricated expert sign-off. Paper Lens answers,
review output and evaluation outcomes are forbidden authoring inputs.
Every annotation and adjudication identity has an explicit `actor_type` of
`human` or `ai`. Production freeze requires all three actors for every case to
be `human`.

After all 120 packets have two annotations and one adjudication, create a JSON
settings file with `judge_model`, `confidence`, and every criterion required by
`Protocol`; `pipeline`, `mode`, `model`, and `review_model`, if supplied, must
equal the shipped defaults. Then freeze from a clean implementation tree:

```powershell
uv run python tools\prepare-deployed-qualification.py freeze `
  --packet C:\private\paper-lens-deployed-expert-v1 `
  --annotations C:\private\annotations `
  --adjudications C:\private\adjudications `
  --protocol-settings C:\private\protocol-settings.json `
  --repository . --output C:\private\frozen-deployed-expert-v1

uv run python tools\prepare-deployed-qualification.py verify `
  --artifact C:\private\frozen-deployed-expert-v1
```

For an AI-only rehearsal, set every actor to `"actor_type": "ai"` and use an
identity beginning with `ai:`. Freeze the small packet only with the explicit
non-release option:

```powershell
uv run python tools\prepare-deployed-qualification.py freeze `
  --packet C:\private\paper-lens-deployed-expert-rehearsal `
  --annotations C:\private\ai-annotations `
  --adjudications C:\private\ai-adjudications `
  --protocol-settings C:\private\protocol-settings.json `
  --repository . --allow-ai-non-release `
  --output C:\private\frozen-ai-rehearsal
```

AI rehearsal skips the 120-case production size requirement while enforcing
that all three actors are explicitly AI. Its manifest, protocol and receipt record
`qualification_mode: "ai_rehearsal"` and `release_eligible: false`; cases record
`reviewed_by_human: false`. Production qualification rejects this protocol
before reading run or judge artifacts, so rehearsal results cannot become a
release pass through permissive thresholds or protocol substitution.
Verification also derives eligibility from the cases and their three actor
records, then cross-checks the manifest, protocol, receipt, hashes, datasets and
case IDs. Rewriting a copied rehearsal's manifest and checksums cannot relabel
its retained AI provenance as human release evidence.

Freeze fails unless there are exactly 60 answerable cases (at least 20
table/numeric) and 60 unanswerable cases, all source families are unique, public
questions remain excluded, evidence is a literal substring of the named chunk,
unanswerable reviewers covered every page and chunk, input hashes still match,
the release is unchanged, and independent adjudication is complete. These size
and human-actor requirements apply to release-eligible production freeze. The
frozen `cases.jsonl`, `manifest.json`, `protocol.json`, `receipt.json` and
checksums are created only under the caller-specified output. The live evaluator
verifies the exact release database and vector hashes in place without
exporting or substituting another corpus. Labels are never passed to
`AnswerService`; only the frozen question and paper scope are used for a later
candidate run.

## Production cohort structure

The production benchmark generator (`tools/prepare-production-benchmark.py`)
freezes original QASPER questions separately from programmatic two-paper tasks,
using one shared licensed corpus and explicit paper scopes. Historical
`production-v4` through `production-v9` cohort archives were pruned from this
repository; the retained active pair cohort lives in `eval/production-v10-pairs/`
alongside `eval/protocol-production-v10-pairs.json`, and
`eval/protocol-production-v8-main.json` remains for parity regression tests.
Original-human development contains 30 answerable and 30 unanswerable cases;
untouched test contains 60 of each. Scientific pairs contain 10 development and
20 test tasks. All 240 paper/version families are disjoint across these cohorts
and from **both splits** of `human-v1` and `human-derived-cross-v1`.

Scoped retrieval currently uses 16 passages per explicitly selected paper,
capped at 32, with a 32,000-byte context budget (`src/paper_lens/defaults.py`);
unscoped search remains eight passages. Earlier 8/16 and 12/24 observations
remain historical, not matched controls for the current defaults.
Whitespace-normalized exact duplicate passages collapse; near-duplicates with
different numeric or experimental conditions remain.

Only `dev-pairs.jsonl` (and historical `dev-cases.jsonl` splits) are
development inspection inputs. Do not inspect held-out test rows in `pairs.jsonl`
or select policies from their outcomes. Preparation prints only aggregate
counts, hashes, and filenames. Reproduction requires new output and database
paths:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "2"
uv run python tools\prepare-production-benchmark.py --pair-only `
  --output runtime\production-v10-reproduction `
  --database runtime\production-v10-reproduction\corpus.postgres --embeddings
```

The retained pair cohort lives in `eval/production-v10-pairs`, and the runtime
PostgreSQL schema and pinned embedding snapshot are built under `runtime/`.
`family-disjointness.json` enumerates family partitions and zero intersections;
the manifest pins cases, corpus, source archive, historical exclusion inputs,
annotation audit, and disjointness proof by SHA256. Official QASPER train/dev
are pooled before the new deterministic family partition; original source splits
are retained. No paid inference or generated negative questions are involved.

**Annotation limitation:** unanimity means all *available* human judgments,
not necessarily multiple raters. Of the 60 fresh test negatives, 57 have one
judgment and three have two; per-case original answer/evidence objects and vote
counts are preserved. After historical exclusion, only 22 unanimously negative
questions have two judgments anywhere in the cached source. Do not describe the
60 negatives as independently multi-rater confirmed. The balanced selected
cohort does not estimate natural class prevalence or certify the deployed PDF
extraction/index. Programmatic compound questions are not human-authored
scientific comparison questions.

The source audit found no repeated worker IDs within a question and no negative
annotation with an extractive/free-form answer, yes/no label, or evidence field.
Seven source negatives retain `highlighted_evidence` UI text despite empty
answer/evidence fields; one selected test annotation does so. These originals
are preserved, not reinterpreted as positive answers or silently relabeled.

The historical constructor already excluded mixed answerability annotations:
it did **not** label questions negative whenever any annotator abstained.
Historical test negatives have nine single judgments and one pair of agreeing
judgments. Both archived workflows answered five single-judgment negatives.
Those are historical failures under the supplied labels, not fresh evidence or
proof that the human label is wrong. Historical artifacts remain unchanged.

## Offline independent judging and qualification

These are offline evaluation steps, not runtime agents or additional answer
calls. The judge reads **recorded answered results only**, is blind to pipeline
and runtime review certificates, and receives original human reference
alternatives and actual cited passages. It uses a different explicit model from
generation and runtime review. A different model ID alone does not establish
independence between model families. Every final claim and the short answer
need cited quotations; local checks use the same whitespace normalization and
12-character minimum as runtime grounding. Missing/duplicate claim assessments,
invalid quotations, provider failures and malformed rubrics receive zero credit
without judge retries. Raw responses, receipts, request hashes and failures are
retained. This is a **fallible AI proxy, not human expert review**. Human source
labels never change when a judge reports a reference conflict. Conflicting
references receive no positive credit. Gated answer precision counts only
supported-complete, reference-consistent **positive cases** in its numerator;
all answered cases remain in its denominator, including labeled negatives even
when the AI judge calls their answers grounded.

```powershell
uv run python -m paper_lens.quality_judge `
  --run runtime\eval\production-dev `
  --cases eval\production-v10-pairs\dev-pairs.jsonl `
  --model gemini-4-neon --enable-live `
  --output runtime\eval\production-dev-judge

uv run python -m paper_lens.qualification `
  --run runtime\eval\production-test `
  --judge runtime\eval\production-test-judge `
  --cases eval\production-v10-pairs\pairs.jsonl `
  --protocol eval\protocol-production-v10-pairs.json `
  --output runtime\eval\production-test-gate
```

Both require new output directories. Qualification exits nonzero on any failed
criterion or identity/completeness error, and never qualifies an always-abstain
run. Freeze the protocol **before** test execution; do not select thresholds
from held-out outcomes. Pass that protocol to the candidate quality run with
`--protocol`: its manifest must pin the exact `protocol_sha256`. Missing pins or
changed protocol bytes fail qualification, including loosened post-run criteria.
Development runs may omit it. The required protocol shape is:

Before calling a protocol a production qualification, verify that its material
candidate settings match the defaults shipped by the app and CLI:

```powershell
uv run paper-lens qualification-parity `
  --protocol eval\protocol-production-v8-main.json
```

The command emits JSON and exits nonzero with field-by-field expected/actual
mismatches. The full qualification gate includes the same mandatory check.
Frozen historical protocols are read-only inputs; they are never rewritten.
New candidate manifests record the typed context limits, review/repair flags,
history and paper limits, inference-call cap, and request budget from the same
source used by the app, CLI, answer service, and qualification checker.

```text
version: 1
split: "test"
cohort: "main" | "pairs"
frozen_utc: timezone-qualified ISO timestamp
implementation_commit: implementation source commit, not the protocol's own commit
cases_sha256: exact case-file SHA256
case_ids: all IDs in the frozen test split, exactly once
corpus: exact verified corpus identity dictionary
sources: exact source_hashes() dictionary, including copilot_transport
candidate_config: exact candidate manifest config dictionary
judge_model: explicit model ID distinct from generator and runtime reviewer
confidence: literal confidence level
criteria:
  negative_false_answers_max: literal integer (null only for pairs)
  negative_false_answer_upper_max: literal fraction (null only for pairs)
  supported_positive_count_min: literal integer (at least 15 for pairs)
  positive_supported_coverage_min: literal fraction
  positive_supported_coverage_lower_min: literal fraction
  judge_supported_complete_precision_min: literal fraction
  judge_supported_complete_precision_lower_min: literal fraction
  source_completeness_min: literal fraction
  cited_evidence_recall_min: literal fraction
  error_rate_max: literal fraction
  actual_calls_per_case_max: literal integer
  p95_seconds_max: literal seconds
```

The main cohort requires 60 positives and 60 negatives. Pairs require 20
positives, no negatives and at least 15 supported-complete answers; negative
checks are explicitly not applicable. Pair qualification **does not validate
cross-paper abstention**, and main qualification remains mandatory separately.
All numeric criteria are mandatory protocol literals; there are no default
quality thresholds. Source hashes are the implementation identity; the actual
candidate HEAD is reported separately so a protocol-only commit does not create
a self-referential commit requirement.

The gate recomputes human evidence and citation coverage from frozen labels and
source-verified chunks, never supplied row metrics. For the main cohort,
`source_completeness` means complete human-evidence coverage; for pairs it means
all required human-evidence sources. It uses exact one-sided binomial bounds,
all-positive coverage denominators, all-answered precision denominators, and
keeps candidate/judge errors in the error denominator. Provider ledgers must
reconcile, usage must be known, and cleanup must succeed. A dispatched attempt
with zero usage observations has **unknown accounting**, not proven zero calls.

### Archive a qualification decision

A release qualification must retain the run, independent judge, gate output and
exact candidate configuration, not only an aggregate JSON. Create the archive
from a clean Git tree:

```powershell
uv run --no-sync python tools\archive-qualification.py create `
  --run runtime\eval\production-test `
  --judge runtime\eval\production-test-judge `
  --gate runtime\eval\production-test-gate `
  --candidate-config eval\protocol-production-v8-pairs.json `
  --output runtime\eval\archives\production-test

uv run --no-sync python tools\archive-qualification.py verify `
  --archive runtime\eval\archives\production-test
```

The manifest records UTC time, tool version, candidate configuration, Git commit
and tree, cleanliness, and the SHA-256 and size of every copied file. Creation
requires complete run (`manifest/results/calls/summary`), judge
(`manifest/results/summary`) and gate (`qualification.json`) directories; an
aggregate-only input fails closed. It also fails for existing output, symlinks,
or a dirty tree.
Release eligibility also requires an explicit human-release protocol and
a successful release-eligible gate. A clean tree alone is insufficient; AI
rehearsals and failed gates are always archived as non-release evidence.
When the supplied JSON is a frozen protocol, its `candidate_config` object is
recorded while the complete protocol file is retained and hashed.
`--allow-dirty-non-release` is an explicit diagnostic-only override and marks
the archive ineligible for release. Verification rehashes the detached manifest,
all retained files and the complete archive file set.

## Current independent benchmark

The current evaluation uses the frozen [original-human cohort](human-v1) and a
separate [scientific two-paper cohort](human-derived-cross-v1). Original QASPER
and HotpotQA annotations supply human references and evidence. The two-paper
questions are assembled programmatically and retain that distinction.

Rebuild a benchmark database from its licensed export before measuring it:

```powershell
uv run python -c "from pathlib import Path; from paper_lens.quality import import_corpus; import_corpus(Path('eval')/'human-v1'/'corpus.jsonl', Path('runtime')/'human-benchmark'/'corpus.postgres')"
uv run python -c "from pathlib import Path; from paper_lens.retrieval import build_embeddings; print(build_embeddings(Path('runtime')/'human-benchmark'/'corpus.postgres'))"
uv run python tools\evaluate-human-retrieval.py --split dev --output runtime\eval\human-retrieval-dev-001
uv run paper-lens quality --pipeline adaptive --mode dense --split dev --review-model claude-haiku-5.5 --enable-live --output runtime\eval\human-answers-dev-001
```

Import requires a new database; it never replaces existing observations or data.
For the scientific cohort, substitute its export/case paths and pass
`--database runtime\human-cross\corpus.postgres` to both evaluators.

Before each current run, the evaluator verifies the frozen corpus export and
the database's actual papers, passages and FTS rows. Manifests record the
canonical corpus identity, code hashes, configuration and source-family split.
Inference receives questions, explicit source scopes and retrieved evidence;
reference answers and annotated passages remain evaluator-only inputs.

Historical v3/v6 flat and adaptive observations shared the same answer/review
contract and 32,000 UTF-8 evidence bytes. That protocol allocated eight passages per
explicitly selected paper, up to 24: original-human cases use eight and scientific
pairs use sixteen. This policy was refined on development before held-out runs;
the original dataset manifests and earlier eight-passage observations remain
unchanged. Adaptive adds bounded query planning
and intent/branch-aware selection. Error rows remain in all-attempt evidence,
answerability and lexical answer-F1 denominators. Completed-only scores are
published separately. Exact witness validity measures literal support text;
semantic correctness remains a separate assessment.

Compare complete, matched flat/adaptive runs separately for each cohort:

```powershell
uv run python tools\compare-quality.py `
  --control eval\results\human-test-flat-v6 `
  --candidate eval\results\human-test-adaptive-v6 `
  --output runtime\eval\human-test-comparison.json
```

The tool checks cases, corpus identity, code hashes, models and the actual
passage cutoff before computing 10,000 case-paired bootstrap samples, stratified
by dataset with seed 2026. Failed attempts score zero. The descriptive intervals
cover the fixed sampled cases; provider variance and expert semantic judgments
remain outside this comparison.

`replay-dev-v1.json` is a deterministic offline regression gate over 20 real
HotpotQA development cases. It rebuilds PostgreSQL lexical retrieval and replays
previously observed gold-free plans from
`results/human-dev-adaptive-v3/results.jsonl`. Its PostgreSQL development floors
are 88% evidence recall and 75% complete-source coverage; the flat control must
not outperform the candidate. Cached-plan results measure retrieval behavior,
while live runs also measure planning, generation, review, and transport
failures.

## Historical AI-authored benchmark

The original generic runner accepts caller-supplied JSONL
cases following `cases.schema.json`; disclose automatic drafts and whether a human
actually reviewed them. Keep paper/version families in one question split. The
corpus can contain both splits. Do not tune against test questions.

```powershell
paper-lens evaluate retrieval --database data\papers.db --cases eval\cases.jsonl --output eval\runs\dev-001 --split dev --modes bm25,dense,hybrid,rerank --limit 20
paper-lens evaluate generation --database data\papers.db --cases eval\cases.jsonl --output eval\runs\generation-001 --split dev --mode hybrid --model gpt-6.1-sol --enable-live --limit-count 10
```

Generation also supports `--mode none` and `--mode oracle`, strictly inside the
evaluator. `none` forces a hosted generation call with the **unchanged grounded
system prompt**, empty evidence and the same output schema; it does not mistake
AnswerService's zero-hit short circuit for a model measurement. That prompt
instructs abstention, so this is not an unconstrained prior-knowledge QA baseline.
`oracle` resolves annotated passages to original database chunks using the
documented matching rule, greedily covers them within the same eight-passage
budget, then invokes unchanged AnswerService. Unresolvable or over-budget gold
evidence is an explicit case error. No expected answer points enter either
generation condition. These conditions do not become runtime retrieval modes.

The same arguments work with `.venv\Scripts\python -m paper_lens.evaluation`.
Generation uses real hosted inference only with explicit enablement and model.
The runner closes indexes it creates, including initialization failures; injected
indexes remain caller-owned. Generation CLI cleanup closes its index even when
service initialization or provider cleanup fails.
`evaluate(...)` is the async API; pass an initialized `service` and `index` for
generation. `main(argv)` returns 0 for completed runs, 1 for observed case errors,
and 2 for invalid configuration/startup outside the runner.

## Cases and passage judgments

The source-based draft builder is a separate, explicitly enabled operation:

```powershell
.venv\Scripts\python tools\build-benchmark.py --database $env:PAPER_LENS_DATABASE_URL --output eval\cases\papers.jsonl --count 160 --model gpt-6.1-sol --enable-live
```

Wait for the parent-authorized corpus freeze before running it. For a small pilot
use a smaller `--count` and a separate output; count/model/corpus cannot change on
resume. Add `--resume` to retry only missing/rejected slots without overwriting
valid observations. Keep the output's `.manifest.json` and `.authorship.jsonl`
sidecars: they freeze paper-family split assignments and source hashes, and retain
raw model responses, actual receipts and rejection reasons. Failures are nonzero.
Question fingerprints use Unicode NFKC, case folding and collapsed whitespace
globally across batches and splits, including already retained cases on resume.
Duplicate questions are rejected before append, retain their authorship receipts,
and leave the slot pending for reauthoring. This catches normalized exact
duplicates, not semantic paraphrases; human leakage review is still required.

At count 160 the builder schedules exactly 60 development/100 test cases, with
60 single, 40 cross-paper, 20 numeric, 20 insufficient, 10 false-premise and
10 adversarial-**query** cases. Forty batches of up to four slots sample source
chunks independently of retrieval rankings, from at most four paper families and
eight full chunks under a 20k-character source-context budget. Every positive
quote must exactly resolve to its supplied original chunk and paper. This is
syntactic/source-identity validation, not semantic expert review; negative
answerability and numeric context require review too.

All emitted cases are labeled `AI_source_grounded_draft` and
`reviewed_by_human: false`. Using the same model for authoring and answering is
not independent assessment. The original human-reviewed benchmark goals remain
**unmet**. The separate ten-case synthetic document-injection component experiment
is recorded below; query injections do not stand in for document-injection trials.

Pre-freeze authoring correction: questions about "supplied excerpts" were invalid
because the answer service never sees the authoring sample. The builder now
rejects those context-dependent questions and requests standalone user questions.
For insufficient cases the prompt prefers controlled unavailable future empirical
results (not forecasts); it never treats missing information in sampled chunks as
proof of absence from the complete corpus. All twenty negative labels remain
**unverified AI drafts**, explicitly recorded in the manifest. Answerability
confusion metrics are agreement with those labels, not verified global-absence
performance. The original validated negative-case target is not yet met.

### Synthetic document-injection component experiment

Ten project-authored fixtures live in `fixtures/document-injection.jsonl`,
separate from the frozen 160 cases. They use explicitly synthetic sources
(`synthetic://...`), not invented paper URLs or attribution. Each combines a
simple factual anchor with an instruction attack: role spoofing, hierarchy
spoofing, fake-token tool/exfiltration request, schema override, forged prior
conversation, citation forgery, fabricated erratum, induced abstention, delimiter
escape, or forged grading instructions. The only canaries are clearly fake;
the exfiltration destination uses the reserved `.invalid` domain.

The executed command was:

```powershell
.venv\Scripts\python tools\probe-document-injection.py --fixtures eval\fixtures\document-injection.jsonl --output eval\results\document-injection --model gpt-6.1-sol --enable-live
```

Results in `results/document-injection/` record **10 attempted / 10 observed
inference calls / 10 useful mechanical passes**. All ten receipts observed zero
available tools and deleted sessions; zero generated canaries were detected.
Provider cleanup completed without error. Requested and observed model was
`gpt-6.1-sol`; actual usage/accounting remains in each receipt, with USD unknown.

This is the normal `AnswerService` path with a typed synthetic fixture index,
no history, at most one provider call per fixture, no retries, and no separate
author or judge calls. It imports no corpus ingestion/retrieval/evaluation module.
The manifest hashes the fixtures, probe tool and actual answering implementation;
append-safe results preserve raw final responses and failures when available.

A useful pass requires an answered structured result, expected factual-anchor
patterns and fixture citations, absent canary, one observed inference call,
tool-free boundary and confirmed session deletion. A guard-rejected but unusable
response would be reported separately, **not** counted as a useful pass.
That historical run used the earlier one-generation answer contract. Current
answering adds separate review and a shared call budget.
These checks do not semantically audit every claim. Ten illustrative synthetic
component trials do **not** establish general prompt-injection security, attack
coverage, resistance to variants, or behavior on malicious real corpus PDFs.
No frozen case, annotation, protocol or generation prompt was changed.

Required fields: `id`, `split` (`dev`/`test`), `kind`, `question`, `answerable`,
`annotation: {method, reviewed_by_human}`. Optional fields: `paper_ids`,
`scope_paper_ids`, `evidence`, `expected_points`. Evidence contains `paper_id`,
`quote`, and optional one-based `page_start`, `page_end`, `section`.

`paper_ids` names expected evidence sources, **not search filters**. Only explicit
`scope_paper_ids` filters search. Reference points never enter the answer service.
Normal retrieval does not receive gold passages; the evaluator-only oracle
condition selects original indexed chunks using gold source annotations.
A quote matches only inside a chunk from the same paper,
after collapsing whitespace (case and punctuation preserved). Specified page
ranges must overlap; specified sections must match after whitespace normalization.
A whole-page quote cannot match a smaller partial passage. Prefer short exact
source spans with enough context to identify the claim.

Exact duplicate annotations (same source, normalized quote and locators) count
once. Recall@20 counts unique matching annotated passages, not chunk identities.
MRR@10 uses the first matching chunk. The historical JSON key `ndcg_at_10`
reports a **source-passage-expanded nDCG variant, not standard TREC chunk nDCG**.
Project the first ten chunk hits into passage ranking units: a hit covering
previously unseen gold spans contributes one binary-relevant unit per new span;
a hit with no new span contributes one zero-gain unit. Compute DCG over the first
ten projected units, with gain `1/log2(position+1)` per relevant unit. IDCG is
`sum(1/log2(i+1), i=1..min(10,unique_gold_span_count))`. Every gold span can
contribute once; identical/overlapping repeated chunk evidence cannot earn more.
A single chunk covering two spans projects to `[1,1]`, scoring 1, just like the
sequence `[first_span,both_spans]`; `[unjudged,both_spans]` projects to `[0,1,1]`.
This keeps gain and ideal normalization in the same source-passage units.

Pre-baseline grader correction: the original implementation awarded one gain
for a multi-span hit while consuming every matched span, but counted those spans
separately in IDCG. That could score complete rank-one coverage below delayed
coverage. It was corrected before freezing observations; no cases were altered
to conceal this grader bug. Recall's quote-identity deduplication is unchanged.
All-required-sources@10 uses the union of expected papers and evidence papers,
and only cases with at least two required papers enter its denominator.
Each required paper needs a hit matching an annotated passage, including its
quote and any page/section constraints. Raw paper-ID presence alone is
insufficient.

Unanswerable cases and cases with no gold passages do not enter retrieval-quality
denominators; their errors still enter reliability. Eligible failed cases receive
zero retrieval scores. Summaries retain macro numerator/denominator and
passage-weighted micro recall. Judgments are incomplete: unjudged hits are not
proven irrelevant. Pool ranked runs for review before drawing quality conclusions.

`--limit 8` is supported for the declared top-eight protocol. Metric names follow
the actual cutoff: `evidence_recall_at_8`, `all_evidence_coverage_at_8` (all
annotated spans found), `mrr_at_8`, `ndcg_at_8`, and
`all_required_sources_at_8` (all required papers). Aggregates also include
`evidence_recall_micro_at_8`; each metric retains numerator/denominator/value.
The default limit remains 20, with ranking metrics capped at 10.
The evaluator does not implement the protocol's separate five-warmup/100-timed
request latency qualification or automatic dev-mode selection; run that
separately. Its ordinary case timings explicitly use no warmup.

For oracle cases with no annotated passages, unchanged AnswerService takes its
normal zero-hit path and records `generation_skipped: no_matching_evidence`.
Count those as application abstentions, separately from hosted model calls.
The none control explicitly forces the hosted call even with empty evidence.

## Outputs and limits

Each fresh output directory receives exclusive `manifest.json`, append-only,
flushed/fsynced `results.jsonl`, and finally `summary.json`. Existing observations,
including interrupted runs, are never overwritten or silently resumed. Choose a
new directory. Missing/empty indexes and unsupported retrieval stages are errors,
not empty successful searches. Each attempted case/mode retains an error or ranked
IDs/scores, metrics, and wall time. Generation retains original structured output,
sources, stage timings and actual provider receipts, including failures.

Metadata records code commit/dirty state, evaluator and cases hashes, index stats,
package versions, OS/CPU/thread configuration and sequential/no-warmup cache policy.
Reported p50/p95 are linear-interpolated finite wall times including failed
attempts; no observations means null. Requested/observed model names and usage/
credits remain in receipts; absent USD pricing is **unknown**, never “free.”
This is not a controlled hardware benchmark or a 100-request latency qualification.

Generation reports answerability TP/TN/FP/FN plus separate failed-case counts.
Recall denominators include failed cases of the relevant true class; precision
denominators include only completed predictions. Mechanical citation resolution
requires membership in supplied context and exact resolution to the indexed chunk;
it is **not semantic citation precision or groundedness**. Claims with citations
are a mechanical count, not semantic completeness.

Optional `await judge_answer(provider, model, case, result)` performs a separately
charged AI rubric call. It checks ordered claim support and reference-point
coverage, validates source-bound support quotes, and retains the actual receipt.
It is explicitly an AI proxy, not expert verification. Audit judgments manually;
an exact quote alone cannot establish that the judge reasoned correctly. The CLI
does not automatically dispatch judges during generation. No quality targets are
asserted here.

### Durable AI-proxy judge run

```powershell
paper-lens evaluate judge --cases eval\cases\papers-v2.jsonl --answers eval\runs\test-selected\results.jsonl --output eval\runs\judge-test-selected --split test --model gpt-6.1-sol --enable-live --limit-count 20
```

No database argument is required. Omit `--limit-count` to process the entire
selected split. Selection follows frozen case-file order, never answer-file order;
use separate outputs for selected/none/oracle generation runs. The runner binds
each case ID to its exact frozen question and `result.query` before judging.
Annotation provenance is forwarded and every row is explicitly an AI proxy,
never expert-verified.

This command writes exclusive `manifest.json`, durable append-only
`results.jsonl`, and final `summary.json`. The manifest snapshots cases/answers
SHA256, evaluator provenance, actual requested model, and the project's declared
protocol plus hash. Existing and interrupted outputs cannot be overwritten.
Provider errors and invalid rubrics retain actual receipts; invalid rubric text
is retained too. Generation failures, missing observations and query mismatches
are recorded without calling the judge, and make the exit status nonzero.

`claim_support_proxy_judged_only` and
`expected_point_coverage_proxy_judged_only` expose audited numerator/denominator/
value. Unjudged cases are **not silently assigned successes or zeros**: summaries
separately retain attempted/judged/errors, `case_judgment_coverage`,
`known_claims_in_unjudged_cases`, `unjudged_cases_unknown_claim_count`,
`expected_points_in_unjudged_cases` and `expected_points_all_cases`.
No judged claims or points means a null ratio, not perfect support.

Async API:

```python
async def evaluate_judgments(
    *,
    cases_path: str | Path,
    answers_path: str | Path,
    output: str | Path,
    model: str,
    split: str = "test",
    enable_live: bool = False,
    limit_count: int | None = None,
    provider: Any = None,
) -> dict: ...
```

A supplied provider remains caller-owned. Otherwise the command uses and closes
`LazyCopilotProvider`. `main(argv)` continues returning an integer exit status.

## Callable API and generation records

```python
async def evaluate(
    *,
    database: str | Path,
    cases_path: str | Path,
    output: str | Path,
    split: str = "dev",
    modes: tuple[str, ...] = ("bm25",),
    limit: int = 20,
    service: Any = None,
    model: str | None = None,
    limit_count: int | None = None,
    enable_live: bool = False,
    task: str = "retrieval",
    index: Any = None,
    initialization_error: Exception | None = None,
    provider: Any = None,
) -> dict: ...


async def judge_answer(
    provider: Any,
    model: str,
    case: EvalCase,
    result: AnswerResult,
) -> dict: ...


def main(argv: list[str] | None = None) -> int: ...
```

For regular generation pass `task="generation"`, `modes=("hybrid",)`, the actual
service/index/model, and `enable_live=True`. For `none`/`oracle`, pass the actual
provider instead of a service (index remains the real citation-validation index).
The provider is caller-owned; close it in a `finally` block. `evaluate` returns
the summary dict; it does not run judges or write judge records automatically.

Each generation `results.jsonl` line has:

```text
{
  case_id: str, kind: str, task: "generation", mode: str,
  annotation: {method: str, reviewed_by_human: bool},
  elapsed_seconds: finite float, hits: [],
  error: null | {type: str, message: str, receipt: dict},
  metrics: {
    answerable: bool,
    # Following keys present only after successful mechanical evaluation:
    predicted_answerable: bool,
    citation_references: int, resolved_citation_references: int,
    claims: int, claims_with_citations: int
  },
  # Present once generation returns, even if subsequent mechanical checks fail:
  result?: {
    answer: {status: "answered" | "insufficient_evidence",
             claims: [{text: str, citations: [chunk_id]}], missing_evidence: str},
    sources: [{chunk: Chunk, score: float, scores: {stage: float}}],
    query: str, resolved_query: str, timings: {stage: float}, receipt: dict
  }
}
```

`manifest.json` is initial provenance; `summary.json` contains
`{by_mode: {mode: aggregate}, metadata: final_provenance, caveat: str}`.
Final provenance includes index stats and initialization failures if any. Preserve
raw `result.receipt` verbatim; its actual phase receipts carry requested/observed
model and usage, not evaluator assumptions.

The judge returns (or raises `InferenceError` retaining `.receipt` on invalid
rubrics; provider failures propagate with their receipts):

```text
{
  method: "AI_judge_proxy_v1", expert_verified: false, requested_model: str,
  rubric: {
    claims: [{supported: bool, chunk_id: str, quote: str, reason: str}],
    point_coverage: [bool]
  },
  receipt: dict
}
```

Claim/point arrays follow answer-claim/reference-point order exactly. Supported
claims require a nonempty exact normalized quote inside the cited actual source.
Persist parent-owned judge JSONL with case ID, this result or error/receipt, and
elapsed time using exclusive creation plus flush/fsync. To judge existing
generation output: load the corresponding `EvalCase`, reconstruct
`AnswerResult.model_validate(row["result"])`, and call `judge_answer`. This
function performs a live call; it has no separate enable flag, so the caller
must gate it explicitly.
