# Independent public annotations

This benchmark uses original human questions, answers and supporting evidence
from QASPER v0.3 and HotpotQA. The frozen selection has 50 development cases and
70 test cases, with disjoint supporting-source families. Selection uses source
metadata and annotation completeness before retrieval or generation is measured.

QASPER contributes scoped scientific-paper questions, including consensus
unanswerable examples. HotpotQA contributes comparison and bridge questions
over pooled selected Wikipedia paragraphs. Its retrieval setting differs from
the official ten-paragraph distractor task.

`manifest.json` records upstream hashes, sampling rules, exclusions and the
evaluation protocol. `cases.jsonl` preserves reference alternatives and complete
evidence groups from individual annotators. A prediction receives the best
complete-annotation match. `corpus.jsonl` rebuilds the PostgreSQL lexical index
for offline regression; section/paragraph locators describe dataset text.

Live comparisons use the same answer and review contract, model configuration
and eight-passage evidence budget. Flat retrieval is the control. Adaptive
retrieval adds bounded, gold-free query planning and per-intent evidence
selection. Failed requests stay in the published observations and primary
all-attempt denominators.

Token F1 measures lexical agreement with human references. Evidence coverage
measures retrieval and citation of annotated passages. Semantic correctness and
expert usefulness require additional judgment. These historical public
examples may occur in model pretraining.

## Attribution and licenses

**QASPER:** Dasigi et al. (2021), *A Dataset of Information-Seeking Questions and
Answers Anchored in Research Papers*, Allen Institute for AI.
[Dataset card](https://huggingface.co/datasets/allenai/qasper) and
[original release](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz).
Questions, annotations and included source text retain
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**HotpotQA:** Yang et al. (2018), *HotpotQA: A Dataset for Diverse, Explainable
Multi-hop Question Answering*. [Dataset and license](https://hotpotqa.github.io/).
The selected questions, annotations and Wikipedia excerpts retain
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Each source document retains its Wikipedia article title and URL, linking to
the article and contributor history.

Changes comprise deterministic subset selection, paragraph chunking, normalized
locators and conversion to this project's JSON schemas. Results containing
copied source excerpts retain the corresponding source licenses. Application
code is licensed separately.
