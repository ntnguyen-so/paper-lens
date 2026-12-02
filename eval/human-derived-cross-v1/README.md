# Scientific two-paper evidence tasks

Twenty tasks pair original QASPER human questions, answers and evidence:
10 development pairs and 10 test pairs, covering 40 distinct papers. Every paper
family is separate from `human-v1`. Pairing prefers shared topics and asks both
original questions while keeping experimental settings separate.

The compound question and pairing are programmatic. Original human annotations
supply the reference facts and evidence; the assembled comparison has no new
human review. Results remain separate from the original-human cohort.

`tools/prepare-human-pairs.py` reproduces selection. `manifest.json` freezes the
inputs, case/corpus hashes and protocol before outcomes are observed. This
cohort measures two-paper evidence coverage and factual answering; open-ended
method recommendations require broader assessment.

QASPER v0.3 is by Dasigi et al. (2021), Allen Institute for AI:
[original dataset](https://huggingface.co/datasets/allenai/qasper),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes comprise subset selection, programmatic question pairing, concatenated
reference alternatives, paragraph chunking and schema conversion. Source text
and annotations retain that license.
