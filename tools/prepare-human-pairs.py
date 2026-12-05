"""Freeze two-paper tasks from original human answers; the pairing is programmatic."""

import argparse
import itertools
import json
import os
import re
from pathlib import Path

from paper_lens.benchmarks import LICENSES, HumanCase, _qasper, sha256
from paper_lens.evaluation import Annotation
from paper_lens.quality import import_corpus
from paper_lens.retrieval import load_encoder


def topic(question):
    for name, pattern in (
        ("data", r"\b(dataset|corpus|corpora|data set|benchmark)"),
        ("language", r"\b(language|lingual)"),
        ("comparison", r"\b(baseline|compar|outperform)"),
        ("training", r"\b(train|learn|fine.tun)"),
    ):
        if re.search(pattern, question, re.I):
            return name
    return "method"


def prepare(source, exclude, output, database):
    if output.exists():
        raise FileExistsError("Use a fresh scientific-pair output path")
    excluded = {
        re.sub(r"v\d+$", "", paper_id.removeprefix("qasper:"))
        for line in exclude.read_text("utf-8").splitlines()
        for paper_id in HumanCase.model_validate_json(line).scope_paper_ids or []
        if paper_id.startswith("qasper:")
    }
    candidates, corpus, exclusions = _qasper(source, load_encoder(), exclude_families=excluded)
    cases = []
    for split in ("dev", "test"):
        remaining = [case for case in candidates if case.split == split and case.answerable]
        for number in range(10):
            first = remaining.pop(0)
            partner = next(
                (
                    index
                    for index, case in enumerate(remaining)
                    if topic(case.question) == topic(first.question)
                ),
                0,
            )
            second = remaining.pop(partner)
            a, b = corpus[first.paper_ids[0]][0], corpus[second.paper_ids[0]][0]
            question = (
                f'Compare "{a.title}" and "{b.title}" on these specific questions. '
                f'For "{a.title}": {first.question} '
                f'For "{b.title}": {second.question} '
                "Answer both parts and keep the papers' experimental settings separate."
            )
            groups = [
                left + right
                for left, right in itertools.product(first.evidence_groups, second.evidence_groups)
            ]
            references = [
                f"{left}; {right}"
                for left, right in itertools.product(first.answers, second.answers)
            ]
            cases.append(
                HumanCase(
                    id=f"{split}-qasper-pair-{number + 1:02d}",
                    split=split,
                    dataset="qasper_pairs",
                    kind="scientific_cross",
                    original_id=first.original_id + ":" + second.original_id,
                    original_split=first.original_split,
                    question=question,
                    paper_ids=[a.id, b.id],
                    scope_paper_ids=[a.id, b.id],
                    evidence=groups[0],
                    evidence_groups=groups,
                    answerable=True,
                    answers=references,
                    expected_points=references,
                    annotation=Annotation(
                        method="programmatic_pairing_of_QASPER_human_answers",
                        reviewed_by_human=False,
                    ),
                )
            )
    output.mkdir(parents=True)
    needed = {paper_id for case in cases for paper_id in case.paper_ids}
    with (output / "corpus.jsonl").open("x", encoding="utf-8") as stream:
        for paper_id in sorted(needed):
            paper, chunks = corpus[paper_id]
            stream.write(
                json.dumps(
                    {
                        "paper": paper.model_dump(),
                        "chunks": [chunk.model_dump() for chunk in chunks],
                    }
                )
                + "\n"
            )
    with (output / "cases.jsonl").open("x", encoding="utf-8") as stream:
        for case in cases:
            stream.write(case.model_dump_json() + "\n")
    import_corpus(output / "corpus.jsonl", database)
    manifest = {
        "version": 1,
        "derived": True,
        "counts": {"dev": 10, "test": 10, "papers": len(needed)},
        "files": {name: sha256(output / name) for name in ("cases.jsonl", "corpus.jsonl")},
        "source_sha256": sha256(source),
        "excluded_cases_sha256": sha256(exclude),
        "source_url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "license": LICENSES["qasper"],
        "attribution": "Dasigi et al. (2021), QASPER v0.3, Allen Institute for AI.",
        "annotation_policy": "Original questions, answers and evidence are from human NLP "
        "practitioners. Questions are paired programmatically, preferring shared topics. "
        "The compound question/pairing has NOT been human reviewed.",
        "selection": "Original seeded QASPER sampler, excluding every family in human-v1; "
        "one pair per paper, official train->dev and dev->test. First10 pairs per split; "
        "no retrieval/generation outcomes used.",
        "exclusions": exclusions,
        "protocol": {
            "control": "flat",
            "candidate": "adaptive",
            "mode": "bm25",
            "context_limit": 8,
            "primary": "complete required scientific sources@8 and cited human evidence",
            "secondary": "human-reference lexical F1, errors, abstentions, latency and usage",
            "selection": "Development only; freeze candidate before one test observation "
            "per condition. Keep all earlier failed experiments.",
        },
        "limitations": [
            "This is a human-label-derived two-paper task, not human-authored comparison QA.",
            "Scores are separate from the original-human QASPER/HotpotQA cohort.",
            "Pairs ask two source-grounded questions, not open-ended method recommendations.",
            "Historical public papers/answers may occur in model pretraining.",
        ],
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("runtime/human-benchmark/qasper-train-dev-v0.3.tgz")
    )
    parser.add_argument("--exclude", type=Path, default=Path("eval/human-v1/cases.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("eval/human-derived-cross-v1"))
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    options = parser.parse_args()
    if not options.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    print(json.dumps(prepare(**vars(options)), indent=2))
