"""Reproducible, human-annotated external evaluation, separate from the demo corpus."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from pydantic import Field

from .evaluation import Annotation, EvalCase, Evidence, normalize, retrieval_metrics
from .models import Chunk, Paper, SearchHit
from .retrieval import (
    connect,
    embedding_text,
    initialize,
    lexical_text,
    load_encoder,
    token_count,
)

SEED = "paper-lens-human-v1"
LICENSES = {
    "qasper": "https://creativecommons.org/licenses/by/4.0/",
    "hotpotqa": "https://creativecommons.org/licenses/by-sa/4.0/",
}


class HumanCase(EvalCase):
    dataset: str
    original_id: str
    original_split: str
    answers: list[str] = Field(min_length=1)
    evidence_groups: list[list[Evidence]] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _order(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)


def _paragraph_chunks(paper: Paper, paragraphs: list[tuple[str, str]], encoder: Any) -> list[Chunk]:
    chunks = []
    for position, (section, text) in enumerate(paragraphs):
        words = text.split()
        start, part = 0, 0
        while start < len(words):
            stop = min(start + 300, len(words))
            chunk = Chunk(
                id=f"{paper.id}:p{position:04d}:{part}",
                paper_id=paper.id,
                title=paper.title,
                text=" ".join(words[start:stop]),
                section=f"{section or 'Full text'} / paragraph {position + 1}",
                source_url=paper.source_url,
                license=paper.license,
            )
            while token_count(encoder, embedding_text(chunk)) > 480 and stop > start + 1:
                stop -= max(1, (stop - start) // 10)
                chunk.text = " ".join(words[start:stop])
            if token_count(encoder, embedding_text(chunk)) > 480:
                raise ValueError("A benchmark token cannot fit the pinned encoder")
            chunks.append(chunk)
            if stop == len(words):
                break
            start = max(start + 1, stop - 30)
            part += 1
    return chunks


def _reference(answer: dict) -> str:
    if answer["unanswerable"]:
        return "unanswerable"
    if answer.get("extractive_spans"):
        return ", ".join(answer["extractive_spans"])
    if answer.get("yes_no") is not None:
        return "yes" if answer["yes_no"] else "no"
    return answer.get("free_form_answer", "").strip()


def _qasper(
    source: Path, encoder: Any, *, exclude_families: set[str] | None = None
) -> tuple[list[HumanCase], dict[str, tuple[Paper, list[Chunk]]], dict]:
    cases: list[HumanCase] = []
    corpus: dict[str, tuple[Paper, list[Chunk]]] = {}
    exclusions: dict[str, int] = {}
    seen_families = set(exclude_families or ())
    with tarfile.open(source) as archive:
        for split, filename, quotas in (
            ("dev", "qasper-train-v0.3.json", {True: 25, False: 5}),
            ("test", "qasper-dev-v0.3.json", {True: 30, False: 10}),
        ):
            member = archive.extractfile(filename)
            if member is None:
                raise ValueError(f"Missing official QASPER member {filename}")
            documents = json.load(member)
            selected = {True: 0, False: 0}
            candidates = sorted(
                (
                    (paper_id, document, qa)
                    for paper_id, document in documents.items()
                    for qa in document["qas"]
                ),
                key=lambda item: _order(item[2]["question_id"]),
            )
            for paper_id, document, qa in candidates:
                family = re.sub(r"v\d+$", "", paper_id)
                if family in seen_families:
                    continue
                answers = [item["answer"] for item in qa["answers"]]
                labels = {not answer["unanswerable"] for answer in answers}
                if len(labels) != 1:
                    exclusions["annotator_answerability_disagreement"] = (
                        exclusions.get("annotator_answerability_disagreement", 0) + 1
                    )
                    continue
                answerable = labels.pop()
                if selected[answerable] >= quotas[answerable]:
                    continue
                paper = Paper(
                    id=f"qasper:{paper_id}",
                    title=document["title"],
                    abstract=document["abstract"],
                    license=LICENSES["qasper"],
                    source_url=f"https://arxiv.org/abs/{paper_id}",
                    topic="qasper_benchmark",
                    status="parsed",
                )
                paragraphs = [("Abstract", document["abstract"])] + [
                    (section["section_name"], paragraph)
                    for section in document["full_text"]
                    for paragraph in section["paragraphs"]
                    if paragraph.strip()
                ]
                chunks = _paragraph_chunks(paper, paragraphs, encoder)
                groups, references = [], []
                for answer in answers:
                    reference = _reference(answer)
                    if not reference:
                        continue
                    if not answerable:
                        references.append(reference)
                        continue
                    group: list[Evidence] = []
                    for evidence in answer["evidence"]:
                        if evidence.startswith("FLOAT SELECTED"):
                            group = []
                            break
                        source_chunk = next(
                            (
                                chunk
                                for chunk in chunks
                                if normalize(evidence) in normalize(chunk.text)
                            ),
                            None,
                        )
                        if source_chunk is None:
                            group = []
                            break
                        group.append(Evidence(paper_id=paper.id, quote=evidence))
                    if group:
                        groups.append(group)
                        references.append(reference)
                if not references or (answerable and not groups):
                    exclusions["no_complete_text_evidence_annotation"] = (
                        exclusions.get("no_complete_text_evidence_annotation", 0) + 1
                    )
                    continue
                seen_families.add(family)
                selected[answerable] += 1
                corpus[paper.id] = paper, chunks
                cases.append(
                    HumanCase.model_validate(
                        dict(
                            id=f"{split}-qasper-{qa['question_id']}",
                            original_id=qa["question_id"],
                            original_split=filename,
                            dataset="qasper",
                            split=split,
                            kind="scientific_qa" if answerable else "insufficient",
                            question=qa["question"],
                            paper_ids=[paper.id] if answerable else [],
                            scope_paper_ids=[paper.id],
                            evidence=groups[0] if groups else [],
                            evidence_groups=groups,
                            expected_points=list(dict.fromkeys(references)),
                            answers=list(dict.fromkeys(references)),
                            answerable=answerable,
                            annotation=Annotation(
                                method="QASPER_v0.3_original_NLP_practitioner_annotations",
                                reviewed_by_human=True,
                            ),
                        )
                    )
                )
                if selected == quotas:
                    break
            if selected != quotas:
                raise ValueError(f"Insufficient eligible QASPER {split} cases: {selected}")
    return cases, corpus, exclusions


def _hotpot(
    sources: list[Path], encoder: Any
) -> tuple[list[HumanCase], dict[str, tuple[Paper, list[Chunk]]]]:
    rows = [item["row"] for path in sources for item in json.loads(path.read_text("utf-8"))["rows"]]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate upstream HotpotQA row")
    rows.sort(key=lambda row: _order(row["id"]))
    cases: list[HumanCase] = []
    corpus: dict[str, tuple[Paper, list[Chunk]]] = {}
    used_titles: set[str] = set()
    for split, quotas in (
        ("dev", {"comparison": 10, "bridge": 10}),
        ("test", {"comparison": 15, "bridge": 15}),
    ):
        selected = dict.fromkeys(quotas, 0)
        for row in rows:
            if selected[row["type"]] >= quotas[row["type"]]:
                continue
            titles = set(row["context"]["title"])
            if used_titles & titles:
                continue
            documents: dict[str, tuple[Paper, list[Chunk]]] = {}
            for title, sentences in zip(
                row["context"]["title"], row["context"]["sentences"], strict=True
            ):
                paper_id = f"hotpot:{hashlib.sha256(title.encode()).hexdigest()[:20]}"
                paper = Paper(
                    id=paper_id,
                    title=title,
                    license=LICENSES["hotpotqa"],
                    source_url=f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                    topic="hotpot_benchmark",
                    status="parsed",
                )
                documents[title] = (
                    paper,
                    _paragraph_chunks(paper, [("Wikipedia lead", "".join(sentences))], encoder),
                )
            evidence = []
            for title, sentence_id in zip(
                row["supporting_facts"]["title"],
                row["supporting_facts"]["sent_id"],
                strict=True,
            ):
                sentence = row["context"]["sentences"][row["context"]["title"].index(title)][
                    sentence_id
                ]
                paper, chunks = documents[title]
                if not any(normalize(sentence) in normalize(chunk.text) for chunk in chunks):
                    break
                evidence.append(Evidence(paper_id=paper.id, quote=sentence))
            else:
                if len({item.paper_id for item in evidence}) < 2:
                    continue
                used_titles.update(titles)
                selected[row["type"]] += 1
                corpus.update({paper.id: (paper, chunks) for paper, chunks in documents.values()})
                cases.append(
                    HumanCase.model_validate(
                        dict(
                            id=f"{split}-hotpot-{row['id']}",
                            original_id=row["id"],
                            original_split="official_validation_first_300",
                            dataset="hotpotqa",
                            split=split,
                            kind=row["type"],
                            question=row["question"],
                            paper_ids=sorted({item.paper_id for item in evidence}),
                            scope_paper_ids=None,
                            evidence=evidence,
                            evidence_groups=[evidence],
                            answers=[row["answer"]],
                            expected_points=[row["answer"]],
                            answerable=True,
                            annotation=Annotation(
                                method="HotpotQA_original_human_question_and_supporting_facts",
                                reviewed_by_human=True,
                            ),
                        )
                    )
                )
                if selected == quotas:
                    break
        if selected != quotas:
            raise ValueError(f"Insufficient disjoint HotpotQA {split} cases: {selected}")
    return cases, corpus


def prepare(source: Path, output: Path, database: Path) -> dict:
    if output.exists() or database.exists():
        raise FileExistsError("Benchmark preparation requires new output and database paths")
    encoder = load_encoder()
    qasper_source = source / "qasper-train-dev-v0.3.tgz"
    hotpot_sources = [source / f"hotpot-{offset:03d}.json" for offset in (0, 100, 200)]
    qasper, scientific, exclusions = _qasper(qasper_source, encoder)
    hotpot, wikipedia = _hotpot(hotpot_sources, encoder)
    cases = sorted(qasper + hotpot, key=lambda case: (case.split, _order(case.id)))
    output.mkdir(parents=True)
    initialize(database)
    with connect(database) as db:
        for paper, chunks in (scientific | wikipedia).values():
            db.execute(
                "INSERT INTO papers(id,payload) VALUES (?,?)", (paper.id, paper.model_dump_json())
            )
            for chunk in chunks:
                db.execute(
                    "INSERT INTO chunks(id,paper_id,payload) VALUES (?,?,?)",
                    (chunk.id, chunk.paper_id, chunk.model_dump_json()),
                )
                db.execute(
                    "INSERT INTO chunks_fts(id,title,section,text) VALUES (?,?,?,?)",
                    (
                        chunk.id,
                        lexical_text(chunk.title),
                        lexical_text(chunk.section),
                        lexical_text(chunk.text),
                    ),
                )
    with (output / "cases.jsonl").open("x", encoding="utf-8") as stream:
        for case in cases:
            stream.write(case.model_dump_json() + "\n")
    manifest = {
        "version": 1,
        "selection_seed": SEED,
        "selection": "SHA256(seed:original_question_id), predeclared type quotas; one QASPER "
        "question per paper; no HotpotQA context title reused anywhere; no model outcome used.",
        "counts": {
            f"{dataset}_{split}": sum(c.dataset == dataset and c.split == split for c in cases)
            for dataset in ("qasper", "hotpotqa")
            for split in ("dev", "test")
        },
        "files": {
            path.name: sha256(path)
            for path in (qasper_source, *hotpot_sources, output / "cases.jsonl")
        },
        "source_urls": [
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            *[
                "https://datasets-server.huggingface.co/rows?dataset=hotpotqa%2Fhotpot_qa"
                f"&config=distractor&split=validation&offset={offset}&length=100"
                for offset in (0, 100, 200)
            ],
        ],
        "licenses": LICENSES,
        "attribution": [
            "Dasigi et al. (2021), A Dataset of Information-Seeking Questions and Answers "
            "Anchored in Research Papers, QASPER v0.3, Allen Institute for AI.",
            "Yang et al. (2018), HotpotQA: A Dataset for Diverse, Explainable Multi-hop "
            "Question Answering, https://hotpotqa.github.io/.",
        ],
        "qasper_exclusions_before_sampling_completed": exclusions,
        "protocol": {
            "baseline": "flat: original one-query/top-eight evidence selection, with the SAME "
            "new grounded answer contract as adaptive; this is a controlled ablation, not "
            "a replay of the historical generation release.",
            "candidate": "adaptive: bounded evidence-aware query decomposition and selection",
            "mode": "bm25",
            "context_limit": 8,
            "primary_retrieval": "mean human evidence recall@8 and complete required sources@8",
            "primary_generation": "human-reference token F1, answerability, gold evidence cited",
            "secondary": "errors, abstentions, witness validity, observed calls, tokens, latency",
            "selection": "Development only. Freeze implementation/config selection before "
            "running test; report test even if it loses. No retry-based score replacement.",
            "scope": "QASPER supplies the corresponding paper as its original task does. "
            "HotpotQA uses pooled selected paragraphs, NOT its official ten-paragraph setting.",
        },
        "limitations": [
            "Human annotations are from original dataset authors, not new expert review.",
            "Public historical benchmarks may be in model pretraining; not model-unseen data.",
            "QASPER is a consensus-answerability, text-evidence-resolvable subset; no image QA.",
            "HotpotQA is a Wikipedia multi-hop diagnostic, not scientific-paper QA.",
            "All source paragraphs are dataset text; section/paragraph locators are NOT PDF pages.",
            "Lexical answer F1 and cited evidence coverage are not semantic correctness proofs.",
            "Selected benchmark source text remains separate from the licensed demo PDF corpus.",
        ],
    }
    _write(output / "manifest.json", manifest)
    return manifest


PRODUCTION_SEED = "paper-lens-production-v4"


def _production_order(value: str) -> str:
    return hashlib.sha256(f"{PRODUCTION_SEED}:{value}".encode()).hexdigest()


def _family(paper_id: str) -> str:
    return re.sub(r"v\d+$", "", paper_id.removeprefix("qasper:"))


def _agreement(answers: list[dict]) -> dict:
    negative = sum(answer["unanswerable"] for answer in answers)
    return {
        "judgments": len(answers),
        "answerable": len(answers) - negative,
        "unanswerable": negative,
        "unanimous_available": bool(answers) and negative in (0, len(answers)),
        "multiple_annotators": len(answers) > 1,
    }


def _production_source(
    source: Path,
    *,
    members: tuple[str, ...] = ("qasper-train-v0.3.json", "qasper-dev-v0.3.json"),
) -> list[tuple[str, str, dict, dict]]:
    rows: list[tuple[str, str, dict, dict]] = []
    with tarfile.open(source) as archive:
        for filename in members:
            member = archive.extractfile(filename)
            if member is None:
                raise ValueError(f"Missing official QASPER member {filename}")
            for paper_id, document in json.load(member).items():
                rows.extend((filename, paper_id, document, qa) for qa in document["qas"])
    ids = [row[3]["question_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate upstream QASPER question ID")
    return rows


def audit_qasper_annotations(
    source: Path, exclusions: list[Path], *, test_source: Path | None = None
) -> dict:
    """Audit historical labels without exposing any question or answer text."""
    rows = _production_source(source)
    if test_source is not None:
        rows += _production_source(test_source, members=("qasper-test-v0.3.json",))
    lookup = {row[3]["question_id"]: row[3] for row in rows}
    historical = {}
    for path in exclusions:
        counts: Counter[str] = Counter()
        for line in path.read_text("utf-8").splitlines():
            case = HumanCase.model_validate_json(line)
            if case.dataset != "qasper":
                continue
            qa = lookup[case.original_id]
            answers = [item["answer"] for item in qa["answers"]]
            agreement = _agreement(answers)
            label = "positive" if case.answerable else "negative"
            counts[f"{case.split}_{label}_{len(answers)}_judgments"] += 1
            if not agreement["unanimous_available"]:
                counts["mixed_or_empty_annotations"] += 1
            elif bool(agreement["answerable"]) != case.answerable:
                counts["frozen_label_mismatch"] += 1
        historical[str(path)] = dict(sorted(counts.items()))
    result: dict[str, Any] = {
        "source_sha256": sha256(source),
        "construction": "All available annotator answerability judgments must agree; "
        "not any-annotator or majority labeling. A single judgment passes this rule.",
        "historical": historical,
        "interpretation": "Historical negative labels are original human judgments, not proof "
        "that a fact is absent. Sparse annotation, semantic ambiguity and model errors remain "
        "possible; no historical case is relabeled or rewritten.",
    }
    if test_source is not None:
        result["source_archives_sha256"] = {
            source.name: sha256(source),
            test_source.name: sha256(test_source),
        }
    return result


def _production_case(
    row: tuple[str, str, dict, dict], split: Literal["dev", "test"], encoder: Any
) -> tuple[HumanCase, tuple[Paper, list[Chunk]]] | None:
    filename, paper_id, document, qa = row
    annotations = [item["answer"] for item in qa["answers"]]
    agreement = _agreement(annotations)
    if not agreement["unanimous_available"]:
        return None
    answerable = bool(agreement["answerable"])
    paper = Paper(
        id=f"qasper:{paper_id}",
        title=document["title"],
        abstract=document["abstract"],
        license=LICENSES["qasper"],
        source_url=f"https://arxiv.org/abs/{paper_id}",
        topic="qasper_benchmark",
        status="parsed",
    )
    paragraphs = [("Abstract", document["abstract"])] + [
        (section["section_name"], paragraph)
        for section in document["full_text"]
        for paragraph in section["paragraphs"]
        if paragraph.strip()
    ]
    chunks = _paragraph_chunks(paper, paragraphs, encoder)
    groups, references = [], []
    for answer in annotations:
        reference = _reference(answer)
        if not reference:
            continue
        if not answerable:
            references.append(reference)
            continue
        group = []
        for evidence in answer["evidence"]:
            if evidence.startswith("FLOAT SELECTED") or not any(
                normalize(evidence) in normalize(chunk.text) for chunk in chunks
            ):
                break
            group.append(Evidence(paper_id=paper.id, quote=evidence))
        else:
            if group:
                groups.append(group)
                references.append(reference)
    if not references or (answerable and not groups):
        return None
    references = list(dict.fromkeys(references))
    case = HumanCase(
        id=f"{split}-production-qasper-{qa['question_id']}",
        original_id=qa["question_id"],
        original_split=filename,
        dataset="qasper",
        split=split,
        kind="scientific_qa" if answerable else "insufficient",
        question=qa["question"],
        paper_ids=[paper.id] if answerable else [],
        scope_paper_ids=[paper.id],
        evidence=groups[0] if groups else [],
        evidence_groups=groups,
        answers=references,
        expected_points=references,
        answerable=answerable,
        annotation=Annotation(
            method="QASPER_v0.3_original_NLP_practitioner_annotations",
            reviewed_by_human=True,
        ),
        provenance={
            "source_family": _family(paper_id),
            "annotation_agreement": agreement,
            "original_annotations": annotations,
        },
    )
    return case, (paper, chunks)


def _pair_candidate_eligible(row: tuple[str, str, dict, dict]) -> bool:
    """Keep pair tasks whose answer can be established positively from supplied evidence."""
    return all(item["answer"].get("yes_no") is not False for item in row[3]["answers"])


def prepare_production(
    source: Path,
    exclusions: list[Path],
    output: Path,
    database: Path,
    *,
    dev_per_label: int = 30,
    test_per_label: int = 60,
    dev_pairs: int = 10,
    test_pairs: int = 20,
    encoder: Any = None,
    test_source: Path | None = None,
    selection_seed: str = PRODUCTION_SEED,
    version: int = 4,
    id_namespace: str = "production",
    include_main: bool = True,
    exclude_false_yes_no_pairs: bool = False,
) -> dict:
    """Freeze original QASPER and honestly derived pairs without observing model outcomes."""
    if output.exists() or database.exists():
        raise FileExistsError("Production preparation requires fresh output and database paths")
    if min(dev_per_label, test_per_label, dev_pairs, test_pairs) < 0:
        raise ValueError("Production cohort quotas cannot be negative")
    if min(dev_pairs, test_pairs) < 1 or (include_main and min(dev_per_label, test_per_label) < 1):
        raise ValueError("Every enabled production cohort quota must be positive")
    audit = audit_qasper_annotations(source, exclusions, test_source=test_source)
    excluded = {
        _family(paper_id)
        for path in exclusions
        for line in path.read_text("utf-8").splitlines()
        for paper_id in (lambda case: case.paper_ids + (case.scope_paper_ids or []))(
            HumanCase.model_validate_json(line)
        )
        if paper_id.startswith("qasper:")
    }
    families: dict[str, list[tuple[str, str, dict, dict]]] = defaultdict(list)
    excluded_questions: Counter[str] = Counter()
    rows = _production_source(source)
    if test_source is not None:
        rows += _production_source(test_source, members=("qasper-test-v0.3.json",))
    question_ids = [row[3]["question_id"] for row in rows]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate upstream QASPER question ID across source archives")

    def order(value: str) -> str:
        return hashlib.sha256(f"{selection_seed}:{value}".encode()).hexdigest()

    for row in rows:
        family = _family(row[1])
        if family in excluded:
            continue
        agreement = _agreement([item["answer"] for item in row[3]["answers"]])
        if not agreement["unanimous_available"]:
            excluded_questions["mixed_or_empty_annotations"] += 1
            continue
        families[family].append(row)
    partitions: dict[str, list[str]] = defaultdict(list)
    for family, rows in sorted(families.items()):
        negative = any(row[3]["answers"][0]["answer"]["unanswerable"] for row in rows)
        # Assign entire families before selecting a question; never recycle rejected families.
        if negative:
            split = "dev" if int(order("split:" + family), 16) % 3 == 0 else "test"
            partition = f"original_{split}_negative"
        else:
            bucket = int(order("positive:" + family), 16) % 5
            partition = (
                "original_dev_positive",
                "original_test_positive",
                "original_test_positive",
                "pairs_dev",
                "pairs_test",
            )[bucket]
        partitions[partition].append(family)
    quotas = {
        "pairs_dev": 2 * dev_pairs,
        "pairs_test": 2 * test_pairs,
    }
    if include_main:
        quotas = {
            "original_dev_negative": dev_per_label,
            "original_test_negative": test_per_label,
            "original_dev_positive": dev_per_label,
            "original_test_positive": test_per_label,
            **quotas,
        }
    available = {key: len(partitions[key]) for key in quotas}
    if any(available[key] < count for key, count in quotas.items()):
        raise ValueError(f"Insufficient independent QASPER families: {available}; quotas={quotas}")
    encoder = encoder if encoder is not None else load_encoder(threads=2)
    selections: dict[str, list[HumanCase]] = defaultdict(list)
    corpus = {}
    for partition, quota in quotas.items():
        selected_split: Literal["dev", "test"] = "dev" if "_dev" in partition else "test"
        for family in sorted(partitions[partition], key=order):
            candidates = sorted(families[family], key=lambda row: order(row[3]["question_id"]))
            for row in candidates:
                negative = row[3]["answers"][0]["answer"]["unanswerable"]
                if negative != partition.endswith("_negative"):
                    continue
                if (
                    exclude_false_yes_no_pairs
                    and partition.startswith("pairs_")
                    and not _pair_candidate_eligible(row)
                ):
                    excluded_questions["pairs_false_yes_no_not_positive_evidence"] += 1
                    continue
                built = _production_case(row, selected_split, encoder)
                if built is None:
                    excluded_questions[f"{partition}_no_complete_text_evidence"] += 1
                    continue
                case, document = built
                case.id = f"{selected_split}-{id_namespace}-qasper-{case.original_id}"
                case.provenance["selection_partition"] = partition
                selections[partition].append(case)
                corpus[document[0].id] = document
                break
            if len(selections[partition]) == quota:
                break
        if len(selections[partition]) != quota:
            raise ValueError(
                f"Insufficient text-evidence-resolvable {partition}: "
                f"{len(selections[partition])}/{quota}; family availability={available}"
            )
    original = [
        case
        for partition, cases in selections.items()
        if partition.startswith("original_")
        for case in cases
    ]
    pairs = []
    for pair_split in ("dev", "test"):
        members = selections[f"pairs_{pair_split}"]
        for number in range(0, len(members), 2):
            first, second = members[number : number + 2]
            first_paper, second_paper = (corpus[case.paper_ids[0]][0] for case in (first, second))
            groups = [
                left + right
                for left, right in itertools.product(first.evidence_groups, second.evidence_groups)
            ]
            references = [
                f"{left}; {right}"
                for left, right in itertools.product(first.answers, second.answers)
            ]
            pairs.append(
                HumanCase(
                    id=f"{pair_split}-{id_namespace}-qasper-pair-{number // 2 + 1:02d}",
                    split="dev" if pair_split == "dev" else "test",
                    dataset="qasper_pairs",
                    kind="scientific_cross",
                    original_id=f"{first.original_id}:{second.original_id}",
                    original_split=f"{first.original_split};{second.original_split}",
                    question=(
                        f'For "{first_paper.title}": {first.question} '
                        f'For "{second_paper.title}": {second.question} '
                        "Answer both parts and keep the papers' experimental settings separate."
                    ),
                    paper_ids=first.paper_ids + second.paper_ids,
                    scope_paper_ids=first.paper_ids + second.paper_ids,
                    evidence=groups[0],
                    evidence_groups=groups,
                    answers=references,
                    expected_points=references,
                    answerable=True,
                    annotation=Annotation(
                        method="programmatic_pairing_of_QASPER_human_answers",
                        reviewed_by_human=False,
                    ),
                    provenance={
                        "original_human_subquestions": [
                            case.model_dump() for case in (first, second)
                        ]
                    },
                )
            )
    selected_families = {
        partition: sorted(case.provenance["source_family"] for case in cases)
        for partition, cases in selections.items()
    }
    sets = {key: set(value) for key, value in selected_families.items()}
    if any(left & right for left, right in itertools.combinations([excluded, *sets.values()], 2)):
        raise ValueError("Source-family leakage in production selection")
    output.mkdir(parents=True)
    exports = {
        "cases.jsonl": original,
        "pairs.jsonl": pairs,
        "dev-cases.jsonl": [case for case in original if case.split == "dev"],
        "dev-pairs.jsonl": [case for case in pairs if case.split == "dev"],
    }
    for filename, cases in exports.items():
        with (output / filename).open("x", encoding="utf-8", newline="\n") as stream:
            for case in sorted(cases, key=lambda case: (case.split, order(case.id))):
                stream.write(case.model_dump_json() + "\n")
    with (output / "corpus.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for paper_id in sorted(corpus):
            paper, chunks = corpus[paper_id]
            stream.write(
                json.dumps(
                    {
                        "paper": paper.model_dump(),
                        "chunks": [chunk.model_dump() for chunk in chunks],
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
    _write(output / "annotation-audit.json", audit)
    family_proof = {
        "excluded_historical_families": sorted(excluded),
        "selected_families": selected_families,
        "pairwise_intersections": {
            f"{left}__{right}": len(sets[left] & sets[right])
            for left, right in itertools.combinations(sets, 2)
        },
        "historical_intersections": {key: len(value & excluded) for key, value in sets.items()},
    }
    _write(output / "family-disjointness.json", family_proof)
    manifest = {
        "version": version,
        "derived": True,
        "selection_seed": selection_seed,
        "counts": {key: len(value) for key, value in selections.items()},
        "papers": len(corpus),
        "chunks": sum(len(chunks) for _, chunks in corpus.values()),
        "available_partition_families_before_selection": available,
        "annotation_judgment_counts": {
            partition: dict(
                sorted(
                    Counter(
                        str(case.provenance["annotation_agreement"]["judgments"]) for case in cases
                    ).items()
                )
            )
            for partition, cases in selections.items()
        },
        "files": {
            name: sha256(output / name)
            for name in (
                *exports,
                "corpus.jsonl",
                "annotation-audit.json",
                "family-disjointness.json",
            )
        },
        "source_sha256": sha256(source),
        "excluded_cases_sha256": {str(path): sha256(path) for path in exclusions},
        "source_url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "license": LICENSES["qasper"],
        "attribution": "Dasigi et al. (2021), QASPER v0.3, Allen Institute for AI.",
        "selection": "Partition source families before selecting questions. Families with any "
        "unanimous-available negative go only to negative partitions; all others to positive "
        "original or pair partitions. SHA256(seed:split:family) modulo3 assigns negative dev/test "
        "(1:2); SHA256(seed:positive:family) modulo5 assigns original dev/test/pair dev/test "
        "(1:2:1:1). Seeded hash orders families/questions; select one eligible question per "
        "family. Official QASPER archives are pooled as configured, with original_split retained. "
        "No model outcomes.",
        "annotation_policy": "Every available human answerability judgment agrees. Single "
        "judgment cases are explicitly identified; unanimity is not necessarily multi-rater "
        "consensus. Original answer objects including unanswerable/evidence are preserved. "
        "Positive scoring references require complete text-resolvable evidence. "
        + (
            "Pair questions exclude false yes/no subquestions because bounded evidence cannot "
            "prove paper-wide absence. "
            if exclude_false_yes_no_pairs
            else ""
        )
        + "Pair questions are programmatic compounds, NOT original human-authored or "
        "human-reviewed comparisons.",
        "protocol": {
            "selection": "Only dev-cases.jsonl and dev-pairs.jsonl may be inspected or used for "
            "policy selection. Freeze implementation, gates and configuration before one "
            "held-out test observation per condition; do not replace failed results.",
            "corpus": "Single shared licensed paper corpus; every task has explicit paper scope.",
            "test_contents_inspected_during_preparation": False,
        },
        "exclusions": dict(excluded_questions),
        "limitations": [
            "Public historical papers/answers may occur in model pretraining.",
            "Single available judgment is not independent multi-annotator confirmation.",
            "Human unanswerability judgments can be fallible; no synthetic negatives added.",
            "Pairing and compound questions are programmatic, not human reviewed.",
            "Paragraph locators are not PDF page numbers; no image/table-only positive QA.",
            "This balanced subset does not estimate natural deployment class prevalence.",
            *(
                [
                    "Zero errors among60 negatives has a one-sided95% binomial upper bound of "
                    "1-0.05**(1/60), approximately4.87%, assuming independent representative "
                    "trials; this selected public subset does not establish that deployment "
                    "assumption."
                ]
                if include_main
                else ["This pair-only cohort does not evaluate unanswerable-question behavior."]
            ),
        ],
    }
    if test_source is not None:
        manifest["source_archives_sha256"] = {
            source.name: sha256(source),
            test_source.name: sha256(test_source),
        }
        manifest["source_urls"] = [
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        ]
    _write(output / "manifest.json", manifest)
    # Import lazily because quality imports this module for the common case schema.
    from .quality import import_corpus

    import_corpus(output / "corpus.jsonl", database)
    return manifest


def prepare_consensus_negatives(
    source: Path,
    test_source: Path,
    previous: Path,
    output: Path,
    database: Path,
    *,
    dev_negatives: int = 14,
    test_negatives: int = 60,
    encoder: Any = None,
) -> dict:
    """Keep v4 intact; replace only the new cohort's test negatives with replicated labels."""
    if output.exists() or database.exists():
        raise FileExistsError("Consensus preparation requires fresh output and database paths")
    if min(dev_negatives, test_negatives) < 1:
        raise ValueError("Consensus negative quotas must be positive")
    prior = json.loads((previous / "manifest.json").read_text("utf-8"))
    for name, digest in prior["files"].items():
        if sha256(previous / name) != digest:
            raise ValueError("Prior frozen cohort differs from its manifest")
    if sha256(source) != prior["source_sha256"]:
        raise ValueError("Original QASPER source differs from the v4 archive")
    proof = json.loads((previous / "family-disjointness.json").read_text("utf-8"))
    old_families = {family for values in proof["selected_families"].values() for family in values}
    historical = set(proof["excluded_historical_families"])
    excluded = old_families | historical
    candidates: dict[str, list[tuple[str, str, dict, dict]]] = defaultdict(list)
    exclusions: Counter[str] = Counter()
    archives = {
        "qasper-train-v0.3.json": sha256(source),
        "qasper-dev-v0.3.json": sha256(source),
        "qasper-test-v0.3.json": sha256(test_source),
    }
    rows = _production_source(source) + _production_source(
        test_source, members=("qasper-test-v0.3.json",)
    )
    for row in rows:
        family = _family(row[1])
        if family in excluded:
            continue
        annotations = row[3]["answers"]
        workers = {item.get("worker_id") for item in annotations}
        if (
            len(annotations) < 2
            or None in workers
            or "" in workers
            or len(workers) != len(annotations)
            or not all(item["answer"]["unanswerable"] is True for item in annotations)
        ):
            exclusions["not_independent_unanimous_negative"] += 1
            continue
        candidates[family].append(row)
    seed = "paper-lens-production-v5"

    def order(value: str) -> str:
        return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()

    # Freeze all family roles before reading any selected question or paper text.
    ordered = sorted(candidates, key=order)
    if len(ordered) < dev_negatives + test_negatives:
        raise ValueError(f"Only {len(ordered)} independent unanimous-negative families available")
    allocation = {
        family: "test" if number < test_negatives else "dev"
        for number, family in enumerate(ordered[: test_negatives + dev_negatives])
    }
    encoder = encoder if encoder is not None else load_encoder(threads=2)
    new_cases, new_corpus = [], {}
    source_counts: Counter[str] = Counter()
    for family, split in allocation.items():
        row = min(candidates[family], key=lambda item: order(item[3]["question_id"]))
        built = _production_case(row, "dev" if split == "dev" else "test", encoder)
        if built is None or not built[1][1]:
            raise ValueError("Preallocated negative family has no usable paper corpus")
        case, document = built
        case.id = f"{split}-production-v5-qasper-{case.original_id}"
        case.provenance.update(
            {
                "selection_partition": f"consensus_negative_{split}",
                "original_annotation_records": row[3]["answers"],
                "source_archive_sha256": archives[row[0]],
            }
        )
        case.provenance["annotation_agreement"]["unique_annotators"] = len(row[3]["answers"])
        new_cases.append(case)
        new_corpus[document[0].id] = document
        source_counts[row[0]] += 1
    original_dev = load_human_cases(previous / "cases.jsonl", "dev")
    original_test = load_human_cases(previous / "cases.jsonl", "test")
    reused_test = [case for case in original_test if case.answerable]
    main = original_dev + reused_test + new_cases
    pairs = [
        case
        for split in ("dev", "test")
        for case in load_human_cases(previous / "pairs.jsonl", split)
    ]
    groups = {
        f"{name}_{split}": {
            _family(paper)
            for case in cases
            if case.split == split
            for paper in case.scope_paper_ids or []
        }
        for name, cases in (("main", main), ("pairs", pairs))
        for split in ("dev", "test")
    }
    if any(left & right for left, right in itertools.combinations(groups.values(), 2)):
        raise ValueError("Consensus cohort source-family leakage")
    if set(allocation) & excluded or set().union(*groups.values()) & historical:
        raise ValueError("Consensus cohort reuses an excluded source family")
    output.mkdir(parents=True)
    for name, cases in (
        ("cases.jsonl", main),
        ("dev-cases.jsonl", [case for case in main if case.split == "dev"]),
    ):
        with (output / name).open("x", encoding="utf-8", newline="\n") as text_stream:
            for case in sorted(cases, key=lambda case: (case.split, order(case.id))):
                text_stream.write(case.model_dump_json() + "\n")
    for name in ("pairs.jsonl", "dev-pairs.jsonl"):
        with (output / name).open("xb") as binary_stream:
            binary_stream.write((previous / name).read_bytes())
    with (output / "corpus.jsonl").open("xb") as corpus_stream:
        corpus_stream.write((previous / "corpus.jsonl").read_bytes())
        for paper_id in sorted(new_corpus):
            paper, chunks = new_corpus[paper_id]
            corpus_stream.write(
                (
                    json.dumps(
                        {
                            "paper": paper.model_dump(),
                            "chunks": [chunk.model_dump() for chunk in chunks],
                        },
                        ensure_ascii=True,
                    )
                    + "\n"
                ).encode()
            )
    family_proof = {
        "historical_families": sorted(historical),
        "v4_corpus_families": sorted(old_families),
        "new_family_allocation_in_seeded_hash_order": allocation,
        "cohort_families": {key: sorted(value) for key, value in groups.items()},
        "pairwise_intersections": {
            f"{left}__{right}": len(groups[left] & groups[right])
            for left, right in itertools.combinations(groups, 2)
        },
        "new_vs_all_v4_and_historical_intersection": len(set(allocation) & excluded),
    }
    _write(output / "family-disjointness.json", family_proof)
    manifest = {
        "version": 5,
        "derived": True,
        "selection_seed": seed,
        "counts": {
            **{
                f"main_{split}_{label}": sum(
                    case.split == split and case.answerable == answerable for case in main
                )
                for split in ("dev", "test")
                for label, answerable in (("positive", True), ("negative", False))
            },
            **{
                f"pairs_{split}": sum(case.split == split for case in pairs)
                for split in ("dev", "test")
            },
            "new_negative_dev": dev_negatives,
            "new_negative_test": test_negatives,
            "papers": prior["papers"] + len(new_corpus),
            "chunks": prior["chunks"] + sum(len(chunks) for _, chunks in new_corpus.values()),
        },
        "eligible_new_negative_families": len(candidates),
        "selected_new_negative_source_counts": dict(source_counts),
        "new_negative_judgment_counts": {
            split: dict(
                Counter(
                    str(case.provenance["annotation_agreement"]["judgments"])
                    for case in new_cases
                    if case.split == split
                )
            )
            for split in ("dev", "test")
        },
        "files": {
            name: sha256(output / name)
            for name in (
                "cases.jsonl",
                "dev-cases.jsonl",
                "pairs.jsonl",
                "dev-pairs.jsonl",
                "corpus.jsonl",
                "family-disjointness.json",
            )
        },
        "source_archives_sha256": {
            source.name: sha256(source),
            test_source.name: sha256(test_source),
        },
        "original_v4_manifest_sha256": sha256(previous / "manifest.json"),
        "original_v4_files_sha256": prior["files"],
        "source_urls": [
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
            "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        ],
        "license": LICENSES["qasper"],
        "attribution": "Dasigi et al. (2021), QASPER v0.3, Allen Institute for AI.",
        "selection": "Exclude every historical/v4 family. Require every available judgment "
        "unanswerable, >=2 distinct nonempty worker IDs, no repeated worker. Sort eligible "
        "families by SHA256(seed:family); first60->test, next14->dev (quotas recorded above). "
        "Freeze all family roles before constructing text. Select one question per family "
        "by SHA256(seed:question_id). No model outcomes or generated negatives.",
        "reuse": "Original v4 development cases are unchanged and augmented with14 stronger "
        "negatives. Original UNOBSERVED v4 positive test cases and pair test tasks are reused, "
        "not newly independent positive examples. Pair files are byte-identical. All v4 corpus "
        "papers remain, including unused original test-negative papers.",
        "rationale": "Cohort design improvement based on DEVELOPMENT annotation-reliability "
        "audit, not erasure of failed v4 development scores. All v4 files/results remain intact; "
        "no original label is overwritten or retuned.",
        "protocol": {
            "selection": "Only dev-cases/dev-pairs may be inspected or used for policy "
            "selection. Freeze implementation, numeric gates and protocol before "
            "held-out observations.",
            "test_contents_inspected": False,
        },
        "limitations": [
            "Replicated human unanimity is not proof of scientific absence.",
            "Public historical papers may occur in model pretraining.",
            "Pairs are programmatic, not human-authored comparison questions.",
            "Positive/evidence eligibility is inherited unchanged from v4.",
        ],
        "exclusions": dict(exclusions),
    }
    _write(output / "manifest.json", manifest)
    from .quality import import_corpus

    import_corpus(output / "corpus.jsonl", database)
    return manifest


def load_human_cases(path: Path, split: str) -> list[HumanCase]:
    manifest_path = path.with_name("manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest["files"][path.name] != sha256(path):
            raise ValueError("Human benchmark differs from its frozen manifest")
    cases = [HumanCase.model_validate_json(line) for line in path.read_text("utf-8").splitlines()]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate human benchmark ID")
    derived = manifest_path.exists() and manifest.get("derived") is True
    ai_rehearsal = (
        manifest_path.exists()
        and manifest.get("qualification_mode") == "ai_rehearsal"
        and manifest.get("release_eligible") is False
    )
    if any(
        not case.annotation.reviewed_by_human
        and not (
            derived
            and case.dataset == "qasper_pairs"
            and case.annotation.method == "programmatic_pairing_of_QASPER_human_answers"
        )
        and not (
            ai_rehearsal
            and case.dataset == "deployed_ai_rehearsal_v1"
            and case.annotation.method == "ai_only_source_bound_rehearsal_with_ai_adjudication"
        )
        for case in cases
    ):
        raise ValueError("External benchmark requires original human annotations")
    selected = [case for case in cases if case.split == split]
    if not selected:
        raise ValueError("No human benchmark cases in the requested split")
    return selected


def human_retrieval_metrics(case: HumanCase, hits: list[SearchHit], limit: int = 8) -> dict:
    groups = case.evidence_groups or [case.evidence]
    observations = [
        retrieval_metrics(
            case.model_copy(update={"evidence": group}),
            hits,
            limit=limit,
            ranking_limit=limit,
        )
        for group in groups
    ]
    return max(observations, key=lambda item: item[f"evidence_recall_at_{limit}"] or 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runtime/human-benchmark"))
    parser.add_argument("--output", type=Path, default=Path("eval/human-v1"))
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    options = parser.parse_args(argv)
    print(json.dumps(prepare(options.source, options.output, options.database), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
