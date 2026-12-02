"""Reproducible, human-annotated external evaluation, separate from the demo corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import Field

from .evaluation import Annotation, EvalCase, Evidence, normalize, retrieval_metrics
from .models import Chunk, Paper, SearchHit
from .retrieval import connect, embedding_text, initialize, load_encoder, token_count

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
                    (chunk.id, chunk.title, chunk.section, chunk.text),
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
    if any(
        not case.annotation.reviewed_by_human
        and not (
            derived
            and case.dataset == "qasper_pairs"
            and case.annotation.method == "programmatic_pairing_of_QASPER_human_answers"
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
    parser.add_argument(
        "--database", type=Path, default=Path("runtime/human-benchmark/corpus.sqlite")
    )
    options = parser.parse_args(argv)
    print(json.dumps(prepare(options.source, options.output, options.database), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
