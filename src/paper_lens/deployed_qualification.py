"""Sealed human annotation workflow for the verified deployed corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .defaults import SHIPPED_DEFAULTS
from .evaluation import source_hashes
from .releases import ResolvedRelease, resolve_active, verify_release
from .retrieval import DatabaseTarget, connect

CASE_TYPES = ("answerable", "table_numeric", "unanswerable")
UNSAFE_TABLE_STATUSES = {
    "complexity_limit",
    "unqualified_caption",
    "text_coverage_unqualified",
    "header_unqualified",
    "structure_unqualified",
    "encoding_unqualified",
}


@dataclass(frozen=True)
class ReleaseSource:
    release_id: str
    database: DatabaseTarget
    vectors: Path
    manifest_path: Path
    manifest: dict[str, Any]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())


def _jsonl_sha256(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            (json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode(
                "utf-8"
            )
        )
    return digest.hexdigest()


def _exclusive_directory(path: Path) -> Path:
    path = path.resolve()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")
    path.mkdir(parents=True)
    return path


def family(paper_id: str) -> str:
    value = paper_id.removeprefix("qasper:")
    match = re.search(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)", value)
    return match.group(1) if match else re.sub(r"v\d+$", "", value).casefold()


def normalize_question(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _walk(value: Any) -> tuple[set[str], set[str]]:
    families: set[str] = set()
    questions: set[str] = set()
    if isinstance(value, dict):
        question = value.get("question")
        if isinstance(question, str) and question.strip():
            questions.add(normalize_question(question))
        for key in ("paper_id",):
            paper_id = value.get(key)
            if isinstance(paper_id, str) and paper_id:
                families.add(family(paper_id))
        for key in (
            "paper_ids",
            "scope_paper_ids",
            "historical_families",
            "v4_corpus_families",
            "new_families",
        ):
            items = value.get(key)
            if isinstance(items, list):
                families.update(family(item) for item in items if isinstance(item, str) and item)
        for item in value.values():
            nested_families, nested_questions = _walk(item)
            families.update(nested_families)
            questions.update(nested_questions)
    elif isinstance(value, list):
        for item in value:
            nested_families, nested_questions = _walk(item)
            families.update(nested_families)
            questions.update(nested_questions)
    return families, questions


def public_exclusions(root: Path) -> dict[str, Any]:
    """Hash and inspect only public cohort definitions, never answer-run outputs."""
    root = root.resolve()
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix == ".jsonl" and any(
            token in path.name for token in ("cases", "pairs", "papers")
        ):
            files.append(path)
        elif path.name == "family-disjointness.json":
            files.append(path)
    families: set[str] = set()
    questions: set[str] = set()
    hashes: dict[str, str] = {}
    for path in sorted(set(files)):
        relative = path.relative_to(root).as_posix()
        hashes[relative] = sha256(path)
        if path.suffix == ".jsonl":
            values = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
        else:
            values = _json(path)
        found_families, found_questions = _walk(values)
        families.update(found_families)
        questions.update(found_questions)
    return {
        "root": str(root),
        "files": hashes,
        "families": sorted(families),
        "normalized_questions": sorted(questions),
    }


def _release_source(releases: Path, release_id: str | None) -> ReleaseSource:
    resolved: ResolvedRelease = (
        verify_release(releases, release_id) if release_id else resolve_active(releases)
    )
    return ReleaseSource(
        release_id=resolved.release_id,
        database=resolved.database,
        vectors=resolved.vectors,
        manifest_path=resolved.vectors.parent / "manifest.json",
        manifest=resolved.manifest,
    )


def _read_corpus(release: ReleaseSource) -> list[dict[str, Any]]:
    with connect(release.database) as db:
        papers = {
            paper_id: json.loads(payload)
            for paper_id, payload in db.execute("SELECT id,payload FROM papers")
        }
        reports = {
            key.removeprefix("parse:"): json.loads(value)
            for key, value in db.execute(
                "SELECT key,value FROM corpus_meta WHERE key LIKE 'parse:%'"
            )
        }
        rows = []
        for paper_id, paper in papers.items():
            report = reports.get(paper_id)
            if report is None or paper.get("status") not in {"parsed", "parsed_partial"}:
                continue
            chunks = []
            for _chunk_id, payload, blocks in db.execute(
                "SELECT c.id,c.payload,p.blocks FROM chunks c "
                "JOIN provenance p ON p.chunk_id=c.id WHERE c.paper_id=?",
                (paper_id,),
            ):
                chunk = json.loads(payload)
                locators = json.loads(blocks)
                kinds = {item.get("kind") for item in locators if isinstance(item, dict)}
                chunks.append(
                    {
                        **chunk,
                        "locators": locators,
                        "source_text_sha256": hashlib.sha256(
                            chunk["text"].encode("utf-8")
                        ).hexdigest(),
                        "contains_table": "table" in kinds,
                    }
                )
            chunks.sort(
                key=lambda item: (
                    item.get("page_start") or 0,
                    min(
                        (
                            locator.get("block", 0)
                            for locator in item["locators"]
                            if isinstance(locator, dict)
                        ),
                        default=0,
                    ),
                    item["id"],
                )
            )
            rows.append({"paper": paper, "report": report, "chunks": chunks})
    return rows


def _unsafe_pages(report: dict[str, Any]) -> set[int]:
    unsafe = set(report.get("empty_pages", []))
    for flag in report.get("extraction_flags", []):
        match = re.fullmatch(r"page:(\d+):(.+)", flag)
        if match and match.group(2) != "ocr":
            unsafe.add(int(match.group(1)))
        elif match and match.group(2) == "ocr":
            unsafe.add(int(match.group(1)))
    for page in report.get("pages", []):
        if page.get("status") != "extracted":
            unsafe.add(page["page"])
        if page.get("table_detection", {}).get("status") in UNSAFE_TABLE_STATUSES:
            unsafe.add(page["page"])
    return unsafe


def _safe_chunk(chunk: dict[str, Any], unsafe_pages: set[int]) -> bool:
    start, end = chunk.get("page_start"), chunk.get("page_end")
    return (
        isinstance(start, int)
        and isinstance(end, int)
        and not set(range(start, end + 1)) & unsafe_pages
        and len(chunk.get("text", "").strip()) >= 40
    )


def _eligible(row: dict[str, Any], case_type: str) -> bool:
    report, chunks = row["report"], row["chunks"]
    unsafe = _unsafe_pages(report)
    safe = [chunk for chunk in chunks if _safe_chunk(chunk, unsafe)]
    if case_type == "unanswerable":
        return report.get("qualification") == "complete" and not report.get("extraction_flags")
    if case_type == "table_numeric":
        return any(chunk["contains_table"] and re.search(r"\d", chunk["text"]) for chunk in safe)
    return bool(safe)


def _order(seed: str, case_type: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{case_type}:{value}".encode()).hexdigest()


def select_sample(
    corpus: list[dict[str, Any]],
    excluded_families: set[str],
    *,
    seed: str,
    counts: dict[str, int],
) -> list[tuple[str, dict[str, Any]]]:
    if set(counts) != set(CASE_TYPES) or any(
        type(count) is not int or count < 0 for count in counts.values()
    ):
        raise ValueError(f"Counts must contain non-negative integers for {CASE_TYPES}")
    candidates = [row for row in corpus if family(row["paper"]["id"]) not in excluded_families]
    selected: list[tuple[str, dict[str, Any]]] = []
    used: set[str] = set()
    # Reserve pristine sources for absence judgments before selecting positive cases.
    for case_type in ("unanswerable", "table_numeric", "answerable"):
        eligible = [
            row
            for row in candidates
            if family(row["paper"]["id"]) not in used and _eligible(row, case_type)
        ]
        eligible.sort(key=lambda row: _order(seed, case_type, family(row["paper"]["id"])))
        wanted = counts[case_type]
        if len(eligible) < wanted:
            raise ValueError(
                f"Insufficient fresh {case_type} families: need {wanted}, have {len(eligible)}"
            )
        for row in eligible[:wanted]:
            used.add(family(row["paper"]["id"]))
            selected.append((case_type, row))
    return selected


def _packet(case_type: str, row: dict[str, Any], seed: str) -> dict[str, Any]:
    paper, report, chunks = row["paper"], row["report"], row["chunks"]
    packet_id = (
        "deployed-"
        + hashlib.sha256(f"{seed}:{case_type}:{family(paper['id'])}".encode()).hexdigest()[:20]
    )
    unsafe = _unsafe_pages(report)
    return {
        "version": 1,
        "packet_id": packet_id,
        "requested_case_type": case_type,
        "source_family": family(paper["id"]),
        "paper": paper,
        "extraction": {
            "qualification": report["qualification"],
            "page_count": report["page_count"],
            "extraction_flags": report.get("extraction_flags", []),
            "unsafe_evidence_pages": sorted(unsafe),
            "report": report,
        },
        "chunks": chunks,
        "safe_evidence_chunk_ids": [chunk["id"] for chunk in chunks if _safe_chunk(chunk, unsafe)],
        "authoring_boundary": {
            "allowed": [
                "paper metadata in this packet",
                "chunk text and exact page/block provenance in this packet",
                "the original PDF when independently checked by the annotator",
            ],
            "forbidden": [
                "Paper Lens answers",
                "Paper Lens answer-review output",
                "candidate evaluation outcomes",
                "another primary annotator's submission before both are complete",
            ],
            "status": "awaiting_two_independent_annotations_and_adjudication",
        },
    }


def _checksums(root: Path, paths: list[Path]) -> dict[str, Any]:
    return {
        "version": 1,
        "files": {
            path.relative_to(root).as_posix(): {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(paths)
        },
    }


def prepare(
    *,
    release: ReleaseSource,
    public_root: Path,
    output: Path,
    seed: str,
    counts: dict[str, int],
) -> dict[str, Any]:
    exclusions = public_exclusions(public_root)
    selected = select_sample(
        _read_corpus(release), set(exclusions["families"]), seed=seed, counts=counts
    )
    output = _exclusive_directory(output)
    packets_dir = output / "packets"
    packets_dir.mkdir()
    packet_records = []
    files: list[Path] = []
    for case_type, row in selected:
        packet = _packet(case_type, row, seed)
        path = packets_dir / f"{packet['packet_id']}.json"
        _write_json(path, packet)
        files.append(path)
        packet_records.append(
            {
                "packet_id": packet["packet_id"],
                "requested_case_type": case_type,
                "paper_id": packet["paper"]["id"],
                "source_family": packet["source_family"],
                "path": path.relative_to(output).as_posix(),
                "sha256": sha256(path),
            }
        )
    annotation_template = {
        "packet_id": "<packet_id>",
        "packet_sha256": "<packet_sha256>",
        "annotator": {
            "id": "<stable local identity>",
            "actor_type": "human",
            "expertise": "<relevant expertise>",
            "identity_verified_by_tool": False,
        },
        "completed_at": "<timezone-qualified ISO-8601>",
        "independent_of_other_primary_annotation": True,
        "attestation": {
            "paper_lens_answers_used": False,
            "answering_system_output_used": False,
            "only_packet_and_original_pdf_used": True,
        },
        "case": {
            "case_type": "<answerable|table_numeric|unanswerable>",
            "question": "<question>",
            "answerable": True,
            "reference_answers": ["<independently authored reference>"],
            "expected_points": ["<required point>"],
            "evidence": [{"chunk_id": "<exact chunk id>", "quote": "<literal substring>"}],
            "scope_review": {
                "reviewed_chunk_ids": ["<chunk ids actually reviewed>"],
                "reviewed_pages": [1],
                "dependency_pages": [1],
                "omitted_content_dependency": False,
                "omitted_content_rationale": "<why extraction omissions cannot affect this label>",
            },
        },
    }
    adjudication_template = {
        "packet_id": "<packet_id>",
        "packet_sha256": "<packet_sha256>",
        "adjudicator": {
            "id": "<identity distinct from both primary annotators>",
            "actor_type": "human",
            "expertise": "<relevant expertise>",
            "identity_verified_by_tool": False,
        },
        "completed_at": "<timezone-qualified ISO-8601>",
        "annotation_sha256": ["<first>", "<second>"],
        "decision": "<accept_first|accept_second|resolved>",
        "rationale": "<source-based resolution>",
        "attestation": {
            "paper_lens_answers_used": False,
            "answering_system_output_used": False,
            "source_packet_rechecked": True,
            "independent_adjudication": True,
        },
        "final_case": annotation_template["case"],
    }
    for name, value in (
        ("annotation-template.json", annotation_template),
        ("adjudication-template.json", adjudication_template),
    ):
        path = output / name
        _write_json(path, value)
        files.append(path)
    manifest = {
        "version": 1,
        "phase": "candidate_annotation_packet",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "selection_seed": seed,
        "counts": counts,
        "selection": (
            "Exclude every family in public case/pair definitions, reserve pristine complete "
            "papers for unanswerable slots, then select table/numeric and answerable slots by "
            "SHA256(seed:type:family). One case slot per family; no question or answer is "
            "generated and no answering system is invoked."
        ),
        "release": {
            "release_id": release.release_id,
            "root": str(release.vectors.parent.parent),
            "manifest_sha256": sha256(release.manifest_path),
            "manifest": release.manifest,
        },
        "public_exclusions": exclusions,
        "packets": packet_records,
        "human_action_remaining": [
            "Two primary annotators must work independently from each source packet.",
            "A distinct adjudicator must resolve the two source-bound submissions.",
            "Annotator identities and expertise are recorded claims, not authenticated "
            "by this tool.",
            "Only a clean-tree production-sized 60 positive/60 unanswerable cohort may freeze.",
        ],
        "labels_created": False,
        "paper_lens_answers_used": False,
    }
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    files.append(manifest_path)
    _write_json(output / "checksums.json", _checksums(output, files))
    return manifest


def verify_checksums(root: Path) -> dict[str, Any]:
    root = root.resolve()
    checksums = _json(root / "checksums.json")
    expected = set(checksums["files"])
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "checksums.json"
    }
    if actual != expected:
        raise ValueError("Artifact file set differs from checksums.json")
    for relative, record in checksums["files"].items():
        path = root / Path(relative)
        if path.is_symlink() or sha256(path) != record["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {relative}")
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Artifact size mismatch: {relative}")
    return checksums


def verify_frozen_artifact(root: Path) -> dict[str, Any]:
    root = root.resolve()
    checksums = verify_checksums(root)
    required = {"cases.jsonl", "manifest.json", "protocol.json", "receipt.json"}
    if set(checksums["files"]) != required:
        raise ValueError("Frozen cohort must contain cases, manifest, protocol and receipt")
    manifest = _json(root / "manifest.json")
    protocol = _json(root / "protocol.json")
    receipt = _json(root / "receipt.json")
    cases = [
        json.loads(line) for line in (root / "cases.jsonl").read_text("utf-8").splitlines() if line
    ]
    mode = manifest.get("qualification_mode")
    eligible = manifest.get("release_eligible")
    if mode not in {"human_release", "ai_rehearsal"} or type(eligible) is not bool:
        raise ValueError("Frozen cohort qualification mode is invalid")
    expected_eligible = mode == "human_release"
    expected_actor = "human" if expected_eligible else "ai"
    expected_dataset = "deployed_expert_v1" if expected_eligible else "deployed_ai_rehearsal_v1"
    expected_method = (
        "two_independent_human_annotations_plus_human_adjudication"
        if expected_eligible
        else "ai_only_source_bound_rehearsal_with_ai_adjudication"
    )
    expected_phase = (
        "frozen_deployed_expert_cohort" if expected_eligible else "frozen_deployed_ai_rehearsal"
    )
    if (
        eligible is not expected_eligible
        or manifest.get("phase") != expected_phase
        or protocol.get("qualification_mode", "human_release") != mode
        or protocol.get("release_eligible", True) is not eligible
        or receipt.get("qualification_mode") != mode
        or receipt.get("release_eligible") is not eligible
        or receipt.get("actor_type") != expected_actor
    ):
        raise ValueError("Frozen cohort release eligibility provenance is inconsistent")
    cases_path = root / "cases.jsonl"
    cases_digest = sha256(cases_path)
    case_ids = [case.get("id") for case in cases]
    if (
        not cases
        or len(set(case_ids)) != len(case_ids)
        or manifest.get("files", {}).get(cases_path.name) != cases_digest
        or protocol.get("cases_sha256") != cases_digest
        or protocol.get("case_ids") != case_ids
        or protocol.get("candidate_config", {}).get("case_ids") != case_ids
        or receipt.get("cases") != len(cases)
    ):
        raise ValueError("Frozen cohort cases are not consistently bound")
    release = manifest.get("verified_deployed_release")
    corpus = protocol.get("corpus")
    if not isinstance(release, dict) or not isinstance(corpus, dict):
        raise ValueError("Frozen cohort release identity is missing")
    identity_keys = (
        "release_id",
        "manifest_sha256",
        "signature",
        "database_schema",
        "vectors_sha256",
        "papers",
        "chunks",
    )
    if (
        {key: release.get(key) for key in identity_keys} != corpus
        or release.get("manifest", {}).get("corpus_signature") != corpus.get("signature")
        or release.get("manifest", {}).get("database", {}).get("schema")
        != corpus.get("database_schema")
        or release.get("manifest", {}).get("files", {}).get("corpus.vectors.npz", {}).get("sha256")
        != corpus.get("vectors_sha256")
    ):
        raise ValueError("Frozen cohort release identity differs across artifacts")
    actor_receipts = receipt.get("actors")
    if not isinstance(actor_receipts, list):
        raise ValueError("Frozen cohort actor receipt is missing")
    receipt_by_packet = {
        item.get("packet_id"): item.get("actors")
        for item in actor_receipts
        if isinstance(item, dict)
    }
    if len(receipt_by_packet) != len(actor_receipts):
        raise ValueError("Frozen cohort actor receipt has duplicate packet IDs")
    digest_pattern = re.compile(r"[a-f0-9]{64}")
    answerable = 0
    numeric = 0
    families = []
    for case in cases:
        provenance = case.get("provenance")
        annotation = case.get("annotation")
        packet_id = case.get("original_id")
        if (
            not isinstance(provenance, dict)
            or not isinstance(annotation, dict)
            or case.get("id") != f"test-{packet_id}"
            or case.get("dataset") != expected_dataset
            or annotation.get("reviewed_by_human") is not expected_eligible
            or annotation.get("method") != expected_method
            or provenance.get("qualification_mode") != mode
            or provenance.get("release_eligible") is not eligible
            or provenance.get("identity_verified_by_tool") is not False
            or provenance.get("paper_lens_answers_used") is not False
        ):
            raise ValueError("Frozen cohort case provenance contradicts qualification mode")
        actors = provenance.get("actors")
        if not isinstance(actors, list) or len(actors) != 3:
            raise ValueError("Frozen cohort case must retain exactly three actors")
        identities = [actor.get("id") for actor in actors if isinstance(actor, dict)]
        roles = [actor.get("role") for actor in actors if isinstance(actor, dict)]
        actor_types = [actor.get("actor_type") for actor in actors if isinstance(actor, dict)]
        if (
            len(identities) != 3
            or len(set(identities)) != 3
            or not all(isinstance(identity, str) and identity for identity in identities)
            or roles.count("primary_annotator") != 2
            or roles.count("adjudicator") != 1
            or set(actor_types) != {expected_actor}
            or any(
                identity.casefold().startswith("ai:") != (expected_actor == "ai")
                for identity in identities
                if isinstance(identity, str)
            )
            or set(provenance.get("annotator_ids", []))
            != {actor["id"] for actor in actors if actor.get("role") == "primary_annotator"}
            or provenance.get("adjudicator_id")
            != next(
                (actor["id"] for actor in actors if actor.get("role") == "adjudicator"),
                None,
            )
            or receipt_by_packet.get(packet_id) != actors
        ):
            raise ValueError("Frozen cohort actor identities or roles are inconsistent")
        annotation_hashes = provenance.get("annotation_sha256")
        if (
            not digest_pattern.fullmatch(str(provenance.get("packet_sha256", "")))
            or not isinstance(annotation_hashes, list)
            or len(annotation_hashes) != 2
            or not all(digest_pattern.fullmatch(str(value)) for value in annotation_hashes)
            or not digest_pattern.fullmatch(str(provenance.get("adjudication_sha256", "")))
        ):
            raise ValueError("Frozen cohort annotation provenance hashes are invalid")
        answerable += int(case.get("answerable") is True)
        numeric += int(case.get("kind") == "numeric")
        families.append(provenance.get("source_family"))
    counts = {
        "answerable": answerable,
        "unanswerable": len(cases) - answerable,
        "table_numeric": numeric,
    }
    if (
        manifest.get("counts") != counts
        or not all(isinstance(value, str) and value for value in families)
        or len(set(families)) != len(families)
        or manifest.get("family_disjoint") is not True
        or manifest.get("public_family_overlap") != 0
        or manifest.get("public_question_overlap") != 0
    ):
        raise ValueError("Frozen cohort manifest counts differ from cases")
    if expected_eligible and (
        counts != {"answerable": 60, "unanswerable": 60, "table_numeric": 20}
    ):
        raise ValueError("Release-eligible cohort does not satisfy production case quotas")
    if receipt.get("input_sha256") != manifest.get("input_sha256") or not all(
        digest_pattern.fullmatch(str(value))
        for value in (receipt.get("input_sha256") or {}).values()
    ):
        raise ValueError("Frozen cohort input provenance hashes are inconsistent")
    return {
        "status": "verified",
        "artifact": str(root),
        "files": len(checksums["files"]),
        "qualification_mode": mode,
        "release_eligible": eligible,
        "cases": len(cases),
        "actor_type": expected_actor,
    }


def _time(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("Completion time must be a timezone-qualified ISO-8601 string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Completion time must include a timezone")
    return value


def _actor(value: Any, role: str) -> tuple[str, str]:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        raise ValueError(f"{role} identity is missing")
    identity = value["id"].strip()
    if not identity:
        raise ValueError(f"{role} identity is empty")
    actor_type = value.get("actor_type")
    if actor_type not in {"human", "ai"}:
        raise ValueError(f"{role} actor_type must be human or ai")
    if actor_type == "ai" and not identity.casefold().startswith("ai:"):
        raise ValueError(f"{role} AI identity must use an explicit ai: prefix")
    if actor_type == "human" and identity.casefold().startswith("ai:"):
        raise ValueError(f"{role} human identity cannot use an ai: prefix")
    if value.get("identity_verified_by_tool") is not False:
        raise ValueError("The workflow must not claim it authenticated actor identities")
    return identity, actor_type


def _attestation(value: dict[str, Any], *, adjudication: bool = False) -> None:
    expected_false = ("paper_lens_answers_used", "answering_system_output_used")
    if any(value.get(key) is not False for key in expected_false):
        raise ValueError("Labels must not use Paper Lens or answering-system outputs")
    required_true = (
        ("source_packet_rechecked", "independent_adjudication")
        if adjudication
        else ("only_packet_and_original_pdf_used",)
    )
    if any(value.get(key) is not True for key in required_true):
        raise ValueError("Required source-only independence attestation is absent")


def _packet_lookup(packet: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], set[int]]:
    return {chunk["id"]: chunk for chunk in packet["chunks"]}, set(
        packet["extraction"]["unsafe_evidence_pages"]
    )


def validate_case(packet: dict[str, Any], case: dict[str, Any]) -> None:
    case_type = case.get("case_type")
    if case_type != packet["requested_case_type"]:
        raise ValueError("Case type differs from the preselected packet slot")
    question = case.get("question")
    if not isinstance(question, str) or len(question.strip()) < 12:
        raise ValueError("Question is missing or too short")
    expected_answerable = case_type != "unanswerable"
    if case.get("answerable") is not expected_answerable:
        raise ValueError("Answerability conflicts with the preselected case type")
    references = case.get("reference_answers")
    points = case.get("expected_points")
    if (
        not isinstance(references, list)
        or not references
        or not all(isinstance(item, str) and item.strip() for item in references)
    ):
        raise ValueError("At least one non-empty reference answer is required")
    if (
        not isinstance(points, list)
        or not points
        or not all(isinstance(item, str) and item.strip() for item in points)
    ):
        raise ValueError("At least one non-empty expected point is required")
    chunks, unsafe_pages = _packet_lookup(packet)
    evidence = case.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError("Evidence must be a list")
    evidence_pages: set[int] = set()
    for item in evidence:
        chunk = chunks.get(item.get("chunk_id"))
        quote = item.get("quote")
        if chunk is None or not isinstance(quote, str) or len(quote) < 12:
            raise ValueError("Evidence must name a packet chunk and a quote of at least 12 chars")
        if quote not in chunk["text"]:
            raise ValueError("Evidence quote is not a literal substring of the named chunk")
        pages = set(range(chunk["page_start"], chunk["page_end"] + 1))
        if pages & unsafe_pages:
            raise ValueError("Question evidence depends on an unsafe or omitted extraction page")
        evidence_pages.update(pages)
        if case_type == "table_numeric" and (
            not chunk["contains_table"] or not re.search(r"\d", quote)
        ):
            raise ValueError("Table/numeric evidence must quote a source-qualified table chunk")
    if expected_answerable and not evidence:
        raise ValueError("Answerable cases require exact chunk-bound evidence")
    if not expected_answerable and evidence:
        raise ValueError("Unanswerable cases cannot carry positive evidence")
    review = case.get("scope_review")
    if not isinstance(review, dict):
        raise ValueError("Source review coverage is required")
    reviewed_chunks = review.get("reviewed_chunk_ids")
    reviewed_pages = review.get("reviewed_pages")
    dependency_pages = review.get("dependency_pages")
    if (
        not isinstance(reviewed_chunks, list)
        or not all(isinstance(item, str) for item in reviewed_chunks)
        or not isinstance(reviewed_pages, list)
        or not all(type(item) is int for item in reviewed_pages)
        or not isinstance(dependency_pages, list)
        or not all(type(item) is int for item in dependency_pages)
    ):
        raise ValueError("Scope review lists are malformed")
    if not set(reviewed_chunks) <= set(chunks):
        raise ValueError("Scope review names a chunk outside the packet")
    if review.get("omitted_content_dependency") is not False:
        raise ValueError("Cases depending on omitted extraction content cannot freeze")
    if (
        not isinstance(review.get("omitted_content_rationale"), str)
        or not review["omitted_content_rationale"].strip()
    ):
        raise ValueError("Omitted-content dependency requires an explicit rationale")
    if expected_answerable:
        if set(dependency_pages) != evidence_pages:
            raise ValueError("Dependency pages must exactly match the cited evidence pages")
    else:
        page_count = packet["extraction"]["page_count"]
        if (
            packet["extraction"]["qualification"] != "complete"
            or packet["extraction"]["extraction_flags"]
        ):
            raise ValueError("Unanswerable labels require pristine complete extraction")
        if set(reviewed_chunks) != set(chunks) or set(reviewed_pages) != set(
            range(1, page_count + 1)
        ):
            raise ValueError("Unanswerable labels require review of every chunk and page")
        if dependency_pages:
            raise ValueError("Unanswerable labels depend on the complete source, not cited pages")


def _load_submissions(directory: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Submission directory is absent: {directory}")
    return [
        (path, _json(path))
        for path in sorted(directory.glob("*.json"))
        if path.is_file() and not path.is_symlink()
    ]


def _git_state(repository: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    status = git("status", "--porcelain=v1").splitlines()
    return {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "clean": not status,
        "status": status,
    }


def _release_identity(release: ReleaseSource) -> dict[str, Any]:
    with connect(release.database) as db:
        papers_row = db.execute("SELECT count(*) FROM papers").fetchone()
        chunks_row = db.execute("SELECT count(*) FROM chunks").fetchone()
        if papers_row is None or chunks_row is None:
            raise ValueError("PostgreSQL corpus counts are unavailable")
        papers = papers_row[0]
        chunks = chunks_row[0]
    return {
        "release_id": release.release_id,
        "manifest_sha256": sha256(release.manifest_path),
        "signature": release.manifest["corpus_signature"],
        "database_schema": release.database.schema,
        "vectors_sha256": release.manifest["files"]["corpus.vectors.npz"]["sha256"],
        "papers": papers,
        "chunks": chunks,
    }


def freeze(
    *,
    packet_root: Path,
    annotations: Path,
    adjudications: Path,
    protocol_settings: Path,
    repository: Path,
    output: Path,
    allow_ai_non_release: bool = False,
) -> dict[str, Any]:
    verify_checksums(packet_root)
    packet_manifest = _json(packet_root / "manifest.json")
    release_record = packet_manifest["release"]
    release = _release_source(Path(release_record["root"]), release_record["release_id"])
    if (
        sha256(release.manifest_path) != release_record["manifest_sha256"]
        or release.manifest != release_record["manifest"]
    ):
        raise ValueError("Verified release identity changed after packet preparation")
    settings = _json(protocol_settings)
    state = _git_state(repository.resolve())
    if not state["clean"]:
        raise RuntimeError("Final freeze requires a clean implementation tree")
    qualification_mode = "ai_rehearsal" if allow_ai_non_release else "human_release"
    release_eligible = not allow_ai_non_release
    required_actor_type = "ai" if allow_ai_non_release else "human"
    packet_by_id = {
        record["packet_id"]: _json(packet_root / record["path"])
        for record in packet_manifest["packets"]
    }
    annotation_rows = _load_submissions(annotations)
    grouped: dict[str, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path, row in annotation_rows:
        packet = packet_by_id.get(row.get("packet_id"))
        if packet is None:
            raise ValueError(f"Annotation names an unknown packet: {path.name}")
        packet_path = packet_root / next(
            item["path"]
            for item in packet_manifest["packets"]
            if item["packet_id"] == row["packet_id"]
        )
        if row.get("packet_sha256") != sha256(packet_path):
            raise ValueError("Annotation packet hash mismatch")
        _time(row.get("completed_at"))
        _actor(row.get("annotator"), "Annotator")
        if row.get("independent_of_other_primary_annotation") is not True:
            raise ValueError("Primary annotation lacks independence attestation")
        _attestation(row.get("attestation", {}))
        validate_case(packet, row.get("case", {}))
        grouped[row["packet_id"]].append((path, row))
    adjudication_submissions = _load_submissions(adjudications)
    adjudication_rows = {
        row.get("packet_id"): (path, row) for path, row in adjudication_submissions
    }
    if len(adjudication_rows) != len(adjudication_submissions):
        raise ValueError("Duplicate adjudication packet ID")
    if set(grouped) != set(packet_by_id) or set(adjudication_rows) != set(packet_by_id):
        raise ValueError("Every packet requires exactly two annotations and one adjudication")
    final_cases = []
    actor_receipts = []
    input_hashes = {
        "packet_checksums": sha256(packet_root / "checksums.json"),
        "protocol_settings": sha256(protocol_settings),
    }
    for packet_id, packet in packet_by_id.items():
        primary = grouped[packet_id]
        if len(primary) != 2:
            raise ValueError("Every packet requires exactly two primary annotations")
        annotators = [_actor(row["annotator"], "Annotator") for _, row in primary]
        annotator_ids = [identity for identity, _actor_type in annotators]
        annotator_types = [actor_type for _identity, actor_type in annotators]
        if len(set(annotator_ids)) != 2:
            raise ValueError("Primary annotators must have distinct identities")
        annotation_hashes = {sha256(path) for path, _ in primary}
        for path, _ in primary:
            input_hashes[f"annotation:{path.name}"] = sha256(path)
        adjudication_path, adjudication = adjudication_rows[packet_id]
        input_hashes[f"adjudication:{adjudication_path.name}"] = sha256(adjudication_path)
        packet_path = packet_root / next(
            item["path"] for item in packet_manifest["packets"] if item["packet_id"] == packet_id
        )
        if (
            adjudication.get("packet_sha256") != sha256(packet_path)
            or set(adjudication.get("annotation_sha256", [])) != annotation_hashes
        ):
            raise ValueError("Adjudication does not bind both exact primary submissions")
        adjudicator_id, adjudicator_type = _actor(adjudication.get("adjudicator"), "Adjudicator")
        if adjudicator_id in annotator_ids:
            raise ValueError("Adjudicator must be distinct from both primary annotators")
        actor_types = [*annotator_types, adjudicator_type]
        if set(actor_types) != {required_actor_type}:
            if allow_ai_non_release:
                raise ValueError("AI rehearsal requires all three actors to have actor_type ai")
            raise ValueError("Production freeze requires all three actors to have actor_type human")
        _time(adjudication.get("completed_at"))
        _attestation(adjudication.get("attestation", {}), adjudication=True)
        if adjudication.get("decision") not in {
            "accept_first",
            "accept_second",
            "resolved",
        }:
            raise ValueError("Invalid adjudication decision")
        if (
            not isinstance(adjudication.get("rationale"), str)
            or not adjudication["rationale"].strip()
        ):
            raise ValueError("Adjudication rationale is required")
        case = adjudication.get("final_case", {})
        validate_case(packet, case)
        question_key = normalize_question(case["question"])
        if question_key in set(packet_manifest["public_exclusions"]["normalized_questions"]):
            raise ValueError("Final question overlaps an existing public cohort")
        evidence = []
        source_evidence = []
        chunks = {chunk["id"]: chunk for chunk in packet["chunks"]}
        for item in case["evidence"]:
            chunk = chunks[item["chunk_id"]]
            value = {
                "paper_id": packet["paper"]["id"],
                "quote": item["quote"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "section": chunk["section"],
            }
            evidence.append(value)
            source_evidence.append(
                {
                    **value,
                    "chunk_id": chunk["id"],
                    "chunk_text_sha256": chunk["source_text_sha256"],
                }
            )
        answerable = case["answerable"]
        actor_records = [
            {"role": "primary_annotator", "id": identity, "actor_type": actor_type}
            for identity, actor_type in annotators
        ] + [
            {
                "role": "adjudicator",
                "id": adjudicator_id,
                "actor_type": adjudicator_type,
            }
        ]
        actor_receipts.append({"packet_id": packet_id, "actors": actor_records})
        final_cases.append(
            {
                "id": f"test-{packet_id}",
                "split": "test",
                "kind": (
                    "numeric"
                    if case["case_type"] == "table_numeric"
                    else "scientific_qa"
                    if answerable
                    else "insufficient"
                ),
                "question": case["question"],
                "paper_ids": [packet["paper"]["id"]] if answerable else [],
                "scope_paper_ids": [packet["paper"]["id"]],
                "evidence": evidence,
                "expected_points": case["expected_points"],
                "answerable": answerable,
                "annotation": {
                    "method": (
                        "two_independent_human_annotations_plus_human_adjudication"
                        if release_eligible
                        else "ai_only_source_bound_rehearsal_with_ai_adjudication"
                    ),
                    "reviewed_by_human": release_eligible,
                },
                "dataset": (
                    "deployed_expert_v1" if release_eligible else "deployed_ai_rehearsal_v1"
                ),
                "original_id": packet_id,
                "original_split": "verified_deployed_release",
                "answers": case["reference_answers"],
                "evidence_groups": [evidence] if answerable else [],
                "provenance": {
                    "source_family": packet["source_family"],
                    "packet_sha256": sha256(packet_path),
                    "annotation_sha256": sorted(annotation_hashes),
                    "adjudication_sha256": sha256(adjudication_path),
                    "annotator_ids": annotator_ids,
                    "adjudicator_id": adjudicator_id,
                    "actors": actor_records,
                    "qualification_mode": qualification_mode,
                    "release_eligible": release_eligible,
                    "identity_verified_by_tool": False,
                    "paper_lens_answers_used": False,
                    "scope_review": case["scope_review"],
                    "source_evidence": source_evidence,
                },
            }
        )
    normalized = [normalize_question(case["question"]) for case in final_cases]
    families = [case["provenance"]["source_family"] for case in final_cases]
    counts = Counter(case["answerable"] for case in final_cases)
    kinds = Counter(case["kind"] for case in final_cases)
    if len(set(normalized)) != len(normalized) or len(set(families)) != len(families):
        raise ValueError("Final cohort has duplicate questions or source families")
    if release_eligible:
        if counts != Counter({True: 60, False: 60}) or kinds["numeric"] < 20:
            raise ValueError(
                "Production freeze requires 60 answerable, including at least 20 table/numeric, "
                "and 60 unanswerable family-disjoint cases"
            )
    elif not final_cases:
        raise ValueError("AI rehearsal requires at least one adjudicated case")
    final_cases = sorted(final_cases, key=lambda case: case["id"])
    cases_digest = _jsonl_sha256(final_cases)
    release_identity = _release_identity(release)
    criteria = settings.get("criteria")
    required_criteria = {
        "negative_false_answers_max",
        "negative_false_answer_upper_max",
        "supported_positive_count_min",
        "positive_supported_coverage_min",
        "positive_supported_coverage_lower_min",
        "judge_supported_complete_precision_min",
        "judge_supported_complete_precision_lower_min",
        "source_completeness_min",
        "cited_evidence_recall_min",
        "error_rate_max",
        "actual_calls_per_case_max",
        "p95_seconds_max",
    }
    if not isinstance(criteria, dict) or set(criteria) != required_criteria:
        raise ValueError("Protocol settings must explicitly provide every qualification criterion")
    for field in ("pipeline", "mode", "model", "review_model"):
        expected = getattr(SHIPPED_DEFAULTS, field)
        if settings.get(field, expected) != expected:
            raise ValueError(f"Protocol setting {field} must match the shipped default")
    case_ids = [case["id"] for case in final_cases]
    candidate_config = {
        "task": "independent_human_generation",
        "split": "test",
        **SHIPPED_DEFAULTS.protocol_material_settings(),
        "case_ids": case_ids,
        "count_limit": None,
    }
    frozen_utc = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    protocol = {
        "version": 1,
        "split": "test",
        "cohort": "main",
        "qualification_mode": qualification_mode,
        "release_eligible": release_eligible,
        "frozen_utc": frozen_utc,
        "implementation_commit": state["commit"],
        "cases_sha256": cases_digest,
        "case_ids": case_ids,
        "corpus": release_identity,
        "sources": source_hashes(),
        "candidate_config": candidate_config,
        "judge_model": settings["judge_model"],
        "confidence": settings["confidence"],
        "criteria": criteria,
    }
    if protocol["judge_model"].casefold() in {
        SHIPPED_DEFAULTS.model.casefold(),
        SHIPPED_DEFAULTS.review_model.casefold(),
        "auto",
        "fusion",
        "",
    }:
        raise ValueError("Judge model must differ from generation and runtime review models")
    from .qualification import Protocol, production_parity

    validated_protocol = Protocol.model_validate(protocol)
    if not production_parity(validated_protocol)["matches"]:
        raise ValueError("Generated protocol does not match shipped candidate defaults")
    manifest = {
        "version": 1,
        "phase": (
            "frozen_deployed_expert_cohort" if release_eligible else "frozen_deployed_ai_rehearsal"
        ),
        "created_at": frozen_utc,
        "qualification_mode": qualification_mode,
        "release_eligible": release_eligible,
        "files": {"cases.jsonl": cases_digest},
        "verified_deployed_release": {
            **release_identity,
            "manifest": release.manifest,
        },
        "counts": {
            "answerable": counts[True],
            "unanswerable": counts[False],
            "table_numeric": kinds["numeric"],
        },
        "family_disjoint": True,
        "public_family_overlap": 0,
        "public_question_overlap": 0,
        "input_sha256": input_hashes,
        "repository": state,
        "provenance_limitations": [
            "The tool validates distinct supplied identity strings and actor types but does "
            "not authenticate actors.",
            (
                "Human review and expertise are submission claims; no expert sign-off "
                "is fabricated."
                if release_eligible
                else "All annotation and adjudication actors are explicitly AI; this artifact "
                "is rehearsal-only and cannot support a release claim."
            ),
            "Labels were source-authored and adjudicated before any candidate answer run.",
        ],
    }
    receipt = {
        "version": 1,
        "created_at": frozen_utc,
        "qualification_mode": qualification_mode,
        "release_eligible": release_eligible,
        "actor_type": required_actor_type,
        "cases": len(final_cases),
        "actors": actor_receipts,
        "input_sha256": input_hashes,
        "provenance": (
            "Human actor identities are supplied claims and are not authenticated by the tool."
            if release_eligible
            else "AI-only annotation/adjudication rehearsal; no human expert review occurred."
        ),
    }
    output = _exclusive_directory(output)
    cases_path = output / "cases.jsonl"
    _write_jsonl(cases_path, final_cases)
    if sha256(cases_path) != cases_digest:
        raise RuntimeError("Written cohort hash differs from the prevalidated protocol")
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    protocol_path = output / "protocol.json"
    _write_json(protocol_path, protocol)
    receipt_path = output / "receipt.json"
    _write_json(receipt_path, receipt)
    _write_json(
        output / "checksums.json",
        _checksums(output, [cases_path, manifest_path, protocol_path, receipt_path]),
    )
    return manifest


def _counts(args: argparse.Namespace) -> dict[str, int]:
    return {
        "answerable": args.answerable,
        "table_numeric": args.table_numeric,
        "unanswerable": args.unanswerable,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--releases", type=Path, required=True)
    prepare_parser.add_argument("--release-id")
    prepare_parser.add_argument("--public-root", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--seed", required=True)
    prepare_parser.add_argument("--answerable", type=int, default=40)
    prepare_parser.add_argument("--table-numeric", type=int, default=20)
    prepare_parser.add_argument("--unanswerable", type=int, default=60)
    freeze_parser = commands.add_parser("freeze")
    freeze_parser.add_argument("--packet", type=Path, required=True)
    freeze_parser.add_argument("--annotations", type=Path, required=True)
    freeze_parser.add_argument("--adjudications", type=Path, required=True)
    freeze_parser.add_argument("--protocol-settings", type=Path, required=True)
    freeze_parser.add_argument("--repository", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    freeze_parser.add_argument("--allow-ai-non-release", action="store_true")
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        manifest = prepare(
            release=_release_source(args.releases, args.release_id),
            public_root=args.public_root,
            output=args.output,
            seed=args.seed,
            counts=_counts(args),
        )
        result = {
            "status": "candidate_packet_created",
            "output": str(args.output.resolve()),
            "counts": manifest["counts"],
            "release_id": manifest["release"]["release_id"],
            "packets": manifest["packets"],
            "human_action_remaining": manifest["human_action_remaining"],
        }
    elif args.command == "freeze":
        manifest = freeze(
            packet_root=args.packet,
            annotations=args.annotations,
            adjudications=args.adjudications,
            protocol_settings=args.protocol_settings,
            repository=args.repository,
            output=args.output,
            allow_ai_non_release=args.allow_ai_non_release,
        )
        result = {
            "status": "cohort_frozen",
            "output": str(args.output.resolve()),
            "counts": manifest["counts"],
            "release_id": manifest["verified_deployed_release"]["release_id"],
            "qualification_mode": manifest["qualification_mode"],
            "release_eligible": manifest["release_eligible"],
        }
    else:
        result = (
            verify_frozen_artifact(args.artifact)
            if all(
                (args.artifact / name).is_file()
                for name in ("cases.jsonl", "protocol.json", "receipt.json")
            )
            else {
                "status": "verified",
                "artifact": str(args.artifact.resolve()),
                "files": len(verify_checksums(args.artifact)["files"]),
            }
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
