"""Paired live evaluation against frozen human labels; never pass labels to inference."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

from .answering import AnswerService
from .benchmarks import human_retrieval_metrics, load_human_cases, sha256
from .context import evidence_limit
from .defaults import SHIPPED_DEFAULTS
from .evaluation import (
    CASE_QUALITY_CATEGORIES,
    RunWriter,
    aggregate,
    case_quality_accounting,
    error_record,
    generation_metrics,
    percentile,
    provenance,
    source_hashes,
)
from .grounding import is_review_failed
from .inference import InferenceRequest, provider_from_settings
from .models import Chunk, Paper
from .retrieval import (
    DatabaseTarget,
    RetrievalIndex,
    connect,
    corpus_signature,
    database_target,
    initialize,
    lexical_text,
    snapshot_path,
)


def answer_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.casefold())
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer_score(prediction: str, references: list[str]) -> dict[str, float]:
    predicted = answer_tokens(prediction)
    scores = []
    for reference in references:
        expected = answer_tokens(reference)
        same = sum((Counter(predicted) & Counter(expected)).values())
        precision = same / len(predicted) if predicted else float(not expected)
        recall = same / len(expected) if expected else float(not predicted)
        scores.append(
            {
                "answer_exact_match": float(predicted == expected),
                "answer_token_precision": precision,
                "answer_token_recall": recall,
                "answer_token_f1": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0,
            }
        )
    return max(scores, key=lambda score: score["answer_token_f1"])


def export_corpus(database: str | Path | DatabaseTarget, output: Path) -> dict:
    with connect(database) as db, output.open("x", encoding="utf-8") as stream:
        papers = [
            Paper.model_validate_json(row[0])
            for row in db.execute("SELECT payload FROM papers ORDER BY id")
        ]
        count = 0
        for paper in papers:
            chunks = [
                Chunk.model_validate_json(row[0]).model_dump(mode="json")
                for row in db.execute(
                    "SELECT payload FROM chunks WHERE paper_id=? ORDER BY id", (paper.id,)
                )
            ]
            count += len(chunks)
            stream.write(json.dumps({"paper": paper.model_dump(), "chunks": chunks}) + "\n")
    return {"papers": len(papers), "chunks": count, "sha256": sha256(output)}


def import_corpus(source: Path, database: str | Path | DatabaseTarget) -> None:
    target = database_target(database)
    with psycopg.connect(target.dsn) as connection:
        exists = connection.execute(
            "SELECT EXISTS(SELECT 1 FROM information_schema.schemata WHERE schema_name=%s)",
            (target.schema,),
        ).fetchone()
    if exists is None or exists[0]:
        raise FileExistsError("Import requires a new benchmark database")
    initialize(target)
    with connect(target) as db:
        for line in source.read_text("utf-8").splitlines():
            item = json.loads(line)
            paper = Paper.model_validate(item["paper"])
            db.execute(
                "INSERT INTO papers(id,payload) VALUES (?,?)", (paper.id, paper.model_dump_json())
            )
            for value in item["chunks"]:
                chunk = Chunk.model_validate(value)
                if chunk.paper_id != paper.id:
                    raise ValueError("Benchmark chunk belongs to a different source")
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


def _verify_deployed_frozen_artifact(cases: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    root = cases.resolve().parent
    cases_digest = sha256(cases)
    if manifest.get("files", {}).get(cases.name) != cases_digest:
        raise ValueError("Frozen deployed cases differ from manifest.json")
    checksums_path = root / "checksums.json"
    protocol_path = root / "protocol.json"
    receipt_path = root / "receipt.json"
    if not checksums_path.is_file() or checksums_path.is_symlink():
        raise ValueError("Frozen deployed cohort checksums are absent or symlinked")
    checksums = json.loads(checksums_path.read_text("utf-8"))
    expected = checksums.get("files")
    if not isinstance(expected, dict):
        raise ValueError("Frozen deployed cohort checksums are malformed")
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != checksums_path.name
    }
    if actual != set(expected) or actual != {
        cases.name,
        "manifest.json",
        protocol_path.name,
        receipt_path.name,
    }:
        raise ValueError("Frozen deployed cohort file set differs from checksums")
    for relative, record in expected.items():
        path = root / Path(relative)
        if (
            path.is_symlink()
            or not isinstance(record, dict)
            or sha256(path) != record.get("sha256")
            or path.stat().st_size != record.get("bytes")
        ):
            raise ValueError(f"Frozen deployed cohort checksum mismatch: {relative}")
    protocol = json.loads(protocol_path.read_text("utf-8"))
    receipt = json.loads(receipt_path.read_text("utf-8"))
    if protocol.get("cases_sha256") != cases_digest:
        raise ValueError("Frozen deployed protocol does not bind cases.jsonl")
    qualification_mode = manifest.get("qualification_mode", "human_release")
    release_eligible = manifest.get("release_eligible", True)
    if (
        qualification_mode not in {"human_release", "ai_rehearsal"}
        or type(release_eligible) is not bool
        or release_eligible != (qualification_mode == "human_release")
        or protocol.get("qualification_mode", "human_release") != qualification_mode
        or protocol.get("release_eligible", True) is not release_eligible
        or receipt.get("qualification_mode") != qualification_mode
        or receipt.get("release_eligible") is not release_eligible
        or receipt.get("actor_type") != ("human" if qualification_mode == "human_release" else "ai")
    ):
        raise ValueError("Frozen deployed qualification provenance is inconsistent")
    return protocol


def _bind_deployed_protocol(cases: Path, supplied: Path | None) -> Path:
    root = cases.resolve().parent
    adjacent = root / "protocol.json"
    expected = json.loads((root / "checksums.json").read_text("utf-8"))["files"][adjacent.name][
        "sha256"
    ]
    if adjacent.is_symlink() or sha256(adjacent) != expected:
        raise ValueError("Adjacent deployed protocol differs from frozen checksums")
    if supplied is not None and (
        supplied.is_symlink()
        or supplied.resolve() != adjacent.resolve()
        or sha256(supplied) != expected
    ):
        raise ValueError("Deployed evaluation must use the checksum-bound adjacent frozen protocol")
    return adjacent


def verify_benchmark_corpus(database: str | Path | DatabaseTarget, cases: Path) -> dict:
    manifest = json.loads(cases.with_name("manifest.json").read_text("utf-8"))
    if deployed := manifest.get("verified_deployed_release"):
        protocol = _verify_deployed_frozen_artifact(cases, manifest)
        frozen_cases = load_human_cases(cases, "test")
        case_ids = [case.id for case in frozen_cases]
        if (
            protocol.get("case_ids") != case_ids
            or protocol.get("candidate_config", {}).get("case_ids") != case_ids
        ):
            raise ValueError("Frozen deployed protocol case IDs differ from cases.jsonl")
        target = database_target(database)
        release_manifest = target.vectors.with_name("manifest.json")
        vectors = snapshot_path(target)
        expected_files = deployed["manifest"]["files"]
        if (
            not release_manifest.is_file()
            or sha256(release_manifest) != deployed["manifest_sha256"]
            or json.loads(release_manifest.read_text("utf-8")) != deployed["manifest"]
            or target.schema != deployed["manifest"]["database"]["schema"]
            or not vectors.is_file()
            or sha256(vectors) != expected_files["corpus.vectors.npz"]["sha256"]
        ):
            raise ValueError("Database differs from the frozen verified deployed release")
        with connect(database) as db:
            paper_row = db.execute("SELECT count(*) FROM papers").fetchone()
            chunk_row = db.execute("SELECT count(*) FROM chunks").fetchone()
            if paper_row is None or chunk_row is None:
                raise ValueError("PostgreSQL corpus counts are unavailable")
            paper_count = paper_row[0]
            chunk_count = chunk_row[0]
            chunks = {
                key: Chunk.model_validate_json(payload)
                for key, payload in db.execute("SELECT id,payload FROM chunks")
            }

        def page_span_matches(chunk: Chunk, evidence: Any) -> bool:
            if evidence.page_start is None:
                return True
            if evidence.page_end is None or chunk.page_start is None or chunk.page_end is None:
                return False
            return (
                chunk.page_start <= evidence.page_start <= evidence.page_end
                and chunk.page_start <= evidence.page_end <= chunk.page_end
            )

        for case in frozen_cases:
            for paper_id in case.scope_paper_ids or []:
                if not any(chunk.paper_id == paper_id for chunk in chunks.values()):
                    raise ValueError("Frozen case scope is absent from the deployed release")
            source_evidence = case.provenance.get("source_evidence", [])
            if case.answerable and len(source_evidence) != len(case.evidence):
                raise ValueError("Frozen deployed evidence lacks exact chunk provenance")
            for item in source_evidence:
                chunk = chunks.get(item.get("chunk_id"))
                if (
                    chunk is None
                    or chunk.paper_id != item.get("paper_id")
                    or item.get("quote") not in chunk.text
                    or hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
                    != item.get("chunk_text_sha256")
                    or chunk.page_start != item.get("page_start")
                    or chunk.page_end != item.get("page_end")
                ):
                    raise ValueError("Frozen chunk-bound evidence differs from the release")
            for evidence in case.evidence:
                if not any(
                    chunk.paper_id == evidence.paper_id
                    and evidence.quote in chunk.text
                    and page_span_matches(chunk, evidence)
                    for chunk in chunks.values()
                ):
                    raise ValueError("Frozen evidence is not source-bound in the deployed release")
        identity = {
            key: deployed[key]
            for key in (
                "release_id",
                "manifest_sha256",
                "signature",
                "database_schema",
                "vectors_sha256",
                "papers",
                "chunks",
            )
        }
        if (
            paper_count != identity["papers"]
            or chunk_count != identity["chunks"]
            or deployed["manifest"]["corpus_signature"] != identity["signature"]
            or protocol.get("corpus") != identity
        ):
            raise ValueError("Frozen deployed release or protocol corpus identity differs")
        return identity
    source = cases.with_name("corpus.jsonl")
    digest = sha256(source)
    expected_digest = manifest["files"].get("corpus.jsonl")
    if expected_digest is None:
        expected_digest = json.loads(cases.with_name("corpus-manifest.json").read_text("utf-8"))[
            "sha256"
        ]
    if digest != expected_digest:
        raise ValueError("Benchmark corpus export differs from its frozen manifest")
    papers, chunks = {}, {}
    for line in source.read_text("utf-8").splitlines():
        item = json.loads(line)
        paper = Paper.model_validate(item["paper"])
        papers[paper.id] = paper
        for value in item["chunks"]:
            chunk = Chunk.model_validate(value)
            chunks[chunk.id] = chunk
    with connect(database) as db:
        actual_papers = {
            key: Paper.model_validate_json(value)
            for key, value in db.execute("SELECT id,payload FROM papers")
        }
        actual_chunks = {
            key: Chunk.model_validate_json(value)
            for key, value in db.execute("SELECT id,payload FROM chunks")
        }
        fts = [
            tuple(row)
            for row in db.execute("SELECT id,title,section,text FROM chunks_fts ORDER BY id")
        ]
    expected_fts = sorted(
        (chunk.id, chunk.title, chunk.section, chunk.text) for chunk in chunks.values()
    )
    if papers != actual_papers or chunks != actual_chunks or fts != expected_fts:
        raise ValueError("Benchmark database or FTS index differs from its frozen corpus export")
    return {
        "export_sha256": digest,
        "signature": corpus_signature([chunks[key] for key in sorted(chunks)]),
        "vectors_sha256": sha256(snapshot_path(database))
        if snapshot_path(database).exists()
        else None,
        "papers": len(papers),
        "chunks": len(chunks),
    }


def binomial_upper_bound(successes: int, trials: int, confidence: float = 0.95) -> float | None:
    """One-sided exact Clopper-Pearson bound; cases, not provider variance."""
    if (
        type(successes) is not int
        or type(trials) is not int
        or not 0 <= successes <= trials
        or not math.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("Expected integer counts and a confidence strictly between zero and one")
    if trials == 0:
        return None
    if successes == trials:
        return 1.0
    alpha = 1 - confidence
    if successes == 0:
        return 1 - alpha ** (1 / trials)
    coefficients = [
        math.lgamma(trials + 1) - math.lgamma(k + 1) - math.lgamma(trials - k + 1)
        for k in range(successes + 1)
    ]
    lower, upper = successes / trials, 1.0
    for _ in range(64):
        probability = (lower + upper) / 2
        if probability == 1:
            break
        cumulative = sum(
            math.exp(
                coefficient + k * math.log(probability) + (trials - k) * math.log1p(-probability)
            )
            for k, coefficient in enumerate(coefficients)
        )
        if cumulative > alpha:
            lower = probability
        else:
            upper = probability
    return upper


def selective_answering(rows: list[dict]) -> dict:
    positives = [row for row in rows if row["metrics"].get("answerable") is True]
    negatives = [row for row in rows if row["metrics"].get("answerable") is False]

    def failed(row: dict) -> bool:
        return row["error"] is not None or is_review_failed(
            (row.get("result") or {}).get("receipt", {}).get("review")
        )

    def status(row: dict) -> str | None:
        return row["result"]["answer"]["status"] if not failed(row) else None

    answered_positive = [row for row in positives if status(row) == "answered"]
    missed_positive_upper = binomial_upper_bound(
        len(positives) - len(answered_positive), len(positives)
    )
    false_answers = sum(status(row) == "answered" or failed(row) for row in negatives)
    correct_abstentions = sum(status(row) == "insufficient_evidence" for row in negatives)

    def fraction(numerator: int | float, denominator: int) -> dict:
        return {
            "numerator": numerator,
            "denominator": denominator,
            "value": numerator / denominator if denominator else None,
        }

    return {
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "unclassified_cases": len(rows) - len(positives) - len(negatives),
        "false_answer_rate": {
            **fraction(false_answers, len(negatives)),
            "one_sided_95_exact_upper": binomial_upper_bound(false_answers, len(negatives)),
        },
        "correct_abstention_rate": fraction(correct_abstentions, len(negatives)),
        "positive_answer_coverage": {
            **fraction(len(answered_positive), len(positives)),
            "one_sided_95_exact_lower": 1 - missed_positive_upper
            if missed_positive_upper is not None
            else None,
        },
        "positive_reference_f1_all_attempts": fraction(
            sum(row["metrics"].get("answer_token_f1", 0) for row in positives if not failed(row)),
            len(positives),
        ),
        "answered_positive_reference_f1": fraction(
            sum(row["metrics"].get("answer_token_f1", 0) for row in answered_positive),
            len(answered_positive),
        ),
        "failed_positive_cases": sum(failed(row) for row in positives),
        "failed_negative_cases": sum(failed(row) for row in negatives),
        "interpretation": "Human-label agreement and lexical reference overlap, not expert "
        "semantic correctness. Failed requests count as adverse negative outcomes, missed "
        "positive answers, and zero reference F1; never as correct abstentions. The binomial "
        "bound assumes independent representative cases; public source-family sampling does "
        "not establish a deployment-wide error rate.",
    }


def classify_quality_case(row: dict) -> str:
    review = (row.get("result") or {}).get("receipt", {}).get("review")
    answerable = row.get("metrics", {}).get("answerable")
    if (
        row.get("error") is not None
        or (isinstance(review, dict) and review.get("decision") == "review_failed")
        or (answerable is False and is_review_failed(review))
    ):
        return "execution_or_judge_failure"
    answer_status = (row.get("result") or {}).get("answer", {}).get("status")
    if type(answerable) is not bool or answer_status not in {
        "answered",
        "insufficient_evidence",
    }:
        return "unclassified_from_frozen_artifacts"
    if (answerable and answer_status != "answered") or (
        not answerable and answer_status == "answered"
    ):
        return "false_answer_or_over_abstention"
    if not answerable:
        return "passed_correct_abstention"

    metrics = row.get("metrics", {})
    completeness = [
        value
        for name, value in metrics.items()
        if name.startswith(("all_evidence_coverage_at_", "all_required_sources_at_"))
        and type(value) in (int, float)
        and math.isfinite(value)
    ]
    if not completeness:
        return "unclassified_from_frozen_artifacts"
    if any(value not in (0, 1) for value in completeness):
        return "unclassified_from_frozen_artifacts"
    if any(value < 1 for value in completeness):
        return "missed_or_incomplete_required_evidence"

    verdicts = (
        row.get("supported_complete"),
        metrics.get("supported_complete"),
        (row.get("judgment") or {}).get("supported_complete"),
    )
    supported_complete = next((value for value in verdicts if type(value) is bool), None)
    if supported_complete is True:
        return "passed_supported_complete"
    semantic_failures = (
        metrics.get("unsupported_claims"),
        metrics.get("incomplete_claims"),
        (row.get("judgment") or {}).get("unsupported_claims"),
        (row.get("judgment") or {}).get("incomplete_claims"),
    )
    if any(type(value) is int and value > 0 for value in semantic_failures):
        return "unsupported_or_incomplete_claims"
    return "unclassified_from_frozen_artifacts"


def _read_frozen_rows(path: Path) -> list[dict]:
    rows = []
    seen = set()
    for line_number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict) or not isinstance(value.get("case_id"), str):
            raise ValueError(f"Invalid frozen row at line {line_number}")
        if value["case_id"] in seen:
            raise ValueError(f"Duplicate frozen case ID {value['case_id']}")
        seen.add(value["case_id"])
        rows.append(value)
    if not rows:
        raise ValueError("Frozen results contain no case rows")
    return rows


def account_frozen_results(path: Path) -> dict:
    rows = _read_frozen_rows(path)
    cases = [
        {"case_id": row["case_id"], "quality_category": classify_quality_case(row)} for row in rows
    ]
    accounting = case_quality_accounting([item["quality_category"] for item in cases])
    return {
        "artifact": str(path),
        "artifact_type": "case_rows",
        "case_quality_accounting": accounting,
        "cases": cases,
        "available_artifacts_sufficient_for_all_failed_cases": accounting["category_counts"][
            "unclassified_from_frozen_artifacts"
        ]
        == 0,
    }


def _exact_aggregate_count(value: float, total: int, name: str) -> int:
    count = value * total
    rounded = round(count)
    if not math.isclose(count, rounded, abs_tol=1e-9):
        raise ValueError(f"{name} does not resolve to an integer case count")
    return rounded


def account_frozen_qualification(path: Path, cases_paths: list[Path]) -> dict:
    value = json.loads(path.read_text("utf-8"))
    qualifications = value.get("pair_qualifications") if isinstance(value, dict) else None
    if not isinstance(qualifications, list) or not qualifications:
        raise ValueError("Qualification artifact has no pair qualifications")
    frozen_cases = {sha256(case_path): case_path for case_path in cases_paths}
    reports = []
    for qualification in qualifications:
        cases_path = frozen_cases.get(qualification.get("cases_sha256"))
        if cases_path is None:
            raise ValueError(f"Missing frozen cases for {qualification.get('cohort', 'unknown')}")
        cases = load_human_cases(cases_path, "test")
        total = qualification["cases"]
        if len(cases) != total or not all(case.answerable for case in cases):
            raise ValueError("Pair qualification requires the matching all-answerable cases")
        supported = qualification["supported_complete"]
        errors = _exact_aggregate_count(qualification["error_rate"], total, "error_rate")
        precision = qualification["judge_supported_complete_precision"]
        if supported and precision:
            answered = round(supported / precision)
            if not math.isclose(supported / precision, answered, abs_tol=1e-9):
                raise ValueError("Judge precision does not resolve to an integer answered count")
        else:
            answered = None
        counts = dict.fromkeys(CASE_QUALITY_CATEGORIES, 0)
        counts["execution_or_judge_failure"] = errors
        counts["passed_supported_complete"] = supported
        if errors == 0 and answered is not None:
            counts["false_answer_or_over_abstention"] = total - answered
            counts["unclassified_from_frozen_artifacts"] = answered - supported
        else:
            counts["unclassified_from_frozen_artifacts"] = total - supported - errors
        accounting = case_quality_accounting(
            [category for category, count in counts.items() for _ in range(count)]
        )
        source_incomplete = _exact_aggregate_count(
            1 - qualification["source_completeness"], total, "source_completeness"
        )
        reports.append(
            {
                "cohort": qualification["cohort"],
                "cases_artifact": str(cases_path),
                "case_quality_accounting": accounting,
                "aggregate_signals": {
                    "answered_cases": answered,
                    "answered_not_supported_complete": (
                        answered - supported if answered is not None else None
                    ),
                    "source_incomplete_cases": source_incomplete,
                },
                "available_artifacts_sufficient_for_all_failed_cases": accounting[
                    "category_counts"
                ]["unclassified_from_frozen_artifacts"]
                == 0,
            }
        )
    return {
        "artifact": str(path),
        "artifact_type": "aggregate_qualification",
        "qualifications": reports,
    }


def account_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Account for frozen quality artifacts")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--results", type=Path)
    inputs.add_argument("--qualification", type=Path)
    parser.add_argument("--cases", type=Path, action="append", default=[])
    options = parser.parse_args(argv)
    if options.results:
        if options.cases:
            parser.error("--cases is only valid with --qualification")
        report = account_frozen_results(options.results)
    else:
        if not options.cases:
            parser.error("--qualification requires one or more --cases files")
        report = account_frozen_qualification(options.qualification, options.cases)
    print(json.dumps(report, indent=2))
    return 0


def summarize(rows: list[dict]) -> dict:
    def review_failed(row: dict) -> bool:
        return is_review_failed((row.get("result") or {}).get("receipt", {}).get("review"))

    valid = [row for row in rows if row["error"] is None and not review_failed(row)]
    metrics: dict[str, Any] = {}
    for name in sorted({key for row in valid for key in row["metrics"]}):
        values = [row["metrics"].get(name) for row in valid]
        numbers = [
            float(value)
            for value in values
            if isinstance(value, (int, float)) and math.isfinite(value)
        ]
        if numbers:
            metrics[name] = {
                "sum": sum(numbers),
                "count": len(numbers),
                "mean": sum(numbers) / len(numbers),
            }
    attempts = [call for row in rows for call in row.get("calls", [])]
    receipts = [
        call.get("receipt") or (call.get("error") or {}).get("receipt", {}) for call in attempts
    ]
    counts = [receipt.get("inference_calls_observed") for receipt in receipts]
    return {
        "attempted": len(rows),
        "completed": len(valid),
        "errors": len(rows) - len(valid),
        "answered": sum(row["result"]["answer"]["status"] == "answered" for row in valid),
        "abstained": sum(
            row["result"]["answer"]["status"] == "insufficient_evidence" for row in valid
        ),
        "selective_answering": selective_answering(rows),
        "case_quality_accounting": case_quality_accounting(
            [classify_quality_case(row) for row in rows]
        ),
        "metrics_completed_only": metrics,
        "metrics_all_attempts": aggregate(rows),
        "answer_f1_all_attempts_errors_zero": sum(
            row["metrics"].get("answer_token_f1", 0)
            for row in rows
            if row["error"] is None and not review_failed(row)
        )
        / len(rows)
        if rows
        else None,
        "latency_seconds": {
            "p50": percentile([row["elapsed_seconds"] for row in rows], 0.5),
            "p95": percentile([row["elapsed_seconds"] for row in rows], 0.95),
        },
        "provider_generate_attempts": len(attempts),
        "inference_calls_known_sum": sum(
            value for value in counts if type(value) is int and value > 0
        ),
        "inference_count_unknown_attempts": sum(
            (type(value) is not int or value <= 0) and receipt.get("dispatched") is not False
            for value, receipt in zip(counts, receipts, strict=True)
        ),
        "error_codes": dict(
            Counter(
                (
                    row["error"].get("code") or row["error"].get("type", "unknown")
                    if row["error"] is not None
                    else row["result"]["receipt"]["review"].get("error_code", "invalid_review")
                )
                for row in rows
                if row["error"] is not None or review_failed(row)
            )
        ),
        "review_failed": sum(review_failed(row) for row in rows),
        "generation_skipped": dict(
            Counter(
                reason
                for row in valid
                if (reason := row.get("result", {}).get("receipt", {}).get("generation_skipped"))
            )
        ),
    }


class RecordedProvider:
    def __init__(self, provider: Any, stream: Any):
        self.provider, self.stream = provider, stream
        self.calls: list[dict] = []
        self.case_id = ""

    async def generate(self, request: InferenceRequest) -> Any:
        started = time.perf_counter()
        observation: dict[str, Any] = {
            "case_id": self.case_id,
            "request_sha256": hashlib.sha256(
                (request.model + request.system + request.user).encode()
            ).hexdigest(),
            "requested_model": request.model,
            "error": None,
        }
        try:
            result = await self.provider.generate(request)
            observation.update({"parsed": result.parsed, "receipt": result.receipt})
            return result
        except Exception as error:
            observation["error"] = error_record(error)
            observation["rejected_response_text"] = getattr(error, "response_text", None)
            raise
        finally:
            observation["elapsed_seconds"] = time.perf_counter() - started
            self.calls.append(observation)
            self.stream.write(json.dumps(observation, allow_nan=False) + "\n")
            self.stream.flush()


async def run(
    *,
    database: Path,
    cases_path: Path,
    output: Path,
    pipeline: str,
    split: str,
    model: str,
    enable_live: bool,
    mode: str = SHIPPED_DEFAULTS.mode,
    review_model: str | None = SHIPPED_DEFAULTS.review_model,
    count: int | None = None,
    protocol_path: Path | None = None,
) -> dict:
    if not enable_live or model.casefold() in {"auto", "fusion", ""}:
        raise ValueError("Live quality evaluation requires --enable-live and an explicit model")
    if pipeline not in {"flat", "adaptive"} or (count is not None and count < 1):
        raise ValueError("Invalid quality evaluation configuration")
    cases = load_human_cases(cases_path, split)
    if count is not None:
        cases = cases[:count]
    corpus = verify_benchmark_corpus(database, cases_path)
    frozen_manifest = json.loads(cases_path.with_name("manifest.json").read_text("utf-8"))
    deployed_receipt = None
    if frozen_manifest.get("verified_deployed_release"):
        protocol_path = _bind_deployed_protocol(cases_path, protocol_path)
        deployed_receipt = json.loads(cases_path.with_name("receipt.json").read_text("utf-8"))
    metadata = provenance(
        database,
        cases_path,
        {
            "task": "independent_human_generation",
            "split": split,
            **SHIPPED_DEFAULTS.protocol_material_settings(),
            "pipeline": pipeline,
            "mode": mode,
            "model": model,
            "review_model": review_model or model,
            "case_ids": [case.id for case in cases],
            "count_limit": count,
        },
    )
    metadata["sources"] = source_hashes()
    metadata["protocol_sha256"] = sha256(protocol_path) if protocol_path else None
    metadata["corpus"] = corpus
    if deployed_receipt is not None:
        metadata["qualification_mode"] = deployed_receipt["qualification_mode"]
        metadata["release_eligible"] = deployed_receipt["release_eligible"]
        metadata["annotation_receipt_sha256"] = sha256(cases_path.with_name("receipt.json"))
    writer, rows = RunWriter(output, metadata), []
    index, owned = RetrievalIndex(database), provider_from_settings()
    with (output / "calls.jsonl").open("x", encoding="utf-8") as call_stream:
        recorded = RecordedProvider(owned, call_stream)
        service = AnswerService(
            index, recorded, model=model, mode=mode, pipeline=pipeline, review_model=review_model
        )
        try:
            for case in cases:
                limit = evidence_limit(case.scope_paper_ids)
                recorded.case_id, recorded.calls = case.id, []
                started = time.perf_counter()
                row: dict[str, Any] = {
                    "case_id": case.id,
                    "dataset": case.dataset,
                    "kind": case.kind,
                    "task": "generation",
                    "retrieval_limit": limit,
                    "pipeline": pipeline,
                    "metrics": {
                        **human_retrieval_metrics(case, [], limit=limit),
                        "answerable": case.answerable,
                        "cited_human_evidence_recall": 0.0 if case.answerable else None,
                    },
                    "error": None,
                }
                try:
                    result = await service.answer(case.question, paper_ids=case.scope_paper_ids)
                    row["result"] = result.model_dump(mode="json")
                    row["metrics"] = {
                        **human_retrieval_metrics(case, result.sources, limit=limit),
                        **generation_metrics(case, result, index),
                        **answer_score(
                            result.answer.short_answer
                            or " ".join(claim.text for claim in result.answer.claims)
                            or "unanswerable",
                            case.answers,
                        ),
                    }
                    cited = {value for claim in result.answer.claims for value in claim.citations}
                    cited_metrics = human_retrieval_metrics(
                        case,
                        [hit for hit in result.sources if hit.chunk.id in cited],
                        limit=limit,
                    )
                    row["metrics"]["cited_human_evidence_recall"] = cited_metrics[
                        f"evidence_recall_at_{limit}"
                    ]
                except Exception as error:
                    row["error"] = error_record(error)
                row["elapsed_seconds"] = time.perf_counter() - started
                row["calls"] = [
                    {key: value for key, value in call.items() if key != "parsed"}
                    for call in recorded.calls
                ]
                row["quality_category"] = classify_quality_case(row)
                writer.append(row)
                rows.append(row)
        finally:
            try:
                await owned.close()
            finally:
                index.close()
                writer.stream.close()
    summary = {
        "overall": summarize(rows),
        "by_dataset": {
            name: summarize([row for row in rows if row["dataset"] == name])
            for name in sorted({row["dataset"] for row in rows})
        },
        "by_kind": {
            name: summarize([row for row in rows if row["kind"] == name])
            for name in sorted({row["kind"] for row in rows})
        },
        "metadata": metadata,
        "caveat": (
            "This is an AI-only deployed-corpus rehearsal with no human expert review and "
            "is never release-eligible. "
            if any(case.dataset == "deployed_ai_rehearsal_v1" for case in cases)
            else "The deployed_expert_v1 workflow records source-only annotation and independent "
            "adjudication claims, but local identity strings are not authenticated. "
            if any(case.dataset == "deployed_expert_v1" for case in cases)
            else "Public human labels, not new expert review. Programmatically paired QASPER "
            "tasks are separately labeled human-derived, not human-authored. "
        )
        + "Token F1 is lexical, not semantic correctness. QASPER is scoped scientific QA; "
        "HotpotQA is a pooled Wikipedia multi-hop diagnostic, not its official leaderboard "
        "setting.",
    }
    writer.write_json("summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "account":
        return account_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    parser.add_argument("--cases", type=Path, default=Path("eval/human-v1/cases.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--pipeline", choices=("flat", "adaptive"), default=SHIPPED_DEFAULTS.pipeline
    )
    parser.add_argument(
        "--mode",
        choices=("lexical", "bm25", "dense", "hybrid", "rerank"),
        default=SHIPPED_DEFAULTS.mode,
    )
    parser.add_argument("--model", default=SHIPPED_DEFAULTS.model)
    parser.add_argument("--review-model", default=SHIPPED_DEFAULTS.review_model)
    parser.add_argument("--count", type=int)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--enable-live", action="store_true")
    options = vars(parser.parse_args(argv))
    options["cases_path"] = options.pop("cases")
    options["protocol_path"] = options.pop("protocol")
    print(json.dumps(asyncio.run(run(**options)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
