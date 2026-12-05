"""Fail-closed joint qualification of a frozen test run and independent AI judgments."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .benchmarks import human_retrieval_metrics, load_human_cases, sha256
from .context import evidence_limit
from .defaults import SHIPPED_DEFAULTS
from .evaluation import percentile
from .inference.contracts import strict_json
from .models import AnswerResult
from .quality import binomial_upper_bound
from .quality_judge import (
    assessment_passed,
    read_json,
    read_rows,
    recorded_inputs,
    run_hashes,
    validate_assessment,
)


class Criteria(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    negative_false_answers_max: int | None = Field(ge=0)
    negative_false_answer_upper_max: float | None = Field(ge=0, le=1)
    supported_positive_count_min: int = Field(ge=0)
    positive_supported_coverage_min: float = Field(ge=0, le=1)
    positive_supported_coverage_lower_min: float = Field(ge=0, le=1)
    judge_supported_complete_precision_min: float = Field(ge=0, le=1)
    judge_supported_complete_precision_lower_min: float = Field(ge=0, le=1)
    source_completeness_min: float = Field(ge=0, le=1)
    cited_evidence_recall_min: float = Field(ge=0, le=1)
    error_rate_max: float = Field(ge=0, le=1)
    actual_calls_per_case_max: int = Field(ge=0)
    p95_seconds_max: float = Field(gt=0)


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1]
    split: Literal["test"]
    cohort: Literal["main", "pairs"]
    qualification_mode: Literal["human_release", "ai_rehearsal"] = "human_release"
    release_eligible: bool = True
    frozen_utc: str
    implementation_commit: str = Field(min_length=1)
    cases_sha256: str = Field(min_length=64, max_length=64)
    case_ids: list[str] = Field(min_length=1)
    corpus: dict[str, Any]
    sources: dict[str, str] = Field(min_length=1)
    candidate_config: dict[str, Any]
    judge_model: str = Field(min_length=1)
    confidence: float = Field(gt=0, lt=1)
    criteria: Criteria


def production_parity(protocol: Protocol, protocol_path: Path | None = None) -> dict[str, Any]:
    expected = SHIPPED_DEFAULTS.protocol_material_settings()
    actual = protocol.candidate_config
    mismatches = []
    for field, expected_value in expected.items():
        if field not in actual:
            mismatches.append(
                {
                    "field": f"candidate_config.{field}",
                    "kind": "missing",
                    "expected": expected_value,
                    "actual": None,
                }
            )
        elif actual[field] != expected_value:
            mismatches.append(
                {
                    "field": f"candidate_config.{field}",
                    "kind": "value_mismatch",
                    "expected": expected_value,
                    "actual": actual[field],
                }
            )
    return {
        "matches": not mismatches,
        "target": "shipped_backend_defaults_without_environment_overrides",
        "protocol": str(protocol_path) if protocol_path else None,
        "protocol_sha256": sha256(protocol_path) if protocol_path else None,
        "expected": expected,
        "candidate": {field: actual.get(field) for field in expected},
        "mismatches": mismatches,
    }


def check_production_parity(protocol_path: Path) -> dict[str, Any]:
    try:
        protocol = Protocol.model_validate(read_json(protocol_path))
        return production_parity(protocol, protocol_path)
    except Exception as error:
        return {
            "matches": False,
            "target": "shipped_backend_defaults_without_environment_overrides",
            "protocol": str(protocol_path),
            "protocol_sha256": sha256(protocol_path) if protocol_path.is_file() else None,
            "expected": SHIPPED_DEFAULTS.protocol_material_settings(),
            "candidate": None,
            "mismatches": [
                {
                    "field": "protocol",
                    "kind": "invalid_protocol",
                    "expected": "valid frozen production qualification protocol",
                    "actual": f"{type(error).__name__}: {error}",
                }
            ],
        }


def binomial_lower(successes: int, total: int, confidence: float) -> float | None:
    return (
        None
        if (upper := binomial_upper_bound(total - successes, total, confidence)) is None
        else 1 - upper
    )


def _time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Protocol/run timestamps must have explicit timezones")
    return result


def _attempts(calls: list[dict], models: set[str]) -> dict:
    actual, unknown, cleanup = 0, 0, 0
    for call in calls:
        requested = call["requested_model"]
        if requested not in models:
            raise ValueError("Provider ledger requested an undeclared model")
        receipt = call.get("receipt") or (call.get("error") or {}).get("receipt", {})
        dispatched = receipt.get("dispatched")
        observed = receipt.get("inference_calls_observed")
        if dispatched is False:
            if observed not in (None, 0):
                raise ValueError("Non-dispatched attempt claims observed inference calls")
            continue
        if type(observed) is not int or observed <= 0 or dispatched is not True:
            unknown += 1
        else:
            actual += observed
        if observed and (
            receipt.get("requested_model") != requested
            or receipt.get("observed_model") != requested
        ):
            raise ValueError("Observed provider model differs from declared configuration")
        if (
            receipt.get("session_deleted") is not True
            or receipt.get("session_disconnected") is not True
            or any(
                receipt.get(key)
                for key in (
                    "cleanup_errors",
                    "cleanup_error_class",
                    "runtime_cleanup_error",
                    "runtime_shutdown_error",
                    "boundary_violation",
                )
            )
        ):
            cleanup += 1
    return {"actual": actual, "unknown": unknown, "cleanup_failures": cleanup}


def _evaluate(
    run: Path, judge: Path, cases_path: Path, protocol: Protocol, protocol_digest: str
) -> dict:
    if protocol.qualification_mode != "human_release" or not protocol.release_eligible:
        raise ValueError("AI rehearsal protocols are never eligible for production qualification")
    manifest, rows, cases = recorded_inputs(run, cases_path)
    if manifest.get("protocol_sha256") != protocol_digest:
        raise ValueError("Candidate run did not pin this frozen protocol before execution")
    completion = read_json(run / "summary.json")
    if completion["metadata"] != manifest or completion["overall"]["attempted"] != len(rows):
        raise ValueError("Candidate completion summary is absent or inconsistent")
    all_test = load_human_cases(cases_path, "test")
    positive_count = sum(case.answerable for case in all_test)
    if (positive_count, len(all_test) - positive_count) != (
        (60, 60) if protocol.cohort == "main" else (20, 0)
    ):
        raise ValueError("Expected complete main60+/60- or scientific pairs20+/0- cohort")
    if any(
        case.dataset
        not in ({"qasper", "deployed_expert_v1"} if protocol.cohort == "main" else {"qasper_pairs"})
        or len(case.scope_paper_ids or []) != (1 if protocol.cohort == "main" else 2)
        or case.answerable
        and not case.evidence_groups
        for case in all_test
    ):
        raise ValueError("Frozen cohort lacks the declared source scope or positive human evidence")
    negative_checks = (
        protocol.criteria.negative_false_answers_max,
        protocol.criteria.negative_false_answer_upper_max,
    )
    if (
        protocol.cohort == "main"
        and any(value is None for value in negative_checks)
        or protocol.cohort == "pairs"
        and (
            any(value is not None for value in negative_checks)
            or protocol.criteria.supported_positive_count_min < 15
        )
    ):
        raise ValueError(
            "Main negative checks are mandatory; pairs require null negatives and >=15/20"
        )
    expected = set(protocol.case_ids)
    if (
        len(expected) != len(protocol.case_ids)
        or expected != {case.id for case in all_test}
        or expected != set(cases)
        or manifest["config"]["split"] != protocol.split
        or sha256(cases_path) != protocol.cases_sha256
        or manifest["sources"] != protocol.sources
        or manifest["corpus"] != protocol.corpus
        or manifest["config"] != protocol.candidate_config
    ):
        raise ValueError("Protocol/case split, source, corpus, commit or configuration mismatch")
    if _time(protocol.frozen_utc) > _time(manifest["created_utc"]):
        raise ValueError("Protocol was not declared frozen before the candidate run")
    model_config = manifest["config"]
    generator_models = {model_config["model"], model_config["review_model"]}
    if protocol.judge_model.casefold() in {
        model.casefold() for model in generator_models
    } or protocol.judge_model.casefold() in {
        "auto",
        "fusion",
        "",
    }:
        raise ValueError("Judge model is not independent of generator/runtime reviewer")
    judged_manifest = read_json(judge / "manifest.json")
    summary = read_json(judge / "summary.json")
    if (
        judged_manifest["task"] != "independent_human_reference_judge"
        or judged_manifest["candidate_files_sha256"] != run_hashes(run)
        or judged_manifest["cases_sha256"] != protocol.cases_sha256
        or judged_manifest["corpus"] != protocol.corpus
        or judged_manifest["sources"] != protocol.sources
        or judged_manifest["config"]["model"] != protocol.judge_model
        or judged_manifest["config"]["split"] != "test"
        or summary["completed"] is not True
        or summary["provider_cleanup_error"] is not None
        or summary["files_sha256"]
        != {name: sha256(judge / name) for name in ("manifest.json", "results.jsonl")}
    ):
        raise ValueError("Independent judge identity, completion or artifact hash mismatch")
    if _time(judged_manifest["created_utc"]) < _time(manifest["created_utc"]):
        raise ValueError("Independent judgment predates the recorded candidate run")
    judgments = read_rows(judge / "results.jsonl")
    answered = {
        row["case_id"]: row
        for row in rows
        if row["error"] is None and row["result"]["answer"]["status"] == "answered"
    }
    if (
        len(judgments) != len(answered)
        or {row["case_id"] for row in judgments} != set(answered)
        or judged_manifest["config"]["case_ids"] != list(answered)
        or summary["attempted"] != len(judgments)
    ):
        raise ValueError("Missing, duplicate, fabricated or abstention-only judge case")
    supported = set()
    judge_errors, conflicts, judge_actual, judge_unknown, judge_cleanup = 0, 0, 0, 0, 0
    for row in judgments:
        case_id = row["case_id"]
        if row["attempt"] != 1 or row["source_label_answerable"] is not cases[case_id].answerable:
            raise ValueError("Judge attempt count or source label mismatch")
        stats = _attempts(
            [
                {
                    "requested_model": protocol.judge_model,
                    "receipt": row["receipt"],
                    "error": row["error"],
                }
            ],
            {protocol.judge_model},
        )
        judge_actual += stats["actual"]
        judge_unknown += stats["unknown"]
        judge_cleanup += stats["cleanup_failures"]
        if stats["actual"] > 1:
            raise ValueError("Independent judge made more than one assessment call")
        if row["error"] is not None:
            judge_errors += 1
            if row["supported_complete"] is not False or row["rubric"] is not None:
                raise ValueError("Failed judge rubric was given positive credit")
            continue
        if stats["actual"] != 1:
            raise ValueError("Successful judgment lacks exactly one observed inference call")
        result = AnswerResult.model_validate(answered[case_id]["result"])
        rubric = validate_assessment(row["rubric"], result)
        # Revalidate raw output too: a separately edited normalized rubric cannot replace it.
        raw = validate_assessment(strict_json(row["raw_response_text"]), result)
        if raw != rubric or row["supported_complete"] is not assessment_passed(rubric):
            raise ValueError("Judge normalized/raw rubric or verdict mismatch")
        if row["label_conflict"] is not (rubric.reference_relation == "conflict"):
            raise ValueError("Judge reference conflict was hidden")
        conflicts += int(row["label_conflict"])
        if assessment_passed(rubric):
            supported.add(case_id)
    if summary["errors"] != judge_errors or summary["supported_complete"] != len(supported):
        raise ValueError("Judge summary hides failed or unsupported assessments")
    if summary["label_conflicts"] != conflicts:
        raise ValueError("Judge summary hides reference conflicts")
    positives = {key for key, case in cases.items() if case.answerable}
    negatives = set(cases) - positives
    false_answers = len(negatives & answered.keys())
    positive_supported = len(positives & supported)
    candidate_errors = sum(row["error"] is not None for row in rows)
    errors = candidate_errors + judge_errors
    candidate_stats = [_attempts(row["calls"], generator_models) for row in rows]
    if any(
        row["case_id"] in answered and stats["actual"] < 1
        for row, stats in zip(rows, candidate_stats, strict=True)
    ):
        raise ValueError("Answered candidate case has no observed inference call")
    unknown = sum(value["unknown"] for value in candidate_stats) + judge_unknown
    cleanup = sum(value["cleanup_failures"] for value in candidate_stats) + judge_cleanup
    max_calls = max(value["actual"] for value in candidate_stats)
    source_complete, cited_recall = 0.0, 0.0
    for row in rows:
        case = cases[row["case_id"]]
        if not case.answerable or row["error"] is not None:
            continue
        result = AnswerResult.model_validate(row["result"])
        limit = evidence_limit(case.scope_paper_ids)
        complete_key = (
            "all_required_sources" if protocol.cohort == "pairs" else "all_evidence_coverage"
        )
        source_complete += (
            human_retrieval_metrics(case, result.sources, limit=limit)[f"{complete_key}_at_{limit}"]
            or 0
        )
        citations = {citation for claim in result.answer.claims for citation in claim.citations}
        cited_recall += (
            human_retrieval_metrics(
                case, [hit for hit in result.sources if hit.chunk.id in citations], limit=limit
            )[f"evidence_recall_at_{limit}"]
            or 0
        )
    metrics: dict[str, Any] = {
        "cases": len(cases),
        "positive_cases": len(positives),
        "negative_cases": len(negatives),
        "negative_false_answers": false_answers,
        "negative_false_answer_upper": binomial_upper_bound(
            false_answers, len(negatives), protocol.confidence
        ),
        "positive_supported_coverage": positive_supported / len(positives) if positives else None,
        "supported_positive_count": positive_supported,
        "positive_supported_coverage_lower": binomial_lower(
            positive_supported, len(positives), protocol.confidence
        ),
        "judge_supported_complete_precision": positive_supported / len(answered)
        if answered
        else None,
        "judge_supported_complete_precision_lower": binomial_lower(
            positive_supported, len(answered), protocol.confidence
        ),
        "source_completeness": source_complete / len(positives),
        "cited_evidence_recall": cited_recall / len(positives),
        "error_rate": errors / len(cases),
        "candidate_errors": candidate_errors,
        "judge_errors": judge_errors,
        "negative_label_conflicts": sum(
            row["label_conflict"] for row in judgments if row["case_id"] in negatives
        ),
        "reference_conflicts": conflicts,
        "candidate_actual_inference_calls": sum(value["actual"] for value in candidate_stats),
        "judge_actual_inference_calls": judge_actual,
        "actual_calls_per_case": max_calls,
        "unknown_usage_attempts": unknown,
        "cleanup_failures": cleanup,
        "p95_seconds": percentile([row["elapsed_seconds"] for row in rows], 0.95),
        "candidate_error_codes": dict(
            Counter(
                row["error"].get("code") or row["error"].get("type", "unknown")
                for row in rows
                if row["error"] is not None
            )
        ),
        "positive_outcomes": {
            "supported_complete": positive_supported,
            "answered_not_supported_complete": len(positives & answered.keys() - supported),
            "abstained": sum(
                row["case_id"] in positives
                and row["error"] is None
                and row["result"]["answer"]["status"] == "insufficient_evidence"
                for row in rows
            ),
            "candidate_error": sum(
                row["case_id"] in positives and row["error"] is not None for row in rows
            ),
        },
    }
    checks = [
        {"name": "integrity", "passed": True},
        {"name": "known_actual_call_counts", "passed": unknown == 0, "observed": unknown},
        {"name": "provider_cleanup", "passed": cleanup == 0, "observed": cleanup},
    ]
    for name, threshold in protocol.criteria.model_dump().items():
        if protocol.cohort == "pairs" and name.startswith("negative_"):
            checks.append({"name": name, "passed": True, "applicable": False})
            continue
        direction = "max" if name.endswith("_max") else "min"
        key = name.removesuffix("_max").removesuffix("_min")
        observed = metrics[key]
        passed = observed is not None and (
            observed <= threshold if direction == "max" else observed >= threshold
        )
        checks.append(
            {
                "name": name,
                "passed": passed,
                "observed": observed,
                "threshold": threshold,
            }
        )
    return {
        "qualified": all(check["passed"] for check in checks),
        "criteria": checks,
        "metrics": metrics,
        "confidence": protocol.confidence,
        "cohort": protocol.cohort,
        "implementation_commit": protocol.implementation_commit,
        "candidate_head": manifest["git_commit"],
        "scope": "Main qualification mandatory separately; cross-paper abstention not validated"
        if protocol.cohort == "pairs"
        else "Frozen original-human answerability and coverage",
        "caveat": "AI-proxy semantic correctness, not expert review or deployment certification. "
        "Binomial bounds are conditional on this selected cohort; source labels never change.",
    }


def qualify(run: Path, judge: Path, cases: Path, protocol_path: Path) -> dict:
    parity = check_production_parity(protocol_path)
    protocol: Protocol | None = None
    report: dict[str, Any]
    try:
        protocol = Protocol.model_validate(read_json(protocol_path))
        if protocol.qualification_mode != "human_release" or not protocol.release_eligible:
            report = {
                "qualified": False,
                "criteria": [
                    {
                        "name": "integrity",
                        "passed": False,
                        "error": "NonReleaseProtocol",
                        "reason": (
                            "AI rehearsal protocols are never eligible for production qualification"
                        ),
                    }
                ],
            }
            report["criteria"].extend(
                {
                    "name": name,
                    "passed": False,
                    "reason": "Not assessed: protocol is explicitly non-release",
                }
                for name in Criteria.model_fields
            )
        else:
            report = _evaluate(run, judge, cases, protocol, sha256(protocol_path))
    except Exception as error:
        report = {
            "qualified": False,
            "criteria": [
                {
                    "name": "integrity",
                    "passed": False,
                    "error": type(error).__name__,
                    "reason": str(error),
                }
            ],
        }
        report["criteria"].extend(
            {"name": name, "passed": False, "reason": "Not assessed: integrity failed"}
            for name in Criteria.model_fields
        )
    report["qualification_mode"] = (
        protocol.qualification_mode if protocol is not None else "invalid"
    )
    report["release_eligible"] = protocol.release_eligible if protocol is not None else False
    report["production_parity"] = parity
    report["criteria"].append(
        {
            "name": "production_configuration_parity",
            "passed": parity["matches"],
            "mismatches": parity["mismatches"],
        }
    )
    report["qualified"] = report["qualified"] and parity["matches"]
    if (
        protocol is None
        or not protocol.release_eligible
        or (protocol.qualification_mode != "human_release")
    ):
        protocol_digest = (
            sha256(protocol_path) if protocol is not None or protocol_path.is_file() else None
        )
        report["input_sha256"] = (
            {str(protocol_path): protocol_digest} if protocol_digest is not None else {}
        )
        report["protocol_identity"] = {
            "path": str(protocol_path),
            "sha256": protocol_digest,
            "qualification_mode": report["qualification_mode"],
            "release_eligible": report["release_eligible"],
        }
    else:
        report["input_sha256"] = {
            str(path): sha256(path)
            for path in itertools.chain(
                (protocol_path, cases),
                (
                    run / name
                    for name in ("manifest.json", "results.jsonl", "calls.jsonl", "summary.json")
                ),
                (judge / name for name in ("manifest.json", "results.jsonl", "summary.json")),
            )
            if path.is_file()
        }
    return report


def parity_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare a frozen candidate protocol with shipped backend defaults."
    )
    parser.add_argument("--protocol", type=Path, required=True)
    options = parser.parse_args(argv)
    report = check_production_parity(options.protocol)
    print(json.dumps(report, indent=2))
    return 0 if report["matches"] else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "parity":
        return parity_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "judge", "cases", "protocol", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    options = parser.parse_args(argv)
    options.output.mkdir(parents=True, exist_ok=False)
    report = qualify(options.run, options.judge, options.cases, options.protocol)
    with (options.output / "qualification.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
    return 0 if report["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
