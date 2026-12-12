import json

import pytest

from paper_lens.quality import (
    account_frozen_qualification,
    account_frozen_results,
    binomial_upper_bound,
    classify_quality_case,
    main,
    selective_answering,
    summarize,
)


def observation(answerable, status=None, *, failed=False, f1=0):
    return {
        "metrics": {"answerable": answerable, "answer_token_f1": f1},
        "error": {"code": "timeout"} if failed else None,
        "result": {"answer": {"status": status}},
    }


def review_failure(answerable):
    row = observation(answerable, "insufficient_evidence", f1=1)
    row["metrics"].update(
        predicted_answerable=None,
        review_failed=True,
        citation_references=0,
        resolved_citation_references=0,
    )
    row["result"]["receipt"] = {
        "review": {"decision": "review_failed", "error_code": "invalid_review"}
    }
    return row


def test_abstaining_everywhere_cannot_pass_as_useful_answering():
    rows = [
        observation(True, "insufficient_evidence"),
        observation(False, "insufficient_evidence", f1=1),
    ]
    result = selective_answering(rows)
    assert result["false_answer_rate"]["value"] == 0
    assert result["positive_answer_coverage"]["value"] == 0
    assert result["answered_positive_reference_f1"]["value"] is None
    assert result["false_answer_rate"]["one_sided_95_exact_upper"] == pytest.approx(0.95)


def test_failures_stay_in_risk_and_coverage_denominators():
    result = selective_answering(
        [
            observation(True, "answered", f1=0.8),
            observation(True, failed=True),
            observation(False, "answered"),
            observation(False, failed=True),
            observation(None, "insufficient_evidence"),
        ]
    )
    assert result["positive_answer_coverage"]["value"] == 0.5
    assert result["positive_reference_f1_all_attempts"]["value"] == 0.4
    assert result["answered_positive_reference_f1"]["value"] == 0.8
    assert result["false_answer_rate"]["value"] == 1
    assert result["correct_abstention_rate"]["value"] == 0
    assert result["failed_negative_cases"] == 1
    assert result["unclassified_cases"] == 1


def test_review_failures_are_not_rewarded_as_correct_abstentions():
    rows = [review_failure(True), review_failure(False)]
    result = selective_answering(rows)
    assert result["positive_answer_coverage"]["value"] == 0
    assert result["positive_reference_f1_all_attempts"]["value"] == 0
    assert result["false_answer_rate"]["value"] == 1
    assert result["correct_abstention_rate"]["value"] == 0
    assert result["failed_positive_cases"] == 1
    assert result["failed_negative_cases"] == 1


def test_small_clean_samples_do_not_establish_a_low_false_answer_rate():
    assert binomial_upper_bound(0, 10) > 0.25
    assert binomial_upper_bound(0, 60) < 0.05
    # For one event in two trials, P(X <= 1) = 1 - p**2.
    assert binomial_upper_bound(1, 2) == pytest.approx(0.95**0.5)
    assert binomial_upper_bound(2, 2) == 1
    assert binomial_upper_bound(0, 0) is None


def test_dispatched_without_usage_is_not_verified_zero_inference():
    row = observation(True, failed=True)
    row["task"] = "generation"
    row["elapsed_seconds"] = 0.1
    row["calls"] = [
        {"receipt": {"dispatched": False, "inference_calls_observed": 0}},
        {"error": {"receipt": {"dispatched": True, "inference_calls_observed": 0}}},
        {"receipt": {"dispatched": True, "inference_calls_observed": 1}},
    ]
    report = summarize([row])
    assert report["provider_generate_attempts"] == 3
    assert report["inference_calls_known_sum"] == 1
    assert report["inference_count_unknown_attempts"] == 1


def test_agentic_stop_reasons_remain_visible_in_quality_summary():
    row = observation(False, "insufficient_evidence")
    row.update(
        task="generation",
        elapsed_seconds=0.1,
        calls=[],
        metrics={
            "answerable": False,
            "predicted_answerable": False,
            "citation_references": 0,
            "resolved_citation_references": 0,
        },
        result={
            "answer": {"status": "insufficient_evidence"},
            "receipt": {"generation_skipped": "missing_scoped_evidence"},
        },
    )
    assert summarize([row])["generation_skipped"] == {"missing_scoped_evidence": 1}


def test_review_failures_remain_visible_as_errors_in_quality_summary():
    row = review_failure(False)
    row.update(task="generation", elapsed_seconds=0.1, calls=[])
    report = summarize([row])
    assert report["completed"] == 0
    assert report["errors"] == 1
    assert report["abstained"] == 0
    assert report["review_failed"] == 1
    assert report["error_codes"] == {"invalid_review": 1}
    assert report["answer_f1_all_attempts_errors_zero"] == 0
    assert report["metrics_all_attempts"]["answerability"]["failed_unanswerable"] == 1


def test_case_quality_categories_use_only_frozen_artifacts():
    complete = observation(True, "answered")
    complete["metrics"].update(all_evidence_coverage_at_8=1)

    unsupported = observation(True, "answered")
    unsupported["metrics"].update(
        all_evidence_coverage_at_8=1,
        supported_complete=False,
        unsupported_claims=1,
    )

    missed = observation(True, "answered")
    missed["metrics"].update(all_evidence_coverage_at_8=0, supported_complete=True)

    passed = observation(True, "answered")
    passed["metrics"].update(all_evidence_coverage_at_8=1, supported_complete=True)

    assert classify_quality_case(observation(True, failed=True)) == ("execution_or_judge_failure")
    assert classify_quality_case(observation(False, "answered")) == (
        "false_answer_or_over_abstention"
    )
    assert classify_quality_case(observation(True, "insufficient_evidence")) == (
        "false_answer_or_over_abstention"
    )
    assert classify_quality_case(missed) == "missed_or_incomplete_required_evidence"
    assert classify_quality_case(unsupported) == "unsupported_or_incomplete_claims"
    assert classify_quality_case(passed) == "passed_supported_complete"
    assert classify_quality_case(observation(False, "insufficient_evidence")) == (
        "passed_correct_abstention"
    )
    assert classify_quality_case(complete) == "unclassified_from_frozen_artifacts"


def test_offline_results_accounting_reports_case_ids_and_unknown_semantics(tmp_path):
    results = tmp_path / "results.jsonl"
    rows = [
        observation(False, "insufficient_evidence"),
        observation(True, "answered"),
    ]
    rows[0]["case_id"] = "negative"
    rows[1]["case_id"] = "positive"
    rows[1]["metrics"]["all_evidence_coverage_at_8"] = 1
    results.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")

    report = account_frozen_results(results)

    assert report["case_quality_accounting"]["category_counts"]["passed_correct_abstention"] == 1
    assert (
        report["case_quality_accounting"]["category_counts"]["unclassified_from_frozen_artifacts"]
        == 1
    )
    assert report["available_artifacts_sufficient_for_all_failed_cases"] is False
    assert [item["case_id"] for item in report["cases"]] == ["negative", "positive"]


def test_offline_accounting_cli_reads_results_without_live_calls(tmp_path, capsys):
    results = tmp_path / "results.jsonl"
    row = observation(False, "insufficient_evidence")
    row["case_id"] = "negative"
    results.write_text(json.dumps(row) + "\n", "utf-8")

    assert main(["account", "--results", str(results)]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["case_quality_accounting"]["total_cases"] == 1
    assert report["cases"] == [
        {"case_id": "negative", "quality_category": "passed_correct_abstention"}
    ]


def test_offline_aggregate_qualification_preserves_ambiguous_failures(tmp_path):
    from paper_lens.benchmarks import HumanCase, sha256
    from paper_lens.evaluation import Annotation

    cases_path = tmp_path / "pairs.jsonl"
    cases = [
        HumanCase(
            id=f"case-{number}",
            split="test",
            kind="pair",
            question=f"Question {number}?",
            paper_ids=["paper"],
            scope_paper_ids=["paper"],
            answerable=True,
            dataset="fixture",
            original_id=str(number),
            original_split="fixture",
            answers=["answer"],
            annotation=Annotation(method="fixture", reviewed_by_human=True),
        )
        for number in range(20)
    ]
    cases_path.write_text(
        "".join(case.model_dump_json() + "\n" for case in cases),
        "utf-8",
    )
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(
        json.dumps(
            {
                "pair_qualifications": [
                    {
                        "cohort": "fixture",
                        "cases_sha256": sha256(cases_path),
                        "cases": 20,
                        "supported_complete": 9,
                        "judge_supported_complete_precision": 0.5625,
                        "source_completeness": 0.7,
                        "error_rate": 0.0,
                    }
                ]
            }
        ),
        "utf-8",
    )

    report = account_frozen_qualification(qualification_path, [cases_path])
    result = report["qualifications"][0]

    assert (
        result["case_quality_accounting"]["category_counts"]["false_answer_or_over_abstention"] == 4
    )
    assert result["case_quality_accounting"]["category_counts"]["passed_supported_complete"] == 9
    assert (
        result["case_quality_accounting"]["category_counts"]["unclassified_from_frozen_artifacts"]
        == 7
    )
    assert result["aggregate_signals"]["source_incomplete_cases"] == 6
    assert result["available_artifacts_sufficient_for_all_failed_cases"] is False


def test_quality_summary_case_accounting_reconciles():
    rows = [
        observation(False, "insufficient_evidence"),
        observation(True, "insufficient_evidence"),
    ]
    for row in rows:
        row.update(task="generation", elapsed_seconds=0.1, calls=[])
        row["metrics"].update(
            predicted_answerable=row["result"]["answer"]["status"] == "answered",
            citation_references=0,
            resolved_citation_references=0,
        )
    accounting = summarize(rows)["case_quality_accounting"]
    assert accounting["total_cases"] == accounting["classified_cases"] == 2
    assert sum(accounting["category_counts"].values()) == 2
    assert accounting["reconciles"] is True


@pytest.mark.parametrize("counts", [(-1, 3), (4, 3), (True, 3), (0, -1), (0.5, 3)])
def test_invalid_binomial_counts_are_rejected(counts):
    with pytest.raises(ValueError):
        binomial_upper_bound(*counts)


def test_validation_status_failed_review_never_gets_abstention_credit():
    row = observation(False, "insufficient_evidence")
    row["result"]["receipt"] = {
        "review": {
            "decision": "insufficient_evidence",
            "validation_status": "failed",
            "error_code": "invalid_review",
        }
    }
    row.update(task="generation", elapsed_seconds=0.1, calls=[])
    row["metrics"].update(
        predicted_answerable=None,
        citation_references=0,
        resolved_citation_references=0,
    )
    selective = selective_answering([row])
    assert selective["failed_negative_cases"] == 1
    assert selective["correct_abstention_rate"]["numerator"] == 0
    assert (
        summarize([row])["case_quality_accounting"]["category_counts"]["execution_or_judge_failure"]
        == 1
    )
