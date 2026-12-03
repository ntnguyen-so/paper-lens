import pytest

from paper_lens.quality import binomial_upper_bound, selective_answering, summarize


def observation(answerable, status=None, *, failed=False, f1=0):
    return {
        "metrics": {"answerable": answerable, "answer_token_f1": f1},
        "error": {"code": "timeout"} if failed else None,
        "result": {"answer": {"status": status}},
    }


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
    assert result["false_answer_rate"]["value"] == 0.5
    assert result["correct_abstention_rate"]["value"] == 0
    assert result["failed_negative_cases"] == 1
    assert result["unclassified_cases"] == 1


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


@pytest.mark.parametrize("counts", [(-1, 3), (4, 3), (True, 3), (0, -1), (0.5, 3)])
def test_invalid_binomial_counts_are_rejected(counts):
    with pytest.raises(ValueError):
        binomial_upper_bound(*counts)
