import copy
import json

import pytest

from paper_lens.benchmarks import HumanCase, sha256
from paper_lens.defaults import SHIPPED_DEFAULTS
from paper_lens.evaluation import Annotation, Evidence
from paper_lens.inference.contracts import InferenceResponse, canonical
from paper_lens.models import AnswerDraft, AnswerResult, Chunk, Claim, Paper, SearchHit
from paper_lens.qualification import _attempts, binomial_lower, main, qualify
from paper_lens.quality import binomial_upper_bound as binomial_upper
from paper_lens.quality_judge import (
    Assessment,
    assessment_passed,
    recorded_inputs,
    run_hashes,
    validate_assessment,
)
from paper_lens.quality_judge import (
    run as judge_run,
)
from paper_lens.retrieval import corpus_signature


def write(path, value):
    path.write_text(json.dumps(value), "utf-8")


def lines(path, values):
    path.write_text("".join(json.dumps(value) + "\n" for value in values), "utf-8")


def receipt(model):
    return {
        "requested_model": model,
        "observed_model": model,
        "dispatched": True,
        "inference_calls_observed": 1,
        "session_deleted": True,
        "session_disconnected": True,
    }


def rubric():
    quote = {"chunk_id": "paper:chunk", "quote": "Original human evidence."}
    return {
        "correct": True,
        "complete": True,
        "short_answer_supported": True,
        "short_answer_quotations": [quote],
        "reference_relation": "consistent",
        "reason": "Matches the original reference and actual passage.",
        "claims": [
            {
                "claim_index": 0,
                "supported": True,
                "quotations": [quote],
                "reason": "The cited passage entails the complete claim.",
            }
        ],
    }


def refresh_judge(judge):
    summary = json.loads((judge / "summary.json").read_text("utf-8"))
    summary["files_sha256"] = {
        name: sha256(judge / name) for name in ("manifest.json", "results.jsonl")
    }
    write(judge / "summary.json", summary)


def pin_protocol(root, run, judge):
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    manifest["protocol_sha256"] = sha256(root / "protocol.json")
    write(run / "manifest.json", manifest)
    completion = json.loads((run / "summary.json").read_text("utf-8"))
    completion["metadata"] = manifest
    write(run / "summary.json", completion)
    judged_manifest = json.loads((judge / "manifest.json").read_text("utf-8"))
    judged_manifest["candidate_files_sha256"] = run_hashes(run)
    write(judge / "manifest.json", judged_manifest)
    refresh_judge(judge)


@pytest.fixture
def recorded(tmp_path):
    def build(policy="selective", cohort="main"):
        root = tmp_path / (policy + "-" + cohort)
        root.mkdir()
        run, judge = root / "run", root / "judge"
        run.mkdir()
        judge.mkdir()
        paper = Paper(
            id="paper",
            title="Fixture",
            license="https://creativecommons.org/licenses/by/4.0/",
            source_url="https://example.org/paper",
        )
        chunk = Chunk(
            id="paper:chunk",
            paper_id=paper.id,
            title=paper.title,
            text="Original human evidence.",
            section="Results",
            source_url=paper.source_url,
        )
        chunks = [chunk]
        papers = [paper]
        if cohort == "pairs":
            papers.append(paper.model_copy(update={"id": "paper2"}))
            chunks.append(chunk.model_copy(update={"id": "paper2:chunk", "paper_id": "paper2"}))
        lines(
            root / "corpus.jsonl",
            [
                {
                    "paper": value.model_dump(),
                    "chunks": [item.model_dump() for item in chunks if item.paper_id == value.id],
                }
                for value in papers
            ],
        )
        positive_count, total = (60, 120) if cohort == "main" else (20, 20)
        cases = [
            HumanCase(
                id=f"case-{number}",
                split="test",
                kind="fixture",
                question=f"Question {number}?",
                paper_ids=[value.id for value in papers] if number < positive_count else [],
                scope_paper_ids=[value.id for value in papers],
                answerable=number < positive_count,
                dataset="qasper" if cohort == "main" else "qasper_pairs",
                original_id=str(number),
                original_split="fixture",
                answers=["human answer" if number < positive_count else "unanswerable"],
                evidence=[Evidence(paper_id=value.paper_id, quote=value.text) for value in chunks]
                if number < positive_count
                else [],
                evidence_groups=[
                    [Evidence(paper_id=value.paper_id, quote=value.text) for value in chunks]
                ]
                if number < positive_count
                else [],
                annotation=Annotation(
                    method="fixture_human"
                    if cohort == "main"
                    else "programmatic_pairing_of_QASPER_human_answers",
                    reviewed_by_human=cohort == "main",
                ),
            )
            for number in range(total)
        ]
        lines(root / "cases.jsonl", [case.model_dump() for case in cases])
        write(
            root / "manifest.json",
            {
                "derived": cohort == "pairs",
                "files": {name: sha256(root / name) for name in ("cases.jsonl", "corpus.jsonl")},
            },
        )
        rows, calls, judgments = [], [], []
        for case in cases:
            answered = policy == "answer_all" or (policy == "selective" and case.answerable)
            if policy in {"pairs_fifteen", "pairs_fourteen"}:
                answered = int(case.original_id) < (15 if policy == "pairs_fifteen" else 14)
            answer = AnswerDraft(
                status="answered" if answered else "insufficient_evidence",
                short_answer="human answer" if answered else "",
                claims=[Claim(text="human answer", citations=[value.id for value in chunks])]
                if answered
                else [],
                missing_evidence="" if answered else "No sufficient source evidence.",
            )
            result = AnswerResult(
                answer=answer,
                sources=[SearchHit(chunk=value, score=1) for value in chunks]
                if answered or cohort == "pairs"
                else [],
                query=case.question,
                resolved_query=case.question,
                timings={},
                receipt={},
            )
            case_calls = []
            if answered:
                call = {
                    "case_id": case.id,
                    "requested_model": SHIPPED_DEFAULTS.model,
                    "receipt": receipt(SHIPPED_DEFAULTS.model),
                    "error": None,
                    "parsed": {"fixture": True},
                }
                calls.append(call)
                case_calls.append({key: value for key, value in call.items() if key != "parsed"})
                check = rubric()
                if not case.answerable:
                    check["reference_relation"] = "conflict"
                judgments.append(
                    {
                        "case_id": case.id,
                        "attempt": 1,
                        "source_label_answerable": case.answerable,
                        "rubric": check,
                        "raw_response_text": canonical(check),
                        "supported_complete": assessment_passed(Assessment.model_validate(check)),
                        "label_conflict": not case.answerable,
                        "receipt": receipt("independent"),
                        "error": None,
                    }
                )
            rows.append(
                {
                    "case_id": case.id,
                    "metrics": {"answerable": case.answerable},
                    "error": None,
                    "result": result.model_dump(),
                    "calls": case_calls,
                    "elapsed_seconds": 1.0,
                }
            )
        corpus = {
            "export_sha256": sha256(root / "corpus.jsonl"),
            "signature": corpus_signature(sorted(chunks, key=lambda value: value.id)),
            "vectors_sha256": None,
            "papers": len(papers),
            "chunks": len(chunks),
        }
        config = {
            "task": "independent_human_generation",
            "split": "test",
            "case_ids": [case.id for case in cases],
            **SHIPPED_DEFAULTS.protocol_material_settings(),
        }
        sources = {"fixture.py": "a" * 64}
        write(
            run / "manifest.json",
            {
                "cases_sha256": sha256(root / "cases.jsonl"),
                "config": config,
                "corpus": corpus,
                "sources": sources,
                "git_commit": "fixture",
                "created_utc": "2026-01-02T00:00:00Z",
            },
        )
        lines(run / "results.jsonl", rows)
        lines(run / "calls.jsonl", calls)
        write(
            run / "summary.json",
            {
                "metadata": json.loads((run / "manifest.json").read_text("utf-8")),
                "overall": {"attempted": len(rows)},
            },
        )
        write(
            judge / "manifest.json",
            {
                "task": "independent_human_reference_judge",
                "created_utc": "2026-01-03T00:00:00Z",
                "config": {
                    "split": "test",
                    "model": "independent",
                    "case_ids": [value["case_id"] for value in judgments],
                },
                "candidate_files_sha256": run_hashes(run),
                "cases_sha256": sha256(root / "cases.jsonl"),
                "corpus": corpus,
                "sources": sources,
            },
        )
        lines(judge / "results.jsonl", judgments)
        write(
            judge / "summary.json",
            {
                "attempted": len(judgments),
                "completed": True,
                "provider_cleanup_error": None,
                "errors": 0,
                "supported_complete": sum(row["supported_complete"] for row in judgments),
                "label_conflicts": sum(row["label_conflict"] for row in judgments),
            },
        )
        refresh_judge(judge)
        write(
            root / "protocol.json",
            {
                "version": 1,
                "split": "test",
                "cohort": cohort,
                "frozen_utc": "2026-01-01T00:00:00Z",
                "implementation_commit": "fixture-parent",
                "cases_sha256": sha256(root / "cases.jsonl"),
                "case_ids": config["case_ids"],
                "corpus": corpus,
                "sources": sources,
                "candidate_config": config,
                "judge_model": "independent",
                "confidence": 0.95,
                "criteria": {
                    "negative_false_answers_max": 0 if cohort == "main" else None,
                    "negative_false_answer_upper_max": 0.9 if cohort == "main" else None,
                    "supported_positive_count_min": 1 if cohort == "main" else 15,
                    "positive_supported_coverage_min": 0.5,
                    "positive_supported_coverage_lower_min": 0.1,
                    "judge_supported_complete_precision_min": 0.9,
                    "judge_supported_complete_precision_lower_min": 0.8
                    if cohort == "main"
                    else 0.7,
                    "source_completeness_min": 0.8,
                    "cited_evidence_recall_min": 0.8 if cohort == "main" else 0.7,
                    "error_rate_max": 0.0,
                    "actual_calls_per_case_max": 4,
                    "p95_seconds_max": 60.0,
                },
            },
        )
        pin_protocol(root, run, judge)
        return root, run, judge, cases, rows

    return build


def gate(fixture):
    root, run, judge, _, _ = fixture
    return qualify(run, judge, root / "cases.jsonl", root / "protocol.json")


def test_joint_gate_passes_supported_selective_answers_but_rejects_trivial_policies(recorded):
    good = gate(recorded())
    assert good["qualified"], good
    assert all(check["passed"] for check in good["criteria"])
    abstain = gate(recorded("abstain_all"))
    assert not abstain["qualified"]
    failed = {check["name"] for check in abstain["criteria"] if not check["passed"]}
    assert "positive_supported_coverage_min" in failed
    assert "judge_supported_complete_precision_min" in failed
    answer_all = gate(recorded("answer_all"))
    assert not answer_all["qualified"]
    assert answer_all["metrics"]["negative_false_answers"] == 60
    assert answer_all["metrics"]["negative_label_conflicts"] == 60


@pytest.mark.parametrize(
    "drift",
    [
        "missing",
        "fabricated",
        "fabricated_source",
        "source",
        "protocol",
        "call_ledger",
        "completion",
    ],
)
def test_gate_rejects_identity_and_completeness_drift(recorded, drift):
    fixture = recorded()
    root, run, _, _, rows = fixture
    if drift in {"missing", "fabricated"}:
        if drift == "missing":
            rows.pop()
        else:
            rows[0]["case_id"] = "invented-case"
        lines(run / "results.jsonl", rows)
    elif drift == "fabricated_source":
        rows[0]["result"]["sources"][0]["chunk"]["text"] = "Fabricated cited source."
        lines(run / "results.jsonl", rows)
    elif drift == "completion":
        (run / "summary.json").unlink()
    elif drift in {"source", "protocol"}:
        protocol = json.loads((root / "protocol.json").read_text("utf-8"))
        if drift == "source":
            protocol["sources"] = {"other.py": "b" * 64}
        else:
            del protocol["criteria"]["error_rate_max"]
        write(root / "protocol.json", protocol)
    else:
        lines(run / "calls.jsonl", [])
    report = gate(fixture)
    assert report["qualified"] is False
    assert report["criteria"][0]["name"] == "integrity"
    assert report["criteria"][0]["passed"] is False


@pytest.mark.parametrize("drift", ["quote", "missing_judge", "duplicate_index", "hidden_error"])
def test_gate_revalidates_judge_outcomes_instead_of_trusting_scores(recorded, drift):
    fixture = recorded()
    _, _, judge, _, _ = fixture
    rows = [json.loads(line) for line in (judge / "results.jsonl").read_text("utf-8").splitlines()]
    if drift == "quote":
        rows[0]["rubric"]["claims"][0]["quotations"][0]["quote"] = "Fabricated support."
        rows[0]["raw_response_text"] = canonical(rows[0]["rubric"])
    elif drift == "missing_judge":
        rows.pop()
    elif drift == "duplicate_index":
        rows[0]["rubric"]["claims"].append(copy.deepcopy(rows[0]["rubric"]["claims"][0]))
        rows[0]["raw_response_text"] = canonical(rows[0]["rubric"])
    else:
        rows[0]["error"] = {"code": "timeout"}
    lines(judge / "results.jsonl", rows)
    refresh_judge(judge)
    report = gate(fixture)
    assert report["qualified"] is False
    assert report["criteria"][0]["name"] == "integrity"


def test_exact_binomial_bounds_and_single_failure_boundary():
    assert binomial_upper(0, 60, 0.95) == pytest.approx(1 - 0.05 ** (1 / 60))
    assert binomial_upper(1, 60, 0.95) == pytest.approx(0.0766399949349654)
    assert binomial_lower(60, 60, 0.95) == pytest.approx(0.05 ** (1 / 60))
    assert binomial_upper(0, 0, 0.95) is None


def test_dispatched_zero_observations_are_unknown_not_proven_zero_calls():
    observed = receipt("generator")
    observed.update({"inference_calls_observed": 0, "event_counts": {"model.call_start": 1}})
    calls = [{"requested_model": "generator", "receipt": observed}]
    assert _attempts(calls, {"generator"})["unknown"] == 1
    observed["dispatched"] = False
    assert _attempts(calls, {"generator"}) == {"actual": 0, "unknown": 0, "cleanup_failures": 0}


def test_pairs_are_positive_only_require_fifteen_supported_and_do_not_certify_abstention(recorded):
    passing = gate(recorded("pairs_fifteen", "pairs"))
    assert passing["qualified"], passing
    assert passing["metrics"]["supported_positive_count"] == 15
    assert "cross-paper abstention not validated" in passing["scope"]
    assert [
        check["applicable"]
        for check in passing["criteria"]
        if check["name"].startswith("negative_")
    ] == [False, False]
    failing = gate(recorded("pairs_fourteen", "pairs"))
    assert not failing["qualified"]
    assert any(
        check["name"] == "supported_positive_count_min" and not check["passed"]
        for check in failing["criteria"]
    )


def test_pair_cited_recall_is_recomputed_from_frozen_human_evidence(recorded):
    fixture = recorded(cohort="pairs")
    _, run, judge, _, rows = fixture
    for row in rows:
        row["result"]["answer"]["claims"][0]["citations"] = ["paper:chunk"]
        row["metrics"]["cited_human_evidence_recall"] = 1.0
    lines(run / "results.jsonl", rows)
    manifest = json.loads((judge / "manifest.json").read_text("utf-8"))
    manifest["candidate_files_sha256"] = run_hashes(run)
    write(judge / "manifest.json", manifest)
    refresh_judge(judge)
    report = gate(fixture)
    assert not report["qualified"]
    assert report["metrics"]["source_completeness"] == 1
    assert report["metrics"]["cited_evidence_recall"] == 0.5


def test_failed_judge_stays_in_precision_and_error_denominators(recorded):
    fixture = recorded()
    _, _, judge, _, _ = fixture
    rows = [json.loads(line) for line in (judge / "results.jsonl").read_text("utf-8").splitlines()]
    rows[0].update(
        {
            "rubric": None,
            "supported_complete": False,
            "raw_response_text": "malformed output",
            "error": {"code": "judge_invalid"},
            "label_conflict": False,
        }
    )
    lines(judge / "results.jsonl", rows)
    summary = json.loads((judge / "summary.json").read_text("utf-8"))
    summary.update({"errors": 1, "supported_complete": len(rows) - 1})
    write(judge / "summary.json", summary)
    refresh_judge(judge)
    report = gate(fixture)
    assert not report["qualified"]
    assert report["metrics"]["judge_supported_complete_precision"] == pytest.approx(59 / 60)
    assert report["metrics"]["positive_supported_coverage"] == pytest.approx(59 / 60)
    assert report["metrics"]["error_rate"] == pytest.approx(1 / 120)


def test_positive_reference_conflict_is_reported_without_receiving_credit(recorded):
    fixture = recorded()
    _, _, judge, _, _ = fixture
    rows = [json.loads(line) for line in (judge / "results.jsonl").read_text("utf-8").splitlines()]
    value = rows[0]["rubric"]
    value["reference_relation"] = "conflict"
    assert not assessment_passed(Assessment.model_validate(value))
    rows[0].update(
        {
            "raw_response_text": canonical(value),
            "label_conflict": True,
            "supported_complete": False,
        }
    )
    lines(judge / "results.jsonl", rows)
    summary = json.loads((judge / "summary.json").read_text("utf-8"))
    summary.update({"supported_complete": 59, "label_conflicts": 1})
    write(judge / "summary.json", summary)
    refresh_judge(judge)
    report = gate(fixture)
    assert report["metrics"]["supported_positive_count"] == 59
    assert report["metrics"]["reference_conflicts"] == 1
    assert report["metrics"]["judge_supported_complete_precision"] == pytest.approx(59 / 60)


def test_answered_negatives_never_receive_precision_credit_even_if_ai_passes_them(recorded):
    fixture = recorded("answer_all")
    _, _, judge, _, _ = fixture
    rows = [json.loads(line) for line in (judge / "results.jsonl").read_text("utf-8").splitlines()]
    for row in rows:
        row["rubric"]["reference_relation"] = "consistent"
        row.update(
            {
                "raw_response_text": canonical(row["rubric"]),
                "supported_complete": True,
                "label_conflict": False,
            }
        )
    lines(judge / "results.jsonl", rows)
    summary = json.loads((judge / "summary.json").read_text("utf-8"))
    summary.update({"supported_complete": 120, "label_conflicts": 0})
    write(judge / "summary.json", summary)
    refresh_judge(judge)
    report = gate(fixture)
    assert not report["qualified"]
    assert report["metrics"]["negative_false_answers"] == 60
    assert report["metrics"]["judge_supported_complete_precision"] == 0.5
    assert report["metrics"]["supported_positive_count"] == 60


@pytest.mark.parametrize("drift", ["missing_pin", "loosened_after_run"])
def test_gate_requires_exact_pre_run_protocol_digest(recorded, drift):
    fixture = recorded()
    root, run, _, _, _ = fixture
    if drift == "missing_pin":
        manifest = json.loads((run / "manifest.json").read_text("utf-8"))
        manifest.pop("protocol_sha256")
        write(run / "manifest.json", manifest)
    else:
        protocol = json.loads((root / "protocol.json").read_text("utf-8"))
        protocol["criteria"]["error_rate_max"] = 1.0
        write(root / "protocol.json", protocol)
    report = gate(fixture)
    assert not report["qualified"]
    assert "pin this frozen protocol" in report["criteria"][0]["reason"]


def test_recorded_question_matches_application_whitespace_normalization(recorded):
    root, run, _, _, _ = recorded()
    cases = [json.loads(line) for line in (root / "cases.jsonl").read_text("utf-8").splitlines()]
    cases[0]["question"] += " "
    lines(root / "cases.jsonl", cases)
    frozen = json.loads((root / "manifest.json").read_text("utf-8"))
    frozen["files"]["cases.jsonl"] = sha256(root / "cases.jsonl")
    write(root / "manifest.json", frozen)
    manifest = json.loads((run / "manifest.json").read_text("utf-8"))
    manifest["cases_sha256"] = sha256(root / "cases.jsonl")
    write(run / "manifest.json", manifest)
    _, rows, parsed = recorded_inputs(run, root / "cases.jsonl")
    assert rows[0]["result"]["query"] == parsed[rows[0]["case_id"]].question.strip()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", [SHIPPED_DEFAULTS.model.upper(), SHIPPED_DEFAULTS.review_model.upper()]
)
async def test_judge_model_independence_is_case_insensitive(recorded, model):
    root, run, judge, _, _ = recorded()
    with pytest.raises(ValueError, match="must differ"):
        await judge_run(
            run_path=run,
            cases_path=root / "cases.jsonl",
            model=model,
            enable_live=True,
            output=root / "rejected-judge",
        )
    protocol = json.loads((root / "protocol.json").read_text("utf-8"))
    protocol["judge_model"] = model
    write(root / "protocol.json", protocol)
    pin_protocol(root, run, judge)
    report = gate((root, run, judge, None, None))
    assert not report["qualified"]
    assert "not independent" in report["criteria"][0]["reason"]


@pytest.mark.asyncio
async def test_independent_judge_only_calls_answered_cases_and_preserves_raw_failures(recorded):
    root, run, _, _, _ = recorded()
    before = run_hashes(run)

    class Fake:
        def __init__(self):
            self.requests = []
            self.closed = False

        async def generate(self, request):
            self.requests.append(request)
            value = rubric()
            if len(self.requests) == 2:
                value["claims"][0]["quotations"][0]["quote"] = "fabricated"
            return InferenceResponse(
                text=canonical(value), parsed=value, receipt=receipt("independent")
            )

        async def close(self):
            self.closed = True

    provider = Fake()
    output = root / "new-judge"
    summary = await judge_run(
        run_path=run,
        cases_path=root / "cases.jsonl",
        model="independent",
        enable_live=True,
        output=output,
        provider=provider,
    )
    assert provider.closed
    assert len(provider.requests) == summary["attempted"] == 60
    assert summary["errors"] == 1
    assert summary["supported_complete"] == 59
    observations = [
        json.loads(line) for line in (output / "results.jsonl").read_text("utf-8").splitlines()
    ]
    assert observations[1]["error"]["code"] == "judge_invalid"
    assert observations[1]["raw_response_text"]
    assert observations[1]["receipt"] == receipt("independent")
    assert observations[1]["supported_complete"] is False
    payload = json.loads(provider.requests[0].user)
    assert payload["human_reference_alternatives"] == ["human answer"]
    assert "review" not in payload and "pipeline" not in payload
    assert run_hashes(run) == before


def test_judge_schema_requires_one_locally_resolving_assessment_per_final_claim(recorded):
    _, _, _, _, rows = recorded()
    result = AnswerResult.model_validate(rows[0]["result"])
    assert validate_assessment(rubric(), result).correct
    value = rubric()
    value["claims"][0]["quotations"][0]["quote"] = "Original  human evidence."
    assert validate_assessment(value, result).correct
    for edit in ("missing", "uncited", "short"):
        value = rubric()
        if edit == "missing":
            value["claims"] = []
        elif edit == "uncited":
            value["claims"][0]["quotations"][0]["chunk_id"] = "other"
        else:
            value["claims"][0]["quotations"][0]["quote"] = "Original"
        with pytest.raises(ValueError):
            validate_assessment(value, result)
    assert Assessment.model_json_schema()["additionalProperties"] is False


def test_judge_canonicalizes_unique_pdf_line_wrap_hyphenation(recorded):
    _, _, _, _, rows = recorded()
    result = AnswerResult.model_validate(rows[0]["result"])
    result.sources[0].chunk.text = "Original bench-\nmark evidence."
    value = rubric()
    value["claims"][0]["quotations"][0]["quote"] = "Original benchmark evidence."
    value["short_answer_quotations"][0]["quote"] = "Original benchmark evidence."
    checked = validate_assessment(value, result)
    assert checked.claims[0].quotations[0].quote == "Original bench-\nmark evidence."
    assert checked.short_answer_quotations[0].quote == "Original bench-\nmark evidence."


def test_unsupported_claim_can_preserve_valid_diagnostic_quotes_without_positive_credit(recorded):
    _, _, _, _, rows = recorded()
    result = AnswerResult.model_validate(rows[0]["result"])
    value = rubric()
    value["claims"][0]["supported"] = False
    value["claims"][0]["reason"] = "The exact passage does not entail the requested condition."
    checked = validate_assessment(value, result)
    assert checked.claims[0].quotations
    assert not assessment_passed(checked)
    value["claims"][0]["quotations"][0]["quote"] = "Fabricated diagnostic evidence."
    with pytest.raises(ValueError, match="quotation"):
        validate_assessment(value, result)


def test_gate_cli_exits_nonzero_and_never_qualifies_on_failed_gate(recorded):
    root, run, judge, _, _ = recorded("abstain_all")
    output = root / "gate-output"
    assert (
        main(
            [
                "--run",
                str(run),
                "--judge",
                str(judge),
                "--cases",
                str(root / "cases.jsonl"),
                "--protocol",
                str(root / "protocol.json"),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert json.loads((output / "qualification.json").read_text("utf-8"))["qualified"] is False
    with pytest.raises(FileExistsError):
        main(
            [
                "--run",
                str(run),
                "--judge",
                str(judge),
                "--cases",
                str(root / "cases.jsonl"),
                "--protocol",
                str(root / "protocol.json"),
                "--output",
                str(output),
            ]
        )


def test_gate_rejects_candidate_that_matches_artifacts_but_not_shipped_defaults(recorded):
    root, run, judge, _, _ = recorded()
    protocol_path = root / "protocol.json"
    protocol = json.loads(protocol_path.read_text("utf-8"))
    protocol["candidate_config"]["mode"] = "rerank"
    write(protocol_path, protocol)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    manifest["config"]["mode"] = "rerank"
    write(manifest_path, manifest)
    pin_protocol(root, run, judge)

    report = qualify(run, judge, root / "cases.jsonl", protocol_path)
    assert report["qualified"] is False
    assert report["production_parity"]["matches"] is False
    assert report["production_parity"]["mismatches"] == [
        {
            "field": "candidate_config.mode",
            "kind": "value_mismatch",
            "expected": "dense",
            "actual": "rerank",
        }
    ]
