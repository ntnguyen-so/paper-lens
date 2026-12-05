import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from paper_lens.evaluation import (
    EvalCase,
    RunWriter,
    aggregate,
    aggregate_judgments,
    evaluate,
    evaluate_judgments,
    generation_metrics,
    judge_answer,
    load_cases,
    main,
    oracle_hits,
    percentile,
    retrieval_metrics,
)
from paper_lens.inference.contracts import InferenceError
from paper_lens.models import AnswerDraft, AnswerResult, Chunk, Claim, SearchHit


def case(**changes):
    values = {
        "id": "q1",
        "split": "dev",
        "kind": "comparison",
        "question": "Compare methods?",
        "paper_ids": ["p1", "p2"],
        "answerable": True,
        "evidence": [
            {"paper_id": "p1", "quote": "first passage"},
            {"paper_id": "p2", "quote": "second passage"},
        ],
        "expected_points": ["point"],
        "annotation": {"method": "synthetic_test_fixture", "reviewed_by_human": False},
    }
    return EvalCase.model_validate(values | changes)


def hit(identifier="c1", paper="p1", text="first passage", **changes):
    return SearchHit(
        chunk=Chunk(
            id=identifier,
            paper_id=paper,
            title="Title",
            text=text,
            page_start=1,
            page_end=1,
            source_url="https://example.org/paper",
            **changes,
        ),
        score=1,
    )


def answer(hits=None, references=None, status="answered", receipt=None):
    return AnswerResult(
        answer=AnswerDraft(
            status=status,
            claims=[
                Claim(text="A claim", citations=references if references is not None else ["c1"]),
            ],
        ),
        sources=hits if hits is not None else [hit()],
        query="Compare methods?",
        resolved_query="Compare methods?",
        timings={"generation": 0.1},
        receipt=receipt
        or {
            "requested_model": "explicit",
            "observed_model": "actual",
            "credits": 2,
            "cost_usd": None,
        },
    )


class Index:
    def __init__(self, hits=None):
        self.hits = [hit()] if hits is None else hits
        self.calls = []

    def stats(self):
        return {"chunks": 2, "model": "embedding-fixture"}

    def search(self, question, **options):
        self.calls.append((question, options))
        if options["mode"] == "dense":
            raise RuntimeError("snapshot unavailable")
        return self.hits

    def get_chunk(self, identifier):
        return next((h.chunk for h in self.hits if h.chunk.id == identifier), None)

    def retrieve(self, question, **options):
        from paper_lens.models import RetrievalResult

        return RetrievalResult(hits=self.search(question, **options))


@pytest.fixture
def paths():
    # Keep artifacts in the project rather than system temporary directories.
    root = Path(__file__).parent / ".evaluation-artifacts"
    root.mkdir(exist_ok=True)
    import uuid

    directory = root / uuid.uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        import shutil

        shutil.rmtree(directory)
        try:
            root.rmdir()
        except OSError:
            pass


def write_cases(directory, cases):
    path = directory / "cases.jsonl"
    path.write_text("".join(item.model_dump_json() + "\n" for item in cases), encoding="utf-8")
    return path


def test_worked_ranking_example_and_duplicate_chunks():
    selected = case()
    hits = [
        hit("wrong", "p3", "first passage"),
        hit(),
        hit("overlap"),
        hit("c2", "p2", "second passage"),
    ]
    metrics = retrieval_metrics(selected, hits)
    # New evidence at ranks 2 and 4; the overlapping rank 3 is not a second judgment.
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal_dcg = 1 + 1 / math.log2(3)
    assert metrics["evidence_recall_at_20"] == 1
    assert metrics["mrr_at_10"] == 0.5
    assert metrics["ndcg_at_10"] == pytest.approx(expected_dcg / ideal_dcg)
    assert metrics["all_required_sources_at_10"] == 1


def test_duplicate_annotations_and_wrong_source():
    selected = case(
        paper_ids=["p1"],
        evidence=[
            {"paper_id": "p1", "quote": "first passage"},
            {"paper_id": "p1", "quote": " first \n passage "},
        ],
    )
    assert retrieval_metrics(selected, [hit()])["evidence_total"] == 1
    assert retrieval_metrics(selected, [hit(paper="p2")])["evidence_found"] == 0
    assert retrieval_metrics(selected, [hit()])["ndcg_at_10"] == 1
    assert retrieval_metrics(selected, [hit()])["all_required_sources_at_10"] is None


def test_rank_cutoffs_source_and_page_constraints():
    selected = case(evidence=[{"paper_id": "p1", "quote": "first passage", "page_start": 2}])
    assert retrieval_metrics(selected, [hit()])["evidence_found"] == 0
    selected = case(evidence=[{"paper_id": "p1", "quote": "first passage", "section": "Results"}])
    assert retrieval_metrics(selected, [hit(section="Methods")])["evidence_found"] == 0
    misses = [hit(str(i), "other", "irrelevant") for i in range(20)]
    selected = case(paper_ids=["p1"], evidence=[{"paper_id": "p1", "quote": "first passage"}])
    metrics = retrieval_metrics(selected, misses[:10] + [hit()])
    assert metrics["evidence_recall_at_20"] == 1
    assert metrics["mrr_at_10"] == metrics["ndcg_at_10"] == 0
    assert retrieval_metrics(selected, misses + [hit()])["evidence_recall_at_20"] == 0
    full_page = case(evidence=[{"paper_id": "p1", "quote": "first passage plus whole page"}])
    assert retrieval_metrics(full_page, [hit()])["evidence_found"] == 0


@pytest.mark.asyncio
async def test_protocol_top_eight_names_and_denominators(paths):
    selected = case()
    metrics = retrieval_metrics(selected, [hit()], limit=8)
    assert metrics["evidence_recall_at_8"] == 0.5
    assert metrics["all_evidence_coverage_at_8"] == 0
    assert metrics["mrr_at_8"] == 1
    assert "evidence_recall_at_20" not in metrics
    cases = write_cases(paths, [selected])
    index = Index()
    summary = await evaluate(
        database="unused",
        cases_path=cases,
        output=paths / "top-eight",
        modes=("bm25",),
        limit=8,
        index=index,
    )
    assert index.calls[0][1]["limit"] == 8
    group = summary["by_mode"]["bm25"]
    assert group["evidence_recall_at_8"]["value"] == 0.5
    assert group["all_evidence_coverage_at_8"]["denominator"] == 1
    assert group["evidence_recall_micro_at_8"]["value"] == 0.5


@pytest.mark.parametrize("changes", [{"answerable": False}, {"evidence": []}])
def test_unjudged_and_negative_excluded_from_quality_denominators(changes):
    metrics = retrieval_metrics(case(**changes), [])
    assert all(value is None for value in metrics.values())


def test_multiple_gold_spans_full_coverage_cannot_reward_delaying_evidence():
    selected = case(
        paper_ids=["p1"],
        evidence=[
            {"paper_id": "p1", "quote": "first passage"},
            {"paper_id": "p1", "quote": "second passage"},
        ],
    )
    combined = hit(text="first passage and second passage")
    metrics = retrieval_metrics(selected, [combined, combined])
    assert metrics["evidence_recall_at_20"] == 1
    assert metrics["ndcg_at_10"] == 1
    delayed = retrieval_metrics(selected, [hit(), combined])
    assert metrics["ndcg_at_10"] >= delayed["ndcg_at_10"]
    assert delayed["ndcg_at_10"] == 1
    # One unjudged result followed by the two-span result projects to [0,1,1].
    shifted = retrieval_metrics(selected, [hit("wrong", "p3"), combined])
    assert shifted["ndcg_at_10"] == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )


def test_mechanical_citations_reject_unsafe_and_unsupplied_refs():
    index = Index()
    result = answer(references=["c1", "..\\secrets", "https://evil", "nonexistent"])
    metrics = generation_metrics(case(), result, index)
    assert metrics["resolved_citation_references"] == 1
    assert metrics["citation_references"] == 4
    assert "groundedness" not in metrics
    assert generation_metrics(case(), answer(), Index([]))["resolved_citation_references"] == 0
    assert (
        generation_metrics(case(), answer([hit(text="modified")]), index)[
            "resolved_citation_references"
        ]
        == 0
    )


def test_failed_review_is_not_scored_as_an_answerability_prediction():
    result = answer(
        status="insufficient_evidence",
        references=[],
        receipt={"review": {"decision": "review_failed"}},
    )
    metrics = generation_metrics(case(answerable=False, evidence=[]), result, Index([]))
    assert metrics["predicted_answerable"] is None
    assert metrics["review_failed"] is True


def test_aggregate_counts_failed_review_as_error():
    row = {
        "task": "generation",
        "error": None,
        "elapsed_seconds": 0.1,
        "retrieval_limit": 8,
        "metrics": {
            "answerable": False,
            "predicted_answerable": None,
            "review_failed": True,
            "citation_references": 0,
            "resolved_citation_references": 0,
        },
    }
    summary = aggregate([row])
    assert summary["completed"] == 0
    assert summary["errors"] == 1
    assert summary["answerability"]["failed_unanswerable"] == 1


def test_judgment_case_quality_categories_reconcile_without_inventing_diagnoses():
    def row(
        *,
        status="judged",
        answerable=True,
        answer_status="answered",
        claims=1,
        supported_claims=1,
        expected_points=1,
        covered_points=1,
    ):
        return {
            "status": status,
            "answerable": answerable,
            "answer_status": answer_status,
            "metrics": {
                "claims": claims,
                "supported_claims": supported_claims,
                "expected_points": expected_points,
                "covered_points": covered_points,
            },
            "elapsed_seconds": 0.1,
        }

    rows = [
        row(status="judge_failed"),
        row(answerable=False, answer_status="answered"),
        row(answer_status="insufficient_evidence"),
        row(covered_points=0),
        row(supported_claims=0),
        row(),
        row(expected_points=0, covered_points=0),
    ]
    accounting = aggregate_judgments(rows)["case_quality_accounting"]
    assert accounting["category_counts"] == {
        "execution_or_judge_failure": 1,
        "false_answer_or_over_abstention": 2,
        "missed_or_incomplete_required_evidence": 1,
        "unsupported_or_incomplete_claims": 1,
        "passed_supported_complete": 1,
        "passed_correct_abstention": 0,
        "unclassified_from_frozen_artifacts": 1,
    }
    assert accounting["classified_cases"] == accounting["total_cases"] == len(rows)
    assert accounting["reconciles"] is True


@pytest.mark.asyncio
async def test_failure_accounting_retention_and_no_gold_filter(paths):
    cases = write_cases(paths, [case(), case(id="negative", answerable=False, evidence=[])])
    index = Index()
    output = paths / "run"
    summary = await evaluate(
        database=paths / "unused.db",
        cases_path=cases,
        output=output,
        modes=("bm25", "dense"),
        index=index,
    )
    assert index.calls[0][1]["paper_ids"] is None
    dense = summary["by_mode"]["dense"]
    assert dense["attempted"] == dense["errors"] == 2
    assert dense["evidence_recall_at_20"] == {"numerator": 0, "denominator": 1, "value": 0}
    before = (output / "results.jsonl").read_bytes()
    assert len(before.splitlines()) == 4
    with pytest.raises(FileExistsError):
        await evaluate(database=paths / "unused.db", cases_path=cases, output=output, index=index)
    assert (output / "results.jsonl").read_bytes() == before
    assert summary["metadata"]["cost_usd"] is None
    assert summary["metadata"]["config"]["annotations"]["q1"]["reviewed_by_human"] is False


@pytest.mark.asyncio
async def test_missing_database_does_not_create_empty_index_and_exit_nonzero(paths):
    cases = write_cases(paths, [case()])
    database = paths / "missing.sqlite"
    summary = await evaluate(database=database, cases_path=cases, output=paths / "missing")
    assert summary["by_mode"]["bm25"]["errors"] == 1
    assert summary["by_mode"]["bm25"]["evidence_recall_at_20"]["denominator"] == 1
    assert not database.exists()


@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("initialization_fails", [False, True])
@pytest.mark.asyncio
async def test_index_cleanup_respects_ownership_after_initialization(
    paths, monkeypatch, injected, initialization_fails
):
    import sys

    class TrackedIndex(Index):
        closed = 0

        def stats(self):
            if initialization_fails:
                raise RuntimeError("Index initialization failed")
            return super().stats()

        def close(self):
            self.closed += 1

    index = TrackedIndex()
    monkeypatch.setitem(
        sys.modules,
        "paper_lens.retrieval",
        SimpleNamespace(RetrievalIndex=lambda database: index),
    )
    database = paths / "index.sqlite"
    database.touch()
    cases = write_cases(paths, [case()])
    summary = await evaluate(
        database=database,
        cases_path=cases,
        output=paths / "cleanup",
        index=index if injected else None,
    )
    assert index.closed == (0 if injected else 1)
    assert summary["by_mode"]["bm25"]["errors"] == int(initialization_fails)


@pytest.mark.parametrize("provider_close_fails", [False, True])
def test_generation_cli_closes_created_index_when_service_initialization_fails(
    paths,
    monkeypatch,
    capsys,
    provider_close_fails,
):
    import sys

    import paper_lens.answering as answering

    class TrackedIndex(Index):
        closed = 0

        def close(self):
            self.closed += 1

    class TrackedProvider:
        closed = 0

        async def close(self):
            self.closed += 1
            if provider_close_fails:
                raise RuntimeError("Provider cleanup failed")

    def broken_service(*args, **kwargs):
        raise RuntimeError("Answer service initialization failed")

    index, provider = TrackedIndex(), TrackedProvider()
    monkeypatch.setitem(
        sys.modules,
        "paper_lens.retrieval",
        SimpleNamespace(RetrievalIndex=lambda database: index),
    )
    monkeypatch.setattr(answering, "LazyCopilotProvider", lambda: provider)
    monkeypatch.setattr(answering, "AnswerService", broken_service)
    database = paths / "index.sqlite"
    database.touch()
    cases = write_cases(paths, [case()])
    result = main(
        [
            "generation",
            "--database",
            str(database),
            "--cases",
            str(cases),
            "--output",
            str(paths / "generation-cleanup"),
            "--model",
            "explicit",
            "--enable-live",
        ]
    )
    assert result == (2 if provider_close_fails else 1)
    assert index.closed == provider.closed == 1
    capsys.readouterr()


def test_cli_returns_nonzero_on_index_failure(paths, capsys):
    cases = write_cases(paths, [case()])
    assert (
        main(
            [
                "retrieval",
                "--database",
                str(paths / "missing"),
                "--cases",
                str(cases),
                "--output",
                str(paths / "cli"),
                "--modes",
                "bm25",
            ]
        )
        == 1
    )
    assert '"errors": 1' in capsys.readouterr().out


def test_generation_cli_defaults_to_frozen_bm25_and_respects_explicit_mode(
    paths, monkeypatch, capsys
):
    import paper_lens.evaluation as module

    captured = []

    async def fake_evaluate(**options):
        captured.append(options["modes"])
        return {"by_mode": {options["modes"][0]: {"errors": 0}}}

    monkeypatch.setattr(module, "evaluate", fake_evaluate)
    # A missing database takes the startup-error path before any provider call.
    arguments = [
        "generation",
        "--database",
        str(paths / "absent.sqlite"),
        "--cases",
        str(paths / "unused.jsonl"),
        "--output",
        str(paths / "unused"),
        "--model",
        "explicit",
        "--enable-live",
    ]
    assert module.main(arguments) == 0
    assert module.main([*arguments, "--mode", "dense"]) == 0
    assert captured == [("bm25",), ("dense",)]
    capsys.readouterr()


def test_partial_results_durable_and_protected(paths):
    writer = RunWriter(paths / "partial", {"started": True})
    writer.append({"case_id": "retained"})
    assert json.loads((paths / "partial" / "results.jsonl").read_text())["case_id"] == "retained"
    writer.stream.close()
    with pytest.raises(FileExistsError):
        RunWriter(paths / "partial", {})


def test_strict_cases_and_empty_split(paths):
    path = paths / "cases.jsonl"
    path.write_text(case().model_dump_json() + "\n" + case().model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case"):
        load_cases(path, "dev")
    path.write_text(case().model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="No cases"):
        load_cases(path, "test")
    path.write_text('{"id":"a", "id":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_cases(path, "dev")


@pytest.mark.asyncio
async def test_generation_failure_confusion_and_receipts(paths):
    cases = write_cases(
        paths,
        [
            case(),
            case(id="unanswerable", answerable=False, evidence=[]),
            case(id="broken", question="fail"),
        ],
    )

    class Service:
        async def answer(self, question, paper_ids):
            assert paper_ids is None
            if question == "fail":
                raise InferenceError("provider_failed", "failure", receipt={"credits": 3})
            return answer(status="insufficient_evidence")

    output = paths / "generation"
    summary = await evaluate(
        database="unused",
        cases_path=cases,
        output=output,
        index=Index(),
        service=Service(),
        model="requested",
        task="generation",
        enable_live=True,
    )
    group = summary["by_mode"]["bm25"]
    assert group["answerability"]["fn"] == 1
    assert group["answerability"]["tn"] == 1
    assert group["answerability"]["failed_answerable"] == 1
    assert group["answerability"]["abstention_precision"]["value"] == 0.5
    assert group["answerability"]["answer_recall"]["denominator"] == 2
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert rows[-1]["error"]["receipt"]["credits"] == 3
    assert rows[0]["result"]["receipt"]["observed_model"] == "actual"
    assert group["mechanical_citation_resolution"]["value"] == 1


@pytest.mark.asyncio
async def test_generation_requires_enablement_before_creating_output(paths):
    cases = write_cases(paths, [case()])
    for model, enabled in [("explicit", False), ("auto", True), (None, True)]:
        with pytest.raises(ValueError, match="Generation requires"):
            await evaluate(
                database="unused",
                cases_path=cases,
                output=paths / "denied",
                task="generation",
                model=model,
                enable_live=enabled,
            )
    assert not (paths / "denied").exists()


def test_percentiles_and_failure_denominators():
    assert percentile([4, 1, 2, 3], 0.5) == 2.5
    assert percentile([4, 1, 2, 3], 0.95) == pytest.approx(3.85)
    assert percentile([float("inf"), float("nan"), -1], 0.95) is None
    assert aggregate([])["latency_seconds"]["p50"] is None


@pytest.mark.asyncio
async def test_ai_judge_source_binding_schema_and_receipt():
    class Provider:
        quote = "first passage"

        async def generate(self, request):
            assert request.model == "judge-explicit"
            assert "reference_points" in request.user
            value = {
                "claims": [
                    {"supported": True, "chunk_id": "c1", "quote": self.quote, "reason": "entails"}
                ],
                "point_coverage": [True],
            }
            return SimpleNamespace(text=json.dumps(value), receipt={"credits": 1})

    provider = Provider()
    result = await judge_answer(provider, "judge-explicit", case(), answer())
    assert result["expert_verified"] is False
    assert result["receipt"]["credits"] == 1
    provider.quote = "fabricated"
    with pytest.raises(InferenceError, match="quote does not resolve") as failure:
        await judge_answer(provider, "judge-explicit", case(), answer())
    assert failure.value.receipt["credits"] == 1


@pytest.mark.asyncio
async def test_none_forces_call_with_same_prompt_without_gold(paths):
    from paper_lens.answering import SYSTEM

    cases = write_cases(paths, [case(expected_points=["SECRET_REFERENCE_POINT"])])

    class Provider:
        calls = 0

        async def generate(self, request):
            self.calls += 1
            assert request.system == SYSTEM
            assert json.loads(request.user)["evidence"] == []
            assert "SECRET_REFERENCE_POINT" not in request.user
            draft = AnswerDraft(status="insufficient_evidence", missing_evidence="No sources.")
            return SimpleNamespace(
                parsed=draft.model_dump(),
                text=draft.model_dump_json(),
                receipt={"observed_model": "actual", "credits": 2},
            )

    provider = Provider()
    summary = await evaluate(
        database="unused",
        cases_path=cases,
        output=paths / "none",
        task="generation",
        modes=("none",),
        provider=provider,
        index=Index(),
        model="explicit",
        enable_live=True,
    )
    assert provider.calls == 1
    assert summary["by_mode"]["none"]["completed"] == 1
    row = json.loads((paths / "none" / "results.jsonl").read_text())
    assert row["result"]["sources"] == []
    assert row["result"]["receipt"]["calls"][0]["credits"] == 2


@pytest.mark.asyncio
async def test_oracle_uses_only_real_chunks_and_unchanged_answer_service(paths):
    import sqlite3
    from contextlib import closing

    from paper_lens.answering import SYSTEM

    database = paths / "oracle.sqlite"
    chunks = [hit(), hit("c2", "p2", "second passage")]
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY, payload TEXT)")
        connection.executemany(
            "INSERT INTO chunks VALUES (?,?)",
            [(h.chunk.id, h.chunk.model_dump_json()) for h in chunks],
        )
    assert len(oracle_hits(database, case())) == 2
    with pytest.raises(ValueError, match="cannot be covered"):
        oracle_hits(database, case(scope_paper_ids=["p1"]))
    with pytest.raises(ValueError, match="cannot be covered"):
        oracle_hits(database, case(evidence=[{"paper_id": "p1", "quote": "not in corpus"}]))
    cases = write_cases(paths, [case(expected_points=["SECRET_REFERENCE_POINT"])])

    class Provider:
        async def generate(self, request):
            from paper_lens.grounding import REVIEW_SYSTEM

            if request.system == REVIEW_SYSTEM:
                payload = json.loads(request.user)
                return SimpleNamespace(
                    parsed={
                        "decision": "supported",
                        "answer": payload["draft"],
                        "issues": [],
                        "sufficiency": {
                            "requirements_complete": True,
                            "coverage_reason": "Both fixture sources address the question.",
                            "facts": [
                                {
                                    "requirement_id": fact["id"],
                                    "status": "supported",
                                    "claim_indices": [0],
                                    "support": payload["draft"]["claims"][0]["support"],
                                    "reason": "The fixture sources directly support the answer.",
                                }
                                for fact in payload["requested_facts"]
                            ],
                            "short_answer": {
                                "status": "supported",
                                "claim_indices": [0],
                                "reason": "The fixture short answer follows its claim.",
                            },
                        },
                    },
                    receipt={"credits": 1},
                )
            assert request.system == SYSTEM
            assert "SECRET_REFERENCE_POINT" not in request.user
            evidence = json.loads(request.user)["evidence"]
            assert {item["id"] for item in evidence} == {"c1", "c2"}
            draft = AnswerDraft(
                status="answered",
                claims=[
                    Claim(
                        text="Supported statement",
                        citations=["c1", "c2"],
                        support=[
                            {"chunk_id": item["id"], "quote": item["text"]} for item in evidence
                        ],
                    ),
                ],
                short_answer="Supported statement",
            )
            return SimpleNamespace(
                parsed={
                    **draft.model_dump(),
                    "claims": [
                        {
                            **draft.model_dump()["claims"][0],
                            "requirement_ids": ["request-1"],
                        }
                    ],
                    "requested_facts": [
                        {
                            "id": "request-1",
                            "question_quote": json.loads(request.user)["question"],
                            "request": json.loads(request.user)["question"],
                            "conditions": [],
                        }
                    ],
                },
                text=draft.model_dump_json(),
                receipt={"credits": 1},
            )

    summary = await evaluate(
        database=database,
        cases_path=cases,
        output=paths / "oracle",
        task="generation",
        modes=("oracle",),
        provider=Provider(),
        index=Index(chunks),
        model="explicit",
        enable_live=True,
    )
    assert summary["by_mode"]["oracle"]["completed"] == 1
    assert summary["by_mode"]["oracle"]["mechanical_citation_resolution"]["value"] == 1


def write_answers(directory, rows):
    path = directory / "answers.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def generation_observation(identifier, question="Compare methods?", error=None):
    result = answer().model_copy(update={"query": question})
    return {
        "case_id": identifier,
        "task": "generation",
        "mode": "hybrid",
        "error": error,
        "result": result.model_dump(mode="json") if error is None else None,
    }


class JudgeProvider:
    def __init__(self, fail_question=None, quote="first passage"):
        self.fail_question = fail_question
        self.quote = quote
        self.calls = []

    async def generate(self, request):
        question = json.loads(request.user)["question"]
        self.calls.append(question)
        if question == self.fail_question:
            raise InferenceError("judge_provider", "failed", receipt={"credits": 4})
        value = {
            "claims": [
                {
                    "supported": True,
                    "chunk_id": "c1",
                    "quote": self.quote,
                    "reason": "AI support judgment",
                }
            ],
            "point_coverage": [True],
        }
        return SimpleNamespace(
            text=json.dumps(value),
            receipt={
                "requested_model": request.model,
                "observed_model": "actual-judge",
                "credits": 2,
            },
        )


@pytest.mark.asyncio
async def test_durable_judge_counts_generation_failures_and_missing_observations(paths):
    cases = write_cases(
        paths,
        [
            case(id="good"),
            case(id="judge-failed", question="fail"),
            case(id="generation-failed"),
            case(id="missing"),
        ],
    )
    observations = [
        generation_observation(
            "generation-failed",
            error={
                "type": "ProviderError",
                "message": "failed",
                "receipt": {"credits": 3},
            },
        ),
        generation_observation("judge-failed", question="fail"),
        generation_observation("good"),
    ]
    answers = write_answers(paths, observations)
    provider = JudgeProvider(fail_question="fail")
    output = paths / "judgments"
    summary = await evaluate_judgments(
        cases_path=cases,
        answers_path=answers,
        output=output,
        model="explicit",
        split="dev",
        enable_live=True,
        provider=provider,
    )
    assert provider.calls == ["Compare methods?", "fail"]  # Frozen order, not answer order.
    overall = summary["overall"]
    assert overall["attempted"] == 4
    assert overall["judged"] == 1
    assert overall["errors"] == 3
    assert overall["claim_support_proxy_judged_only"] == {
        "numerator": 1,
        "denominator": 1,
        "value": 1,
    }
    assert overall["expected_points_in_unjudged_cases"] == 3
    assert overall["known_claims_in_unjudged_cases"] == 1
    assert overall["unjudged_cases_unknown_claim_count"] == 2
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [row["case_id"] for row in rows] == [
        "good",
        "judge-failed",
        "generation-failed",
        "missing",
    ]
    assert rows[0]["receipt"]["observed_model"] == "actual-judge"
    assert rows[0]["quality_category"] == "passed_supported_complete"
    assert rows[1]["receipt"]["credits"] == 4
    assert rows[2]["receipt"]["credits"] == 3
    assert all(row["ai_proxy"] and not row["expert_verified"] for row in rows)
    assert (
        summary["overall"]["case_quality_accounting"]["category_counts"][
            "execution_or_judge_failure"
        ]
        == 3
    )
    assert rows[0]["annotation"]["reviewed_by_human"] is False
    assert summary["metadata"]["answers_sha256"]
    assert summary["metadata"]["cases_sha256"]
    assert summary["metadata"]["protocol_sha256"]
    retained = (output / "results.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        await evaluate_judgments(
            cases_path=cases,
            answers_path=answers,
            output=output,
            model="explicit",
            split="dev",
            enable_live=True,
            provider=provider,
        )
    assert (output / "results.jsonl").read_bytes() == retained
    limited_provider = JudgeProvider()
    limited = await evaluate_judgments(
        cases_path=cases,
        answers_path=answers,
        output=paths / "limited-judgments",
        model="explicit",
        split="dev",
        enable_live=True,
        limit_count=1,
        provider=limited_provider,
    )
    assert limited_provider.calls == ["Compare methods?"]
    assert limited["overall"]["attempted"] == limited["overall"]["judged"] == 1


@pytest.mark.asyncio
async def test_judge_alignment_and_invalid_rubric_preserve_receipts(paths):
    cases = write_cases(paths, [case(id="mismatched"), case(id="invalid-rubric")])
    answers = write_answers(
        paths,
        [
            generation_observation("mismatched", question="Some different question"),
            generation_observation("invalid-rubric"),
        ],
    )
    provider = JudgeProvider(quote="fabricated quote")
    output = paths / "invalid-judgments"
    summary = await evaluate_judgments(
        cases_path=cases,
        answers_path=answers,
        output=output,
        model="explicit",
        split="dev",
        enable_live=True,
        provider=provider,
    )
    assert provider.calls == ["Compare methods?"]
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert rows[0]["status"] == "alignment_failed"
    assert "result.query differ" in rows[0]["error"]["message"]
    assert rows[1]["status"] == "judge_failed"
    assert rows[1]["receipt"]["credits"] == 2
    assert "fabricated quote" in rows[1]["judge_response_text"]
    assert summary["overall"]["claim_support_proxy_judged_only"]["value"] is None
    assert summary["overall"]["case_judgment_coverage"]["value"] == 0


def test_judge_cli_requires_live_gate_without_database(paths, capsys):
    cases = write_cases(paths, [case()])
    answers = write_answers(paths, [generation_observation("q1")])
    assert (
        main(
            [
                "judge",
                "--cases",
                str(cases),
                "--answers",
                str(answers),
                "--output",
                str(paths / "denied-judge"),
                "--split",
                "dev",
                "--model",
                "explicit",
            ]
        )
        == 2
    )
    assert "enable-live" in capsys.readouterr().err
    assert not (paths / "denied-judge").exists()
