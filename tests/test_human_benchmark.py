import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from paper_lens.benchmarks import human_retrieval_metrics, load_human_cases, sha256
from paper_lens.context import gather_evidence
from paper_lens.models import Chunk, SearchHit
from paper_lens.quality import answer_score, import_corpus, summarize, verify_benchmark_corpus
from paper_lens.retrieval import RetrievalIndex, connect

ROOT = Path(__file__).parents[1] / "eval" / "human-v1"


def comparison_fixture(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "compare_quality", ROOT.parents[1] / "tools" / "compare-quality.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    directories = []
    for pipeline, values in (("flat", [1, None]), ("adaptive", [1, 1])):
        directory = tmp_path / pipeline
        directory.mkdir()
        manifest = {
            "cases_sha256": "fixture",
            "corpus": {"signature": "fixture"},
            "sources": {"quality.py": "fixture"},
            "config": {
                "case_ids": ["one", "two"],
                "pipeline": pipeline,
                "model": "fixture",
                "review_model": "fixture",
                "mode": "dense",
                "split": "dev",
            },
        }
        (directory / "manifest.json").write_text(json.dumps(manifest), "utf-8")
        rows = [
            {
                "case_id": key,
                "dataset": "fixture",
                "task": "generation",
                "retrieval_limit": 8,
                "metrics": {
                    "answerable": True,
                    "predicted_answerable": value is not None,
                    "resolved_citation_references": 0,
                    "citation_references": 0,
                    **({"answer_token_f1": value} if value is not None else {}),
                },
                "error": {"code": "timeout"} if value is None else None,
                "result": {"answer": {"status": "answered"}} if value is not None else None,
                "elapsed_seconds": 1,
            }
            for key, value in zip(("one", "two"), values, strict=True)
        ]
        (directory / "results.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", "utf-8"
        )
        directories.append(directory)
    return module, directories


def test_paired_comparison_keeps_failures_and_case_pairing(tmp_path):
    module, directories = comparison_fixture(tmp_path)
    report = module.compare(*directories, repetitions=500)
    metric = report["metrics"]["answer_token_f1"]
    assert metric["cases"] == 2
    assert metric["control_mean"] == 0.5
    assert metric["candidate_mean"] == 1
    assert metric["candidate_minus_control"] == 0.5
    assert metric["paired_bootstrap_95_percentile_interval"] == [0, 1]
    assert report["control"]["summary"]["errors"] == 1


@pytest.mark.parametrize("drift", ["corpus", "incomplete"])
def test_paired_comparison_rejects_unmatched_inputs(tmp_path, drift):
    module, directories = comparison_fixture(tmp_path)
    if drift == "corpus":
        path = directories[1] / "manifest.json"
        value = json.loads(path.read_text("utf-8"))
        value["corpus"]["signature"] = "changed"
        path.write_text(json.dumps(value), "utf-8")
    else:
        path = directories[1] / "results.jsonl"
        path.write_text(path.read_text("utf-8").splitlines()[0] + "\n", "utf-8")
    with pytest.raises(ValueError):
        module.compare(*directories, repetitions=500)


def test_frozen_human_benchmark_has_disjoint_source_families_and_original_labels():
    manifest = json.loads((ROOT / "manifest.json").read_text("utf-8"))
    assert sha256(ROOT / "cases.jsonl") == manifest["files"]["cases.jsonl"]
    dev, test = (load_human_cases(ROOT / "cases.jsonl", split) for split in ("dev", "test"))
    assert (len(dev), len(test)) == (50, 70)
    assert all(case.annotation.reviewed_by_human for case in dev + test)
    dev_sources = {
        source for case in dev for source in case.paper_ids + (case.scope_paper_ids or [])
    }
    test_sources = {
        source for case in test for source in case.paper_ids + (case.scope_paper_ids or [])
    }
    assert not dev_sources & test_sources
    assert all(case.evidence_groups for case in dev + test if case.answerable)


def test_human_reference_f1_preserves_numeric_differences():
    assert answer_score("Yes.", ["yes"])["answer_token_f1"] == 1
    assert answer_score("87 percent", ["99 percent"])["answer_token_f1"] == 0.5
    assert answer_score("The transformer", ["a transformer"])["answer_exact_match"] == 1


def test_scoped_human_source_coverage_uses_the_actual_sixteen_passage_cutoff():
    original = next(
        case for case in load_human_cases(ROOT / "cases.jsonl", "dev") if case.answerable
    )
    evidence = [original.evidence[0].model_copy(update={"paper_id": paper}) for paper in ("a", "b")]
    case = original.model_copy(
        update={"paper_ids": ["a", "b"], "evidence": evidence, "evidence_groups": [evidence]}
    )
    hits = [
        SearchHit(
            chunk=Chunk(
                id=str(n),
                paper_id="distractor" if n < 14 else evidence[n - 14].paper_id,
                title="Fixture",
                text="Unjudged" if n < 14 else evidence[n - 14].quote,
                section="Unjudged paragraph" if n < 14 else evidence[n - 14].section or "Evidence",
                source_url="https://example.org/fixture",
            ),
            score=1,
        )
        for n in range(16)
    ]
    metrics = human_retrieval_metrics(case, hits, limit=16)
    assert metrics["all_required_sources_at_16"] == 1
    assert metrics["evidence_recall_at_16"] == 1
    assert "all_required_sources_at_10" not in metrics


def test_quality_errors_remain_in_evidence_and_answerability_denominators():
    cases = load_human_cases(ROOT / "cases.jsonl", "dev")
    positive = next(case for case in cases if case.answerable)
    metrics = {**human_retrieval_metrics(positive, []), "answerable": True}
    summary = summarize(
        [
            {
                "task": "generation",
                "retrieval_limit": 8,
                "metrics": metrics,
                "error": {"code": "timeout"},
                "elapsed_seconds": 1,
            }
        ]
    )
    assert summary["metrics_all_attempts"]["evidence_recall_at_8"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0,
    }
    assert summary["metrics_all_attempts"]["answerability"]["failed_answerable"] == 1


def test_derived_scientific_pairs_are_disjoint_and_honestly_labeled():
    root = ROOT.with_name("human-derived-cross-v1")
    original = load_human_cases(ROOT / "cases.jsonl", "dev") + load_human_cases(
        ROOT / "cases.jsonl", "test"
    )
    dev, test = (load_human_cases(root / "cases.jsonl", split) for split in ("dev", "test"))
    assert len(dev) == len(test) == 10
    sources = [source for case in dev + test for source in case.paper_ids]
    assert len(sources) == len(set(sources)) == 40
    assert not set(sources) & {source for case in original for source in case.paper_ids}
    assert all(not case.annotation.reviewed_by_human for case in dev + test)
    assert all(len(case.paper_ids) == 2 and case.evidence_groups for case in dev + test)


def test_licensed_benchmark_corpus_rebuilds_real_fts_without_fictitious_pdf_pages(tmp_path):
    manifest = json.loads((ROOT / "corpus-manifest.json").read_text("utf-8"))
    assert sha256(ROOT / "corpus.jsonl") == manifest["sha256"]
    database = tmp_path / "benchmark.sqlite"
    import_corpus(ROOT / "corpus.jsonl", database)
    index = RetrievalIndex(database)
    try:
        assert index.stats()["chunks"] == manifest["chunks"]
        hits = index.search("coreference transformer", mode="bm25")
        assert hits
        assert all(hit.chunk.page_start is None and hit.chunk.section for hit in hits)
    finally:
        index.close()
    with pytest.raises(FileExistsError):
        import_corpus(ROOT / "corpus.jsonl", database)


@pytest.mark.parametrize("table", ["papers", "chunks", "chunks_fts"])
def test_quality_rejects_database_drift_from_the_frozen_export(tmp_path, table):
    database = tmp_path / "benchmark.sqlite"
    import_corpus(ROOT / "corpus.jsonl", database)
    identity = verify_benchmark_corpus(database, ROOT / "cases.jsonl")
    assert identity["export_sha256"] == sha256(ROOT / "corpus.jsonl")
    with connect(database) as db:
        db.execute(f"DELETE FROM {table} WHERE rowid=(SELECT min(rowid) FROM {table})")
    with pytest.raises(ValueError, match="differs from its frozen corpus"):
        verify_benchmark_corpus(database, ROOT / "cases.jsonl")


async def test_real_fts_development_quality_gate_replays_observed_gold_free_plans(tmp_path):
    config = json.loads((ROOT.parent / "replay-dev-v1.json").read_text("utf-8"))
    observed = ROOT.parent / config["source_results"]
    assert sha256(observed) == config["source_results_sha256"]
    rows = {
        row["case_id"]: row for row in map(json.loads, observed.read_text("utf-8").splitlines())
    }
    cases = [
        case
        for case in load_human_cases(ROOT / "cases.jsonl", "dev")
        if case.dataset == config["dataset"]
    ]
    assert len(cases) == config["count"]
    database = tmp_path / "quality-gate.sqlite"
    import_corpus(ROOT / "corpus.jsonl", database)
    index = RetrievalIndex(database)
    adaptive, control = [], []
    try:
        for case in cases:
            plan = rows[case.id]["result"]["receipt"]["retrieval"]["plan"]

            async def replay(
                phase, request, validate=None, question=case.question, recorded_plan=plan
            ):
                assert phase == "plan"
                payload = json.loads(request.user)
                assert set(payload) == {
                    "original_question",
                    "resolved_query",
                    "sources",
                    "initial_previews",
                    "frozen_requested_facts",
                }
                assert payload["original_question"] == question
                if validate is not None:
                    validate(recorded_plan)
                return SimpleNamespace(parsed=recorded_plan)

            result = await gather_evidence(
                index,
                case.question,
                mode=config["mode"],
                paper_ids=case.scope_paper_ids,
                pipeline="adaptive",
                call=replay,
                model="recorded-development-plan",
                retrieval_only_replay=True,
            )
            adaptive.append(human_retrieval_metrics(case, result.hits))
            control.append(
                human_retrieval_metrics(
                    case, index.search(case.question, mode=config["mode"], limit=8)
                )
            )
    finally:
        index.close()
    recall = sum(row["evidence_recall_at_8"] for row in adaptive) / len(cases)
    complete = sum(row["all_required_sources_at_8"] for row in adaptive) / len(cases)
    assert recall >= config["minimum_evidence_recall"]
    assert complete >= config["minimum_complete_sources"]
    assert recall >= sum(row["evidence_recall_at_8"] for row in control) / len(cases)
