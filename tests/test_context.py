import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from paper_lens.context import gather_evidence, needs_plan, planning_reason, select_evidence
from paper_lens.inference import InferenceError
from paper_lens.models import Chunk, RetrievalResult, SearchHit


def hit(identifier, paper, text=None, reading_order=None):
    return SearchHit(
        chunk=Chunk(
            id=identifier,
            paper_id=paper,
            title=paper,
            text=text or f"{identifier} reports a distinct experimental measurement.",
            section="Results / paragraph 1",
            source_url="https://example.org/paper",
        ),
        score=1,
        reading_order=reading_order,
    )


def test_intent_reservations_recover_comparison_subject_from_dominant_paper():
    dominant = [hit(f"a-{i}", "a") for i in range(12)]
    other = hit("b-1", "b", "The second method uses a held-out evaluation set.")
    selected, trace = select_evidence([dominant + [other], dominant, [other]])
    assert other in selected
    assert len(selected) == 8
    assert trace["ranking_selected_counts"][1] == 1


def test_missing_comparison_subject_still_gets_an_independent_search_plan():
    assert needs_plan(
        "Compare method A and method B on their reported accuracy.",
        [hit("only-a", "a")],
    )
    assert not needs_plan("What was the test accuracy?", [hit("only-a", "a")])


def test_agentic_route_reason_is_explicit_and_bounded():
    assert planning_reason("Compare both papers.", [hit("a", "a")]) == "explicit_comparison"
    assert (
        planning_reason("What was reported?", [hit("a", "a")], ["a", "b"])
        == "multiple_selected_papers"
    )
    assert planning_reason("What was reported?", [hit("a", "a")]) is None


def test_repeated_passages_do_not_displace_distinct_evidence():
    original = hit("a", "p", "red blue green yellow orange purple white black")
    duplicate = hit("b", "p", "red blue green yellow orange\npurple white black")
    distinct = hit("c", "p", "A different result on another held-out dataset.")
    selected, trace = select_evidence([[original, duplicate, distinct]], limit=2)
    assert [item.chunk.id for item in selected] == ["a", "c"]
    assert trace["overlap_dropped_ids"] == ["b"]


def test_similar_experiments_keep_distinct_measurements_and_conditions():
    original = hit("a", "p", "The model reaches 95 percent accuracy on the validation split.")
    different_value = hit(
        "b", "p", "The model reaches 94 percent accuracy on the validation split."
    )
    different_split = hit("c", "p", "The model reaches 95 percent accuracy on the test split.")
    selected, trace = select_evidence([[original, different_value, different_split]], limit=3)
    assert selected == [original, different_value, different_split]
    assert trace["overlap_dropped_ids"] == []


def test_answer_bearing_neighbor_replaces_lowest_ranked_selected_passage():
    selected = [
        hit("paper:p0010:0", "paper", "General introduction."),
        hit("paper:p0018:0", "paper", "The experiment setup is described."),
        hit("paper:p0030:0", "paper", "Long unrelated analysis. " * 10),
    ]
    neighbor = hit(
        "paper:p0019:0",
        "paper",
        "In this chapter, we apply an ensemble for aspect extraction.",
    )
    result, trace = select_evidence(
        [[*selected, neighbor]],
        query="What aspect extraction method does the paper use?",
        limit=3,
    )
    assert neighbor in result
    assert trace["neighbor_promoted_ids"] == ["paper:p0019:0"]
    assert trace["neighbor_replaced_ids"] == ["paper:p0030:0"]


def test_topical_neighbor_without_new_query_terms_or_contribution_is_not_promoted():
    selected = [
        hit("paper:p0010:0", "paper", "Aspect extraction method overview."),
        hit("paper:p0018:0", "paper", "The experiment setup is described."),
    ]
    neighbor = hit("paper:p0019:0", "paper", "A nearby paragraph with generic discussion.")
    result, trace = select_evidence(
        [[*selected, neighbor]],
        query="What aspect extraction method is used?",
        limit=2,
    )
    assert neighbor not in result
    assert trace["neighbor_promoted_ids"] == []


def test_neighbor_does_not_displace_stronger_selected_answer_signal():
    selected = [
        hit(
            "paper:p0005:0",
            "paper",
            "We propose a model that uses sentence-level supervision.",
        ),
        hit("paper:p0018:0", "paper", "The experiment setup is described."),
        hit("paper:p0030:0", "paper", "Long unrelated discussion. " * 20),
    ]
    neighbor = hit(
        "paper:p0019:0",
        "paper",
        "We assume one event while discussing a different extraction task.",
    )
    result, trace = select_evidence(
        [[*selected, neighbor]],
        query="Do they assume sentence-level supervision?",
        limit=3,
    )
    assert selected[0] in result
    assert trace["neighbor_replaced_ids"] == ["paper:p0030:0"]


def test_hashed_pdf_chunks_use_explicit_reading_order_for_neighbor_promotion():
    selected = [
        hit("a1b2c3", "paper", "General introduction.", reading_order=0),
        hit("d4e5f6", "paper", "Experiment setup.", reading_order=8),
        hit("deadbeef", "paper", "Long unrelated discussion. " * 20, reading_order=20),
    ]
    neighbor = hit(
        "012345",
        "paper",
        "We define interpretive bias as a probability distribution over types.",
        reading_order=9,
    )
    result, trace = select_evidence(
        [[*selected, neighbor]],
        query="Which interpretive biases are analyzed?",
        limit=3,
    )
    assert neighbor in result
    assert trace["neighbor_promoted_ids"] == ["012345"]


def test_neighbor_promotion_is_disabled_for_multi_paper_contexts():
    selected = [
        hit("a:p0010:0", "a", "Long unrelated discussion. " * 20),
        hit("b:p0010:0", "b", "The second paper reports its result."),
    ]
    neighbor = hit(
        "a:p0011:0",
        "a",
        "We define the requested method with direct evidence.",
    )
    result, trace = select_evidence(
        [[*selected, neighbor]],
        query="Compare the requested methods in both papers.",
        limit=2,
    )
    assert result == selected
    assert trace["neighbor_promoted_ids"] == []


def test_contiguous_window_atomically_fills_same_section_hole():
    selected = [
        hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10),
        hit("paper:p0013:0", "paper", "Right boundary.", reading_order=13),
        hit("paper:p0020:0", "paper", "Long replaceable discussion. " * 8, reading_order=20),
        hit("paper:p0021:0", "paper", "Long replaceable appendix. " * 8, reading_order=21),
    ]
    missing = [
        hit("paper:p0011:0", "paper", "First contiguous result.", reading_order=11),
        hit("paper:p0012:0", "paper", "Second contiguous result.", reading_order=12),
    ]
    result, trace = select_evidence([[*selected, *missing]], limit=4)
    assert {item.chunk.id for item in result} == {
        "paper:p0010:0",
        "paper:p0011:0",
        "paper:p0012:0",
        "paper:p0013:0",
    }
    assert trace["window_promoted_ids"] == ["paper:p0012:0", "paper:p0011:0"]
    assert trace["window_replaced_ids"] == ["paper:p0021:0", "paper:p0020:0"]


def test_contiguous_window_is_not_partially_applied_when_bytes_do_not_fit():
    selected = [
        hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10),
        hit("paper:p0013:0", "paper", "Right boundary.", reading_order=13),
        hit("paper:p0020:0", "paper", "Only one long replaceable passage. " * 8, reading_order=20),
        hit("paper:p0021:0", "paper", "tiny", reading_order=21),
    ]
    missing = [
        hit(
            "paper:p0011:0",
            "paper",
            "First missing passage is moderately long.",
            reading_order=11,
        ),
        hit(
            "paper:p0012:0",
            "paper",
            "Second missing passage is also moderately long.",
            reading_order=12,
        ),
    ]
    result, trace = select_evidence([[*selected, *missing]], limit=4)
    assert result == selected
    assert trace["window_promoted_ids"] == []
    assert trace["window_replaced_ids"] == []


def test_contiguous_window_does_not_remove_neighbor_promotion():
    selected = [
        hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10),
        hit("paper:p0012:0", "paper", "Right boundary.", reading_order=12),
        hit("paper:p0030:0", "paper", "Long replaceable discussion. " * 8, reading_order=30),
    ]
    window = hit("paper:p0011:0", "paper", "A generic connecting result.", reading_order=11)
    neighbor = hit(
        "paper:p0014:0",
        "paper",
        "We define the requested method with direct evidence.",
        reading_order=14,
    )
    result, trace = select_evidence(
        [[*selected, window, neighbor]],
        query="What requested method is defined?",
        limit=3,
    )
    assert neighbor in result
    assert window not in result
    assert trace["neighbor_promoted_ids"] == [neighbor.chunk.id]
    assert trace["window_promoted_ids"] == []


def test_contiguous_window_does_not_fall_through_to_weaker_window():
    selected = [
        hit("paper:p0010:0", "paper", "First left boundary.", reading_order=10),
        hit("paper:p0013:0", "paper", "First right boundary.", reading_order=13),
        hit("paper:p0020:0", "paper", "Second left boundary.", reading_order=20),
        hit("paper:p0022:0", "paper", "Second right boundary.", reading_order=22),
        hit("paper:p0030:0", "paper", "Replaceable discussion. " * 4, reading_order=30),
        hit("paper:p0031:0", "paper", "Replaceable appendix. " * 4, reading_order=31),
    ]
    infeasible = [
        hit("paper:p0011:0", "paper", "Very large result. " * 30, reading_order=11),
        hit("paper:p0012:0", "paper", "Another very large result. " * 30, reading_order=12),
    ]
    feasible = hit("paper:p0021:0", "paper", "Compact result.", reading_order=21)
    result, trace = select_evidence([[*selected, *infeasible, feasible]], limit=6)
    assert feasible not in result
    assert all(candidate not in result for candidate in infeasible)
    assert trace["window_promoted_ids"] == []


def test_required_comparison_papers_receive_a_slot_when_candidates_exist():
    dominant = [hit(f"a-{number}", "a") for number in range(30)]
    minority = hit("b-answer", "b")
    selected, _ = select_evidence([[*dominant, minority]], limit=24, required_papers={"a", "b"})
    assert len(selected) == 24
    assert minority in selected


def test_changed_source_across_queries_is_not_merged():
    with pytest.raises(InferenceError, match="changed"):
        select_evidence([[hit("same", "p")], [hit("same", "p", "Changed source text")]])


@pytest.mark.parametrize(
    "scope,limit",
    [(None, 8), (["a"], 12), (["a", "a"], 12), (["a", "b"], 24), (["a", "b", "c", "d"], 24)],
)
async def test_context_budget_scales_with_distinct_explicit_sources_for_the_flat_control(
    scope, limit
):
    class Index:
        def retrieve(self, _query, **options):
            assert options["limit"] == limit
            sources = sorted(set(options["paper_ids"] or ["a"]))
            return RetrievalResult(
                hits=[
                    hit(f"{paper}-{n}", paper, f"needle{n} source{paper} unique{n}")
                    for n in range(24)
                    for paper in sources
                ][: options["limit"]]
            )

    result = await gather_evidence(
        Index(),
        "Requested findings",
        mode="dense",
        paper_ids=scope,
        pipeline="flat",
        call=None,
        model="fixture",
    )
    assert len(result.hits) == limit
    assert result.trace["context_passage_limit"] == limit


@pytest.mark.parametrize("invented_scope", ["invented", "outside-user-scope"])
async def test_planner_cannot_invent_source_ids_or_escape_user_scope(invented_scope):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[hit("a", "allowed"), hit("b", "outside-user-scope")])

    async def call(_phase, request):
        assert "reference_answers" not in request.user
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": "method A", "paper_id": invented_scope}],
            }
        )

    with pytest.raises(InferenceError, match="scope"):
        await gather_evidence(
            Index(),
            "Compare these two methods and their measured results.",
            mode="bm25",
            paper_ids=["allowed"],
            pipeline="adaptive",
            call=call,
            model="test",
        )


async def test_bounded_planner_preserves_explicit_scope_and_uses_no_gold_labels():
    class Index:
        calls = []

        def retrieve(self, query, **options):
            self.calls.append((query, options))
            return RetrievalResult(
                hits=[hit("a", "allowed-a"), hit("b", "allowed-b")], trace={"mode": options["mode"]}
            )

    async def call(phase, request):
        assert phase == "plan"
        payload = json.loads(request.user)
        assert set(payload) == {"question", "sources", "initial_previews"}
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "method A accuracy", "paper_id": "allowed-a"},
                    {"query": "method B accuracy", "paper_id": None},
                ],
            }
        )

    index = Index()
    result = await gather_evidence(
        index,
        "Compare method A and method B.",
        mode="hybrid",
        paper_ids=["allowed-a", "allowed-b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert len(index.calls) == 3
    assert index.calls[1][1]["paper_ids"] == ["allowed-a"]
    assert index.calls[2][1]["paper_ids"] == ["allowed-a", "allowed-b"]
    assert result.trace["selection"]["selected_per_paper"] == {"allowed-a": 1, "allowed-b": 1}


async def test_cancelled_snapshot_acquisition_releases_late_borrow():
    started, release, closed = threading.Event(), threading.Event(), threading.Event()

    class Index:
        def snapshot(self):
            started.set()
            assert release.wait(5)
            return SimpleNamespace(close=closed.set)

    task = asyncio.create_task(
        gather_evidence(
            Index(),
            "question",
            mode="bm25",
            paper_ids=None,
            pipeline="flat",
            call=None,
            model="test",
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)


async def test_hybrid_reserves_minority_branch_evidence_for_each_comparison_subject():
    papers = {}
    for paper, branch in (("a", "bm25"), ("b", "dense")):
        generic = [hit(f"{paper}-generic-{n}", paper) for n in range(6)]
        for number, item in enumerate(generic):
            item.scores = {"bm25": 10 - number, "dense": 10 - number}
        rare = hit(f"{paper}-answer", paper)
        rare.scores = {branch: 100}
        papers[paper] = [*generic, rare]

    class Index:
        def retrieve(self, _query, **options):
            selected = options["paper_ids"] or ["a", "b"]
            return RetrievalResult(
                hits=[item for paper in selected for item in papers[paper]],
                trace={"mode": "hybrid"},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "First requested property?", "paper_id": "a"},
                    {"query": "Second requested property?", "paper_id": "b"},
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "Compare these two papers.",
        mode="hybrid",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert {"a-answer", "b-answer"} <= {item.chunk.id for item in result.hits}
    assert len(result.hits) == 14
    assert result.trace["selection"]["discovery_ranking_in_fusion"] is False


async def test_explicit_scope_supplies_catalog_subject_missing_from_initial_ranking():
    class Index:
        def retrieve(self, _query, **options):
            paper = "b" if options["paper_ids"] == ["b"] else "a"
            return RetrievalResult(hits=[hit(paper, paper)])

        def list_papers(self, **_options):
            return [SimpleNamespace(id=paper, title=paper) for paper in ("a", "b")]

    async def call(_phase, request):
        assert {item["paper_id"] for item in json.loads(request.user)["sources"]} == {"a", "b"}
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "First property?", "paper_id": "a"},
                    {"query": "Second property?", "paper_id": "b"},
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "Compare both papers.",
        mode="bm25",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert {item.chunk.paper_id for item in result.hits} == {"a", "b"}


async def test_empty_scoped_intent_gets_one_deterministic_corrective_lookup():
    calls = []
    scoped_b_calls = 0

    class Index:
        def retrieve(self, query, **options):
            nonlocal scoped_b_calls
            calls.append((query, options["paper_ids"]))
            if options["paper_ids"] == ["b"]:
                scoped_b_calls += 1
                if scoped_b_calls == 2:
                    return RetrievalResult(hits=[hit("b-corrected", "b")], trace={"mode": "bm25"})
                return RetrievalResult(hits=[], trace={"mode": "bm25"})
            return RetrievalResult(hits=[hit("a", "a")], trace={"mode": "bm25"})

        def list_papers(self, **_options):
            return [SimpleNamespace(id=paper, title=paper) for paper in ("a", "b")]

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "First result?", "paper_id": "a"},
                    {"query": "Second result?", "paper_id": "b"},
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "Compare both papers.",
        mode="bm25",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert calls.count(("Second result?", ["b"])) == 2
    assert ("Compare both papers.", ["b"]) not in calls
    assert {item.chunk.paper_id for item in result.hits} == {"a", "b"}
    assert result.trace["route"]["kind"] == "planned_retrieval"
    assert result.trace["corrective_retrieval"] == [
        {
            "reason": "empty_scoped_intent",
            "paper_id": "b",
            "query": "Second result?",
            "mode": "bm25",
            "trace": {"mode": "bm25"},
        }
    ]
    assert result.trace["evidence_gate"]["passed"]


@pytest.mark.parametrize(
    "scope_b,expected_query",
    [
        (True, "Second result?"),
        (False, "Compare both papers."),
    ],
)
async def test_missing_selected_paper_correction_uses_scoped_intent_or_question(
    scope_b, expected_query
):
    calls = []
    correction_calls = 0

    class Index:
        def retrieve(self, query, **options):
            nonlocal correction_calls
            calls.append((query, options["paper_ids"]))
            if options["paper_ids"] == ["b"]:
                correction_calls += 1
                if scope_b and correction_calls == 1:
                    return RetrievalResult(hits=[hit("wrong-paper", "a")], trace={"mode": "bm25"})
                return RetrievalResult(hits=[hit("b-corrected", "b")], trace={"mode": "bm25"})
            return RetrievalResult(hits=[hit("a", "a")], trace={"mode": "bm25"})

        def list_papers(self, **_options):
            return [SimpleNamespace(id=paper, title=paper) for paper in ("a", "b")]

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "First result?", "paper_id": "a"},
                    {
                        "query": "Second result?",
                        "paper_id": "b" if scope_b else None,
                    },
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "Compare both papers.",
        mode="bm25",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert calls.count((expected_query, ["b"])) == (2 if scope_b else 1)
    assert result.trace["corrective_retrieval"] == [
        {
            "reason": "missing_selected_paper",
            "paper_id": "b",
            "query": expected_query,
            "mode": "bm25",
            "trace": {"mode": "bm25"},
        }
    ]
    assert result.trace["evidence_gate"]["passed"]
