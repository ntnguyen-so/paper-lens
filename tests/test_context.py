import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from paper_lens.context import (
    _context_window_limit,
    gather_evidence,
    needs_plan,
    planning_reason,
    select_evidence,
)
from paper_lens.inference import InferenceError
from paper_lens.models import Chunk, RetrievalResult, SearchHit, TableStructure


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


def test_multi_paper_window_may_use_a_lower_ranked_bracketed_paragraph():
    left = hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10)
    right = hit("paper:p0012:0", "paper", "Right boundary.", reading_order=12)
    other = hit("other:p0001:0", "other", "Other paper evidence.", reading_order=1)
    fillers = [
        hit(
            f"filler-{number}",
            "paper",
            (f"Long replaceable discussion {number}. " * 8),
        )
        for number in range(24)
    ]
    missing = hit("paper:p0011:0", "paper", "Direct result.", reading_order=11)
    result, trace = select_evidence(
        [[left, right, other, *fillers, missing]], limit=5, comparison=True
    )
    assert missing in result
    assert trace["window_promoted_ids"] == [missing.chunk.id]
    assert other in result
    assert len(result) == 5


def test_multi_paper_window_atomically_fills_four_paragraph_hole():
    left = hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10)
    right = hit("paper:p0015:0", "paper", "Right boundary.", reading_order=15)
    other = hit("other:p0001:0", "other", "Other paper evidence.", reading_order=1)
    fillers = [
        hit(
            f"filler-{number}",
            "paper",
            (f"Long replaceable discussion {number}. " * 8),
        )
        for number in range(24)
    ]
    missing = [
        hit(
            f"paper:p{position:04d}:0",
            "paper",
            f"Contiguous baseline {position}.",
            reading_order=position,
        )
        for position in range(11, 15)
    ]

    result, trace = select_evidence(
        [[left, right, other, *fillers, *missing]],
        limit=8,
        comparison=True,
    )

    assert {item.chunk.id for item in missing} <= {item.chunk.id for item in result}
    assert len(trace["window_promoted_ids"]) == 4
    assert len(result) == 8


def test_multi_paper_window_fills_multiple_small_holes_within_shared_cap():
    anchors = [
        hit("paper:p0010:0", "paper", "First left boundary.", reading_order=10),
        hit("paper:p0012:0", "paper", "First right boundary.", reading_order=12),
        hit("paper:p0020:0", "paper", "Second left boundary.", reading_order=20),
        hit("paper:p0022:0", "paper", "Second right boundary.", reading_order=22),
    ]
    missing = [
        hit("paper:p0011:0", "paper", "First direct result.", reading_order=11),
        hit("paper:p0021:0", "paper", "Second direct result.", reading_order=21),
    ]
    other = hit("other:p0001:0", "other", "Other paper evidence.", reading_order=1)
    victims = [
        hit(
            f"paper:p{30 + number:04d}:0",
            "paper",
            (f"Long replaceable discussion {number}. " * 8),
            reading_order=30 + number,
        )
        for number in range(3)
    ]

    result, trace = select_evidence(
        [[], [*anchors, *missing], [other, *victims]],
        limit=8,
        comparison=True,
    )

    assert {item.chunk.id for item in missing} <= {item.chunk.id for item in result}
    assert set(trace["window_promoted_ids"]) == {item.chunk.id for item in missing}


def test_multi_paper_windows_never_replace_another_chosen_window_anchor():
    anchors = [
        hit("paper:p0010:0", "paper", "First left boundary.", reading_order=10),
        hit("paper:p0013:0", "paper", "First right boundary.", reading_order=13),
        hit("paper:p0020:0", "paper", "Second left boundary.", reading_order=20),
        hit("paper:p0023:0", "paper", "Second right boundary.", reading_order=23),
    ]
    missing = [
        hit(f"paper:p{position:04d}:0", "paper", f"Missing {position}.", reading_order=position)
        for position in (11, 12, 21, 22)
    ]
    other = hit("other:p0001:0", "other", "Other paper evidence.", reading_order=1)

    result, trace = select_evidence(
        [[*anchors, other, *missing]],
        limit=5,
        comparison=True,
    )

    assert {item.chunk.id for item in anchors} <= {item.chunk.id for item in result}
    assert trace["window_promoted_ids"] == []
    assert set(trace["window_anchor_ids"]) == {item.chunk.id for item in anchors}


def test_single_paper_window_keeps_the_rank_bound():
    left = hit("paper:p0010:0", "paper", "Left boundary.", reading_order=10)
    right = hit("paper:p0012:0", "paper", "Right boundary.", reading_order=12)
    fillers = [
        hit(f"filler-{number}", "paper", f"Distinct result {number}.") for number in range(24)
    ]
    missing = hit("paper:p0011:0", "paper", "Direct result.", reading_order=11)
    result, trace = select_evidence([[left, right, *fillers, missing]], limit=4)
    assert missing not in result
    assert trace["window_promoted_ids"] == []


def test_multi_paper_reserves_an_unrepresented_result_section():
    selected = [
        hit("a:p0010:0", "a", "Long introduction. " * 8, reading_order=10),
        hit("a:p0020:0", "a", "Long background. " * 8, reading_order=20),
        hit("a:p0025:0", "a", "Long related work. " * 8, reading_order=25),
        hit("b:p0010:0", "b", "Long introduction. " * 8, reading_order=10),
        hit("b:p0020:0", "b", "Long background. " * 8, reading_order=20),
        hit("b:p0025:0", "b", "Long related work. " * 8, reading_order=25),
    ]
    results = [
        hit("a:p0030:0", "a", "Direct result.", reading_order=30),
        hit("b:p0030:0", "b", "Direct evaluation.", reading_order=30),
    ]
    for candidate in results:
        candidate.chunk.section = "Experiments ::: Results / paragraph 31"
    result, trace = select_evidence(
        [[], [*selected[:3], results[0]], [*selected[3:], results[1]]],
        query="Compare the reported experiments, evaluations and results.",
        limit=6,
        comparison=True,
    )
    assert all(candidate in result for candidate in results)
    assert trace["result_promoted_ids"] == [candidate.chunk.id for candidate in results]


def test_unplanned_multi_source_results_are_not_promoted():
    introductions = [
        hit("a:p0010:0", "a", "Architecture A.", reading_order=10),
        hit("b:p0010:0", "b", "Architecture B.", reading_order=10),
    ]
    results = [
        hit("a:p0030:0", "a", "Unrelated result A.", reading_order=30),
        hit("b:p0030:0", "b", "Unrelated result B.", reading_order=30),
    ]
    for candidate in results:
        candidate.chunk.section = "Experiments / Results"

    selected, trace = select_evidence(
        [[*introductions, *results]],
        query="How are the methods architected?",
        limit=2,
        comparison=True,
    )

    assert selected == introductions
    assert trace["result_promoted_ids"] == []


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


def test_comparison_retains_one_unprotected_discovery_hit_per_paper():
    discovery = [
        hit(
            "a:p0030:0",
            "a",
            "Long whole-question evidence that intent fusion would replace. " * 8,
            reading_order=30,
        ),
        hit("b:p0030:0", "b", "Other whole-question evidence.", reading_order=30),
    ]
    left = hit("a:p0010:0", "a", "Left boundary.", reading_order=10)
    right = hit("a:p0012:0", "a", "Right boundary.", reading_order=12)
    missing = hit("a:p0011:0", "a", "Direct result.", reading_order=11)
    other_intent = [
        hit("b:p0010:0", "b", "First protected result.", reading_order=10),
        hit("b:p0011:0", "b", "Second protected result.", reading_order=11),
    ]

    result, trace = select_evidence(
        [discovery, [left, right, missing], other_intent],
        limit=5,
        comparison=True,
    )

    assert discovery[0] in result
    assert missing not in result
    assert trace["discovery_retained_ids"] == [discovery[0].chunk.id]


def test_discovery_reservation_never_reintroduces_a_dropped_duplicate():
    original = hit(
        "a:p0010:0",
        "a",
        "Long exact whole-question evidence. " * 8,
        reading_order=10,
    )
    duplicate = hit(
        "a:p0011:0",
        "a",
        "Long exact whole-question evidence. " * 8,
        reading_order=11,
    )
    unique = hit("a:p0020:0", "a", "Unique answer evidence.", reading_order=20)
    other = hit("b:p0010:0", "b", "Other paper evidence.", reading_order=10)

    selected, trace = select_evidence(
        [[original, duplicate, other], [original, unique], [other]],
        limit=3,
        required_papers={"a", "b"},
        comparison=True,
    )

    assert original in selected
    assert duplicate not in selected
    assert trace["discovery_promoted_ids"] == []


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
    [(None, 8), (["a"], 16), (["a", "a"], 16), (["a", "b"], 32), (["a", "b", "c", "d"], 32)],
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


async def test_dense_table_question_reserves_lexical_table_chunks_and_larger_context():
    calls = []
    table_hits = []
    for number in range(10):
        item = hit(f"table-{number}", "paper", f"row {number} | score {number}")
        item.content_kinds = ["table"]
        item.table_structure = TableStructure(
            caption="Table 1: Results",
            header=["row", "score"],
            rows=11,
            columns=2,
            data_row_start=number + 1,
            data_row_end=number + 1,
            selected_columns=[1, 2],
            header_repeated=number > 0,
            column_sliced=False,
        )
        table_hits.append(item)

    class Index:
        def retrieve(self, _query, **options):
            calls.append((options["mode"], options["limit"]))
            if options["mode"] == "lexical":
                return RetrievalResult(hits=table_hits)
            return RetrievalResult(
                hits=[hit(f"prose-{number}", "paper") for number in range(options["limit"])]
            )

    result = await gather_evidence(
        Index(),
        "Which row in the table has the lowest score?",
        mode="dense",
        paper_ids=None,
        pipeline="flat",
        call=None,
        model="fixture",
    )
    assert calls == [("dense", 16), ("lexical", 50)]
    assert result.hits[:10] == table_hits
    assert result.trace["context_passage_limit"] == 16
    assert result.trace["table_rescue"]["rescued_chunk_ids"] == [
        item.chunk.id for item in table_hits
    ]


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


async def test_corpus_identification_intent_adds_bounded_provenance_terms():
    class Index:
        calls = []

        def retrieve(self, query, **options):
            self.calls.append((query, options))
            return RetrievalResult(
                hits=[hit("a", "corpus-paper"), hit("b", "baseline-paper")],
                trace={"mode": options["mode"]},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "Which Twitter corpus was used to train the word vectors?",
                        "paper_id": "corpus-paper",
                    },
                    {
                        "query": "Which baselines were compared?",
                        "paper_id": "baseline-paper",
                    },
                ],
            }
        )

    index = Index()
    result = await gather_evidence(
        index,
        "Answer both corpus and baseline questions.",
        mode="hybrid",
        paper_ids=["corpus-paper", "baseline-paper"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert index.calls[1][0] == "Which Twitter corpus was used to train the word vectors?"
    assert index.calls[2][0].endswith(
        "dataset corpus source collection sampling filtering experiments experimental setup"
    )
    assert index.calls[3][0] == "Which baselines were compared?"
    expansion = result.trace["intent_query_expansions"]
    assert len(expansion) == 1
    assert expansion[0]["paper_id"] == "corpus-paper"
    assert expansion[0]["original"] == index.calls[1][0]
    assert expansion[0]["expanded"] == index.calls[2][0]


async def test_metric_intent_expands_to_exact_measure_and_polarity_terms():
    exact = hit(
        "metric-definition",
        "metric-paper",
        "The reported metric is the minimal-pair ABX error rate.",
    )
    generic = hit("generic", "metric-paper", "The model improves its representation.")
    other = hit("other", "corpus-paper", "The corpus is Dataset X.")

    class Index:
        calls = []

        def retrieve(self, query, **options):
            self.calls.append((query, options))
            if "error rate accuracy evaluation" in query:
                values = [exact]
            elif options["paper_ids"] == ["metric-paper"]:
                values = [generic]
            elif options["paper_ids"] == ["corpus-paper"]:
                values = [other]
            else:
                values = [generic, other]
            return RetrievalResult(hits=values, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {"query": "What metric is measured?", "paper_id": "metric-paper"},
                    {"query": "What corpus is used?", "paper_id": "corpus-paper"},
                ],
            }
        )

    index = Index()
    result = await gather_evidence(
        index,
        "Answer both the metric and corpus questions.",
        mode="dense",
        paper_ids=["metric-paper", "corpus-paper"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert exact in result.hits
    assert result.trace["intent_query_expansions"][0] == {
        "paper_id": "metric-paper",
        "original": "What metric is measured?",
        "expanded": (
            "What metric is measured? metric measurement score error rate accuracy evaluation "
            "method procedure computation formula statistical test"
        ),
        "trace": {"mode": "dense"},
    }


async def test_provenance_expansion_keeps_the_exact_original_top_hit():
    exact = hit("exact", "corpus-paper", "The exact corpus is Dataset X.")
    generic = hit("generic", "corpus-paper", "Generic collection and filtering details.")
    other = hit("other", "baseline-paper", "The baseline result.")

    class Index:
        def retrieve(self, query, **options):
            if "dataset corpus source collection" in query:
                values = [generic]
            elif options["paper_ids"] == ["corpus-paper"]:
                values = [exact]
            elif options["paper_ids"] == ["baseline-paper"]:
                values = [other]
            else:
                values = [exact, other]
            return RetrievalResult(hits=values, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "Which corpus was used to train the model?",
                        "paper_id": "corpus-paper",
                    },
                    {"query": "Which baseline was used?", "paper_id": "baseline-paper"},
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "Answer both corpus and baseline questions.",
        mode="hybrid",
        paper_ids=["corpus-paper", "baseline-paper"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert exact in result.hits
    assert other in result.hits


async def test_state_of_art_intent_expands_across_benchmark_result_sections():
    first = hit(
        "first-sota",
        "results-paper",
        "TRADE is the current state-of-the-art model on Dataset A.",
    )
    second = hit(
        "second-sota",
        "results-paper",
        "SUMBT is the current state-of-the-art model on Dataset B.",
    )

    class Index:
        calls = []

        def retrieve(self, query, **options):
            self.calls.append((query, options))
            if query == (
                "current state-of-the-art model benchmark dataset baseline leaderboard results"
            ):
                return RetrievalResult(
                    hits=[first, second],
                    trace={"mode": options["mode"]},
                )
            return RetrievalResult(
                hits=[hit("a", "results-paper"), hit("b", "other-paper")],
                trace={"mode": options["mode"]},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "What is the current state-of-the-art model?",
                        "paper_id": "results-paper",
                    },
                    {"query": "What data was used?", "paper_id": "other-paper"},
                ],
            }
        )

    index = Index()
    result = await gather_evidence(
        index,
        "Answer both paper questions.",
        mode="hybrid",
        paper_ids=["results-paper", "other-paper"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert index.calls[2][0] == (
        "current state-of-the-art model benchmark dataset baseline leaderboard results"
    )
    assert result.trace["intent_query_expansions"][0]["paper_id"] == "results-paper"
    assert first in result.hits
    assert second in result.hits


async def test_experiment_intent_adds_one_bounded_setup_search():
    class Index:
        calls = []

        def retrieve(self, query, **options):
            self.calls.append((query, options))
            return RetrievalResult(
                hits=[hit("setup", "paper", "The experiment uses a reference taxonomy.")],
                trace={"mode": options["mode"]},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": False,
                "intents": [
                    {
                        "query": "What experiments demonstrate the approach?",
                        "paper_id": "paper",
                    }
                ],
            }
        )

    index = Index()
    result = await gather_evidence(
        index,
        "Compare what experiments demonstrate the approach.",
        mode="hybrid",
        paper_ids=["paper"],
        pipeline="adaptive",
        call=call,
        model="test",
    )
    assert index.calls[2][0].endswith(
        "experimental setup evaluation protocol dataset baseline results"
    )
    assert len(result.trace["intent_query_expansions"]) == 1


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
    assert result.trace["selection"]["discovery_ranking_in_fusion"] is True
    assert len(result.trace["discovery_candidates"]) == 6
    reserved = [
        *result.trace["selection"]["discovery_promoted_ids"],
        *result.trace["selection"]["discovery_retained_ids"],
    ]
    assert len({identifier.split("-", 1)[0] for identifier in reserved}) == len(reserved)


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


async def test_multiple_selected_papers_cannot_be_downgraded_by_planner():
    class Index:
        def retrieve(self, _query, **options):
            selected = options["paper_ids"] or ["a", "b"]
            return RetrievalResult(
                hits=[hit(f"{paper}-result", paper) for paper in selected],
                trace={"mode": "bm25"},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": False,
                "intents": [
                    {"query": "First result?", "paper_id": "a"},
                    {"query": "Second result?", "paper_id": "b"},
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "What was reported?",
        mode="bm25",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert result.trace["plan"]["comparison"] is True
    assert result.trace["comparison_forced_by_route"] == "multiple_selected_papers"
    assert result.trace["selection"]["discovery_ranking_in_fusion"] is True


async def test_quoted_pair_question_uses_exact_scoped_subquestions_without_planner():
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"], options["paper_ids"]))
            selected = options["paper_ids"] or ["a", "b"]
            titles = {"a": "First Paper", "b": "Second Paper"}
            values = [hit(f"{paper}-{len(calls)}", paper, query) for paper in selected]
            for value in values:
                value.chunk.title = titles[value.chunk.paper_id]
            return RetrievalResult(
                hits=values,
                trace={"mode": options["mode"]},
            )

        def list_papers(self, **_options):
            return [
                SimpleNamespace(id="a", title="First Paper"),
                SimpleNamespace(id="b", title="Second Paper"),
            ]

    async def call(*_args, **_kwargs):
        raise AssertionError("The deterministic pair parser must bypass model planning")

    result = await gather_evidence(
        Index(),
        'For "First Paper": What result was reported? '
        'For "Second Paper": How was it evaluated? Answer both parts separately.',
        mode="dense",
        paper_ids=["a", "b"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert ("What result was reported?", "dense", ["a"]) in calls
    assert ("How was it evaluated?", "dense", ["b"]) in calls
    assert result.trace["plan_source"] == "deterministic_quoted_scoped_subquestions"
    assert result.trace["plan"]["intents"] == [
        {"query": "What result was reported?", "paper_id": "a"},
        {"query": "How was it evaluated?", "paper_id": "b"},
    ]


@pytest.mark.parametrize(
    "intent",
    [
        "Which baselines were used?",
        "What discourse features are used?",
    ],
)
async def test_dense_enumeration_intent_adds_scoped_lexical_rescue(intent):
    dense = hit("dense", "a", "A generic discussion.")
    lexical = hit("lexical", "a", "The baselines were Method One and Method Two.")
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"], options["paper_ids"]))
            if options["mode"] == "lexical":
                return RetrievalResult(hits=[lexical], trace={"mode": "lexical"})
            return RetrievalResult(hits=[dense], trace={"mode": "dense"})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": intent, "paper_id": "a"}],
            }
        )

    result = await gather_evidence(
        Index(),
        f"{intent} Report the comparison.",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert (intent, "lexical", ["a"]) in calls
    assert lexical in result.hits
    assert result.trace["intent_lexical_rescue"] == [
        {
            "paper_id": "a",
            "query": intent,
            "trace": {"mode": "lexical"},
        }
    ]


async def test_dataset_identity_uses_scoped_source_statement_rescue():
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"], options["paper_ids"]))
            return RetrievalResult(
                hits=[hit(f"{options['mode']}-{len(calls)}", "a")],
                trace={"mode": options["mode"]},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": "What dataset was used?", "paper_id": "a"}],
            }
        )

    await gather_evidence(
        Index(),
        "What dataset was used in the comparison?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert (
        "dataset corpus released introduced collected source",
        "lexical",
        ["a"],
    ) in calls


async def test_component_enumeration_reserves_expanded_lexical_results():
    expanded_target = hit("expanded-target", "a")
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"]))
            hits = (
                [expanded_target]
                if options["mode"] == "lexical" and "architecture components parameters" in query
                else [hit(f"{options['mode']}-{len(calls)}", "a")]
            )
            return RetrievalResult(hits=hits, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "What core components are identified for training?",
                        "paper_id": "a",
                    }
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "What core components are identified in the comparison?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert expanded_target.chunk.id in {item.chunk.id for item in result.hits}
    assert any(
        mode == "lexical" and "architecture components parameters" in query for query, mode in calls
    )


async def test_performed_experiment_reserves_expanded_lexical_setup():
    expanded_target = hit("experiment-setup", "a")
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"]))
            hits = (
                [expanded_target]
                if options["mode"] == "lexical"
                and "experimental setup evaluation protocol" in query
                else [hit(f"{options['mode']}-{len(calls)}", "a")]
            )
            return RetrievalResult(hits=hits, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "Are any experiments performed to try this approach?",
                        "paper_id": "a",
                    }
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "In the comparison, are any experiments performed to try this approach?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert expanded_target.chunk.id in {item.chunk.id for item in result.hits}


async def test_difference_question_reserves_expanded_lexical_comparison():
    expanded_target = hit("comparison-detail", "a")
    calls = []

    class Index:
        def retrieve(self, query, **options):
            calls.append((query, options["mode"]))
            hits = (
                [expanded_target]
                if options["mode"] == "lexical" and "distinguishing characteristics" in query
                else [hit(f"{options['mode']}-{len(calls)}", "a")]
            )
            return RetrievalResult(hits=hits, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [
                    {
                        "query": "How is this benchmark different from other QA tasks?",
                        "paper_id": "a",
                    }
                ],
            }
        )

    result = await gather_evidence(
        Index(),
        "In the comparison, how is this benchmark different from other QA tasks?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert expanded_target.chunk.id in {item.chunk.id for item in result.hits}


@pytest.mark.parametrize(
    ("intent", "expanded_fragment"),
    [
        (
            "How is this benchmark different from prior datasets?",
            "comparison difference distinguishing characteristics",
        ),
        (
            "How many parameters does the model architecture have?",
            "architecture components parameters configuration",
        ),
        (
            "What experiments are conducted?",
            "experimental setup evaluation protocol dataset baseline results",
        ),
        (
            "Which dataset was used to train the model?",
            "dataset corpus source collection sampling filtering",
        ),
        (
            "What is the current state-of-the-art model?",
            "current state-of-the-art model benchmark dataset",
        ),
    ],
)
async def test_academic_question_taxonomy_reserves_expanded_lexical_results(
    intent, expanded_fragment
):
    expanded_target = hit("expanded-detail", "a")

    class Index:
        def retrieve(self, query, **options):
            hits = (
                [expanded_target]
                if options["mode"] == "lexical" and expanded_fragment in query
                else [hit(f"{options['mode']}-{len(query)}", "a")]
            )
            return RetrievalResult(hits=hits, trace={"mode": options["mode"]})

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": intent, "paper_id": "a"}],
            }
        )

    result = await gather_evidence(
        Index(),
        f"{intent} Report the comparison.",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert expanded_target.chunk.id in {item.chunk.id for item in result.hits}


async def test_domain_enumeration_reserves_bounded_lexical_window():
    lexical_hits = [hit(f"lexical-{index}", "a") for index in range(8)]

    class Index:
        def retrieve(self, _query, **options):
            return RetrievalResult(
                hits=lexical_hits if options["mode"] == "lexical" else [hit("dense-anchor", "a")],
                trace={"mode": options["mode"]},
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": "What domains do they experiment with?", "paper_id": "a"}],
            }
        )

    result = await gather_evidence(
        Index(),
        "What domains do they experiment with in the comparison?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    selected = {item.chunk.id for item in result.hits}
    assert {item.chunk.id for item in lexical_hits} <= selected


async def test_dense_enumeration_reserves_same_section_context_expansion():
    distractors = [hit(f"dense-{number}", "a") for number in range(20)]
    enumeration = [
        hit(f"baseline-{number}", "a", f"Baseline {number} is compared.") for number in range(6)
    ]

    class Index:
        def retrieve(self, _query, **options):
            if options["mode"] == "lexical":
                return RetrievalResult(hits=[], trace={"mode": "lexical"})
            return RetrievalResult(
                hits=[*distractors, *enumeration],
                trace={
                    "mode": "dense",
                    "context_expansion": {"promoted_ids": [item.chunk.id for item in enumeration]},
                },
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": "Which baselines were used?", "paper_id": "a"}],
            }
        )

    result = await gather_evidence(
        Index(),
        "Which baselines were used in the comparison?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    assert {item.chunk.id for item in enumeration} <= {item.chunk.id for item in result.hits}


async def test_singular_identity_question_reserves_only_small_context_window():
    direct = [hit(f"direct-{number}", "a") for number in range(16)]
    promoted = [hit(f"promoted-{number}", "a") for number in range(8)]

    class Index:
        def retrieve(self, _query, **options):
            if options["mode"] == "lexical":
                return RetrievalResult(hits=[], trace={"mode": "lexical"})
            return RetrievalResult(
                hits=[*direct, *promoted],
                trace={
                    "mode": "dense",
                    "context_expansion": {"promoted_ids": [item.chunk.id for item in promoted]},
                },
            )

    async def call(_phase, _request):
        return SimpleNamespace(
            parsed={
                "comparison": True,
                "intents": [{"query": "What corpus is used?", "paper_id": "a"}],
            }
        )

    result = await gather_evidence(
        Index(),
        "What corpus is used in the comparison?",
        mode="dense",
        paper_ids=["a"],
        pipeline="adaptive",
        call=call,
        model="test",
    )

    selected = {item.chunk.id for item in result.hits}
    assert {item.chunk.id for item in promoted[:3]} <= selected
    assert not ({item.chunk.id for item in promoted[3:]} & selected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Which baselines were evaluated?", 8),
        ("What experiments are conducted?", 6),
        ("How is this benchmark different from prior work?", 6),
        ("How is the loss computed?", 6),
        ("How many parameters does the architecture use?", 3),
        ("What corpus is used?", 3),
        ("Who authored this paper?", 0),
    ],
)
def test_context_window_limit_follows_question_taxonomy(query, expected):
    assert _context_window_limit(query) == expected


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
