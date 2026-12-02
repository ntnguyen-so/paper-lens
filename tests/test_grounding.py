import asyncio
import json
from types import SimpleNamespace

import pytest

from paper_lens.answering import AnswerService
from paper_lens.grounding import REVIEW_SYSTEM, validate_grounding
from paper_lens.inference import InferenceError
from paper_lens.models import AnswerDraft, Chunk, ExtractionQuality, RetrievalResult, SearchHit


@pytest.fixture
def source():
    return SearchHit(
        chunk=Chunk(
            id="measurement",
            paper_id="method",
            title="Method",
            text="On the held-out test set,\nthe method achieved 87% accuracy.",
            page_start=3,
            page_end=3,
            source_url="https://example.org/method",
        ),
        score=1,
    )


def draft(quote, *, citation="measurement", text="The method achieved 87% test accuracy."):
    return AnswerDraft.model_validate(
        {
            "status": "answered",
            "short_answer": "87%",
            "claims": [
                {
                    "text": text,
                    "citations": [citation],
                    "support": [{"chunk_id": citation, "quote": quote}],
                }
            ],
        }
    )


def test_witness_normalizes_whitespace_but_does_not_invent_words(source):
    result = validate_grounding(
        draft("On the held-out test set, the method achieved 87% accuracy."), [source]
    )
    assert result["quotes_checked"] == 1
    assert result["numeric_anchor_warnings"] == []
    with pytest.raises(InferenceError, match="exact"):
        validate_grounding(draft("The method achieved 99% accuracy."), [source])


def test_valid_id_with_unrelated_or_missing_witness_is_rejected(source):
    value = draft(source.chunk.text)
    value.claims[0].support = []
    with pytest.raises(InferenceError, match="Every cited"):
        validate_grounding(value, [source])
    with pytest.raises(InferenceError, match="unavailable"):
        validate_grounding(draft(source.chunk.text, citation="invented"), [source])


def test_unanchored_numbers_are_explicit_review_inputs_not_silent_proof(source):
    result = validate_grounding(
        draft(source.chunk.text, text="It improved by 12.5 points"), [source]
    )
    assert result["numeric_anchor_warnings"] == [{"claim_index": 0, "values": ["12.5"]}]


async def test_separate_review_corrects_claim_and_preserves_auditable_issue(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            value = draft(source.chunk.text, text="The method achieved 99% test accuracy.")
            if request.system == REVIEW_SYSTEM:
                payload = json.loads(request.user)
                assert payload["numeric_anchor_warnings"]
                value.claims[0].text = "The method achieved 87% test accuracy."
                parsed = {
                    "decision": "revised",
                    "answer": value.model_dump(),
                    "issues": [
                        {
                            "claim_index": 0,
                            "category": "contradicted",
                            "reason": "The source reports 87%, not 99%.",
                        }
                    ],
                }
            else:
                parsed = value.model_dump()
            return SimpleNamespace(parsed=parsed, receipt={})

    result = await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert "87%" in result.answer.claims[0].text
    assert result.receipt["review"]["decision"] == "revised"
    assert [item["phase"] for item in result.receipt["calls"]] == ["answer", "review"]


async def test_generation_and_review_receive_selected_source_extraction_warnings(source):
    source.extraction = ExtractionQuality(
        parser="native-tables-ocr-v6",
        paper_qualification="partial",
        warnings=["page:3:table_text_coverage_unqualified"],
    )

    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            evidence = json.loads(request.user)["evidence"]
            assert evidence[0]["extraction"]["warnings"] == source.extraction.warnings
            value = draft(source.chunk.text).model_dump()
            return SimpleNamespace(
                parsed={"decision": "supported", "answer": value, "issues": []}
                if request.system == REVIEW_SYSTEM
                else value,
                receipt={},
            )

    result = await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert result.sources[0].extraction == source.extraction


@pytest.mark.parametrize(
    ("failure", "code"),
    [(TimeoutError, "timeout"), (ConnectionError, "provider_unavailable")],
)
async def test_review_transport_failure_retains_prior_observed_usage(source, failure, code):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            if request.system == REVIEW_SYSTEM:
                raise failure("untrusted transport details")
            return SimpleNamespace(
                parsed=draft(source.chunk.text).model_dump(),
                receipt={"usage": {"input_tokens": 100, "output_tokens": 20}},
            )

    audit = {}
    with pytest.raises(InferenceError) as error:
        await AnswerService(Index(), Provider()).answer("What was the test accuracy?", audit=audit)
    assert error.value.code == code
    assert error.value.receipt["calls"][0]["usage"]["input_tokens"] == 100
    assert audit["calls"][-1] == {"phase": "review", "error_class": code}
    assert "untrusted" not in str(error.value)


async def test_cancelled_review_keeps_request_local_usage_without_swallowing_cancellation(source):
    entered = asyncio.Event()

    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            if request.system == REVIEW_SYSTEM:
                entered.set()
                await asyncio.Event().wait()
            return SimpleNamespace(
                parsed=draft(source.chunk.text).model_dump(),
                receipt={"usage": {"input_tokens": 100, "output_tokens": 20}},
            )

    audit = {}
    task = asyncio.create_task(
        AnswerService(Index(), Provider()).answer("What was the test accuracy?", audit=audit)
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert audit["calls"][0]["usage"]["output_tokens"] == 20
    assert audit["calls"][-1] == {"phase": "review", "error_class": "cancelled"}


async def test_reviewer_cannot_change_answer_while_claiming_supported(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            value = draft(source.chunk.text)
            if request.system == REVIEW_SYSTEM:
                value.short_answer = "99%"
                parsed = {"decision": "supported", "answer": value.model_dump(), "issues": []}
            else:
                parsed = value.model_dump()
            return SimpleNamespace(parsed=parsed, receipt={})

    with pytest.raises(InferenceError) as failed:
        await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert failed.value.code == "invalid_review"
    assert [item["phase"] for item in failed.value.receipt["calls"]] == [
        "answer",
        "review",
        "review_repair",
    ]


async def test_malformed_generation_has_one_recorded_repair_not_an_unbounded_retry(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                raise InferenceError(
                    "malformed_json",
                    "Invalid response",
                    receipt={"inference_calls_observed": 1},
                    response_text="untrusted rejected output",
                )
            value = draft(source.chunk.text).model_dump()
            if request.system == REVIEW_SYSTEM:
                parsed = {"decision": "supported", "answer": value, "issues": []}
            else:
                feedback = json.loads(request.user)["validation_feedback"]
                assert feedback["error_code"] == "malformed_json"
                assert feedback["rejected_output"] == "untrusted rejected output"
                parsed = value
            return SimpleNamespace(parsed=parsed, receipt={"inference_calls_observed": 1})

    provider = Provider()
    result = await AnswerService(Index(), provider).answer("What was the test accuracy?")
    assert provider.calls == 3
    assert [item["phase"] for item in result.receipt["calls"]] == [
        "answer",
        "answer_repair",
        "review",
    ]
    assert result.receipt["calls"][0]["error_class"] == "malformed_json"


async def test_repeated_malformed_output_stops_after_one_repair(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        calls = 0

        async def generate(self, _request):
            self.calls += 1
            raise InferenceError("malformed_json", "Invalid response")

    provider = Provider()
    with pytest.raises(InferenceError):
        await AnswerService(Index(), provider).answer("What was the test accuracy?")
    assert provider.calls == 2
