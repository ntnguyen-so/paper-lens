import asyncio
import copy
import json

import httpx
import pytest
from jsonschema import Draft202012Validator

from paper_lens.context import QueryPlan
from paper_lens.grounding import GroundedDraft, GroundingReview
from paper_lens.inference import InferenceError, InferenceRequest
from paper_lens.service_provider import OpenAIServiceProvider

DRAFT = {
    "status": "answered",
    "short_answer": "Adam is used.",
    "claims": [
        {
            "text": "The fixture uses Adam.",
            "citations": ["fixture-chunk"],
            "support": [{"chunk_id": "fixture-chunk", "quote": "The fixture uses Adam."}],
            "requirement_ids": ["optimizer"],
        }
    ],
    "missing_evidence": "",
}
REQUESTED_FACTS = [
    {
        "id": "optimizer",
        "question_quote": "Which optimizer?",
        "request": "Identify the optimizer.",
        "conditions": [],
    }
]
SUFFICIENCY = {
    "requirements_complete": True,
    "coverage_reason": "The checklist covers the requested optimizer.",
    "facts": [
        {
            "requirement_id": "optimizer",
            "status": "supported",
            "claim_indices": [0],
            "support": DRAFT["claims"][0]["support"],
            "reason": "The source explicitly identifies Adam.",
        }
    ],
    "short_answer": {
        "status": "supported",
        "claim_indices": [0],
        "reason": "The claim identifies Adam.",
    },
}


def reply(**changes):
    result = {
        "model": "observed-fake-model",
        "choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }
    return {**result, **changes}


def request(**changes):
    return InferenceRequest(
        **{
            "model": "requested-fake-model",
            "system": "system",
            "user": "private-question",
            "response_schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
            **changes,
        }
    )


async def test_tool_free_request_schema_validation_and_usage_contract():
    seen = []

    async def handler(sent):
        seen.append(sent)
        return httpx.Response(200, json=reply())

    provider = OpenAIServiceProvider(
        "https://owned.example/v1",
        "fake-service-key",
        transport=httpx.MockTransport(handler),
    )
    try:
        result = await provider.generate(request(reasoning_effort="low"))
        assert result.parsed == {"ok": True}
        assert result.receipt["requested_model"] == "requested-fake-model"
        assert result.receipt["observed_model"] == "observed-fake-model"
        assert result.receipt["usage"]["prompt_tokens"] == 10
        assert result.receipt["tools"] is False
        sent = seen[0]
        assert str(sent.url) == "https://owned.example/v1/chat/completions"
        assert sent.headers["authorization"] == "Bearer fake-service-key"
        body = json.loads(sent.content)
        assert body["max_completion_tokens"] == result.receipt["max_completion_tokens"] == 8192
        assert body["tools"] == [] and body["tool_choice"] == "none"
        assert body["stream"] is False and body["model"] == "requested-fake-model"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert len(body["messages"]) == 2
        assert "private-question" not in repr(result.receipt)
    finally:
        await provider.close()
    assert provider.client.is_closed


@pytest.mark.parametrize(
    ("model", "value"),
    [
        (
            QueryPlan,
            {
                "intents": [{"query": "Adam optimizer", "paper_id": None}],
                "requested_facts": REQUESTED_FACTS,
                "comparison": False,
            },
        ),
        (GroundedDraft, {**DRAFT, "requested_facts": REQUESTED_FACTS}),
        (
            GroundingReview,
            {
                "decision": "supported",
                "answer": DRAFT,
                "issues": [],
                "sufficiency": SUFFICIENCY,
            },
        ),
    ],
)
async def test_actual_runtime_schemas_satisfy_strict_chat_completions_wire_contract(model, value):
    authored = model.model_json_schema()
    before = copy.deepcopy(authored)
    checked = []

    def require_strict(schema):
        if isinstance(schema, list):
            for item in schema:
                require_strict(item)
        elif isinstance(schema, dict):
            assert "default" not in schema
            if schema.get("type") == "object" or "properties" in schema:
                assert schema["additionalProperties"] is False
                assert set(schema["required"]) == set(schema["properties"])
            for name, child in schema.items():
                if name in {"properties", "$defs"}:
                    for item in child.values():
                        require_strict(item)
                else:
                    require_strict(child)

    async def strict_endpoint(sent):
        payload = json.loads(sent.content)
        wire = payload["response_format"]["json_schema"]
        assert wire["strict"] is True
        require_strict(wire["schema"])  # This is what the strict endpoint rejects if missing.
        Draft202012Validator.check_schema(wire["schema"])
        Draft202012Validator(wire["schema"]).validate(value)
        checked.append(wire["schema"])
        return httpx.Response(
            200,
            json=reply(
                choices=[
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(value)},
                    }
                ]
            ),
        )

    provider = OpenAIServiceProvider(
        "https://owned.example/v1",
        "fake-key",
        transport=httpx.MockTransport(strict_endpoint),
    )
    try:
        result = await provider.generate(request(response_schema=authored))
        assert result.parsed == value
        assert model.model_validate(result.parsed)
        assert checked and authored == before
        if model is QueryPlan:
            nullable = checked[0]["$defs"]["SearchIntent"]["properties"]["paper_id"]
            assert {"type": "null"} in nullable["anyOf"]
    finally:
        await provider.close()


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx.Response(302, headers={"Location": "https://other.example"}), "provider_http"),
        (httpx.Response(401, text="private-provider-token"), "provider_http"),
        (httpx.Response(200, content=b"x" * 256001), "response_limit"),
        (httpx.Response(200, text="not JSON private-provider-token"), "invalid_response"),
        (httpx.Response(200, json=reply(choices=[])), "invalid_response"),
        (
            httpx.Response(
                200,
                json=reply(
                    choices=[
                        {
                            "finish_reason": "tool_calls",
                            "message": {"tool_calls": [{"name": "read_file"}]},
                        }
                    ]
                ),
            ),
            "invalid_response",
        ),
        (
            httpx.Response(
                200,
                json=reply(
                    choices=[
                        {
                            "finish_reason": "length",
                            "message": {"content": '{"ok":true}'},
                        }
                    ]
                ),
            ),
            "output_limit",
        ),
        (
            httpx.Response(
                200,
                json=reply(
                    choices=[
                        {
                            "finish_reason": "stop",
                            "message": {"content": '{"ok":"wrong"}'},
                        }
                    ]
                ),
            ),
            "schema_violation",
        ),
    ],
)
async def test_provider_rejects_redirects_tools_truncation_oversize_and_invalid_json(
    response, code
):
    provider = OpenAIServiceProvider(
        "https://owned.example/v1",
        "fake-key",
        transport=httpx.MockTransport(lambda _request: response),
    )
    try:
        with pytest.raises(InferenceError) as error:
            await provider.generate(request())
        assert error.value.code == code
        assert "private-provider-token" not in str(error.value)
    finally:
        await provider.close()


@pytest.mark.parametrize("content", ['{"ok":', None])
async def test_output_limit_retains_observed_usage_and_ceiling_without_retry(content):
    seen = []

    def handler(sent):
        seen.append(json.loads(sent.content))
        return httpx.Response(
            200,
            json=reply(
                choices=[{"finish_reason": "length", "message": {"content": content}}],
                usage={"prompt_tokens": 17, "completion_tokens": 8192, "total_tokens": 8209},
            ),
        )

    provider = OpenAIServiceProvider(
        "https://owned.example/v1", "fake-key", transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(InferenceError) as error:
            await provider.generate(request())
        assert error.value.code == "output_limit"
        receipt = error.value.receipt
        assert receipt["observed_model"] == "observed-fake-model"
        assert receipt["usage"] == {
            "prompt_tokens": 17,
            "completion_tokens": 8192,
            "total_tokens": 8209,
        }
        assert len(seen) == 1
        assert seen[0]["max_completion_tokens"] == receipt["max_completion_tokens"] == 8192
        assert error.value.response_text is None
    finally:
        await provider.close()


async def test_provider_timeout_is_total_not_only_per_chunk():
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(100):
                await asyncio.sleep(0.005)
                yield b" "

    provider = OpenAIServiceProvider(
        "https://owned.example/v1",
        "fake-key",
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, stream=SlowStream())),
    )
    try:
        with pytest.raises(TimeoutError):
            await provider.generate(request(timeout_seconds=0.02))
    finally:
        await provider.close()
