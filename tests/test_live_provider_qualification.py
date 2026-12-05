import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from paper_lens.inference import InferenceError, InferenceResponse

SCRIPT = Path(__file__).parents[1] / "tools" / "qualify-live-provider.py"
SPEC = importlib.util.spec_from_file_location("qualify_live_provider", SCRIPT)
assert SPEC and SPEC.loader
qualification = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualification)


def valid_answer():
    quote = (
        "The synthetic fixture study trains its neural network with the Adam optimizer "
        "at a learning rate of 0.001."
    )
    return {
        "status": "answered",
        "short_answer": "Adam.",
        "claims": [
            {
                "text": "The synthetic qualification fixture uses the Adam optimizer.",
                "citations": ["qualification-chunk"],
                "support": [{"chunk_id": "qualification-chunk", "quote": quote}],
                "requirement_ids": ["optimizer"],
            }
        ],
        "missing_evidence": "",
        "requested_facts": [
            {
                "id": "optimizer",
                "question_quote": qualification.QUESTION,
                "request": "Identify the optimizer used by the synthetic fixture.",
                "conditions": [],
            }
        ],
    }


class FakeProvider:
    def __init__(self, *, parsed=None, error=None, close_error=None):
        self.parsed = valid_answer() if parsed is None else parsed
        self.error = error
        self.close_error = close_error
        self.requests = []
        self.closed = False

    async def generate(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        return InferenceResponse(
            text="not retained in the qualification receipt",
            parsed=self.parsed,
            receipt={
                "observed_model": "observed-fixture-model",
                "elapsed_seconds": 1.25,
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            },
        )

    async def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


async def test_success_receipt_proves_one_call_grounding_and_cleanup_without_quality_claim():
    provider = FakeProvider()
    times = iter([10.0, 12.0])
    dates = iter(
        [
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC),
        ]
    )

    receipt = await qualification.qualify(
        provider,
        "requested-fixture-model",
        30,
        clock=lambda: next(times),
        now=lambda: next(dates),
    )

    assert len(provider.requests) == 1
    assert provider.requests[0].response_schema == qualification.GroundedDraft.model_json_schema()
    assert receipt["outcome"]["status"] == "passed"
    assert receipt["model"] == {
        "requested": "requested-fixture-model",
        "observed": "observed-fixture-model",
    }
    assert receipt["latency_seconds"] == 2.0
    assert receipt["provider_latency_seconds"] == 1.25
    assert receipt["validation"]["quotes_checked"] == 1
    assert receipt["cleanup"] == {
        "provider_closed": True,
        "complete": True,
        "errors": [],
    }
    assert receipt["semantic_quality_gate"]["evaluated"] is False
    assert receipt["semantic_quality_gate"]["threshold"] == "15/20"
    assert "not retained" not in json.dumps(receipt)


@pytest.mark.parametrize(
    ("provider", "code"),
    [
        (
            FakeProvider(
                parsed={
                    **valid_answer(),
                    "claims": [
                        {
                            **valid_answer()["claims"][0],
                            "citations": ["invented-chunk"],
                        }
                    ],
                }
            ),
            "invalid_qualification_output",
        ),
        (
            FakeProvider(error=InferenceError("provider_http", "secret response body")),
            "provider_http",
        ),
        (
            FakeProvider(close_error=RuntimeError("secret cleanup detail")),
            "provider_cleanup_failed",
        ),
    ],
)
async def test_invalid_output_and_provider_failure_are_failed_receipts(provider, code):
    receipt = await qualification.qualify(provider, "fixture-model", 30)

    assert receipt["outcome"] == {"status": "failed", "code": code}
    assert provider.closed
    assert "secret response body" not in json.dumps(receipt)
    assert "secret cleanup detail" not in json.dumps(receipt)


def test_cli_requires_explicit_opt_in_and_never_serializes_key(tmp_path, capsys):
    created = []

    def factory(url, api_key):
        created.append((url, api_key))
        return FakeProvider()

    environment = {
        "PAPER_LENS_OPENAI_URL": "https://provider.example/v1",
        "PAPER_LENS_MODEL": "fixture-model",
        "PAPER_LENS_OPENAI_KEY": "super-secret-provider-key",
    }
    output = tmp_path / "receipt.json"
    with pytest.raises(SystemExit) as missing_opt_in:
        qualification.main(["--output", str(output)], environ=environment, provider_factory=factory)
    assert missing_opt_in.value.code == 2
    assert not created

    result = qualification.main(
        ["--confirm-live-provider-call", "--output", str(output)],
        environ=environment,
        provider_factory=factory,
    )

    stdout = capsys.readouterr().out
    assert result == 0
    assert created == [("https://provider.example/v1", "super-secret-provider-key")]
    assert "super-secret-provider-key" not in stdout
    assert "super-secret-provider-key" not in output.read_text(encoding="utf-8")
    assert json.loads(stdout)["outcome"]["status"] == "passed"


def test_cli_returns_nonzero_for_provider_failure(tmp_path, capsys):
    output = tmp_path / "failed.json"
    environment = {
        "PAPER_LENS_OPENAI_URL": "https://provider.example/v1",
        "PAPER_LENS_MODEL": "fixture-model",
        "PAPER_LENS_OPENAI_KEY": "secret-key",
    }

    result = qualification.main(
        ["--confirm-live-provider-call", "--output", str(output)],
        environ=environment,
        provider_factory=lambda _url, _key: FakeProvider(
            error=InferenceError("provider_http", "private provider response")
        ),
    )

    assert result == 1
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["outcome"] == {"status": "failed", "code": "provider_http"}
    assert "private provider response" not in capsys.readouterr().out
