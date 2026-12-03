import asyncio
from types import SimpleNamespace

import pytest

from paper_lens.inference import InferenceError, InferenceRequest
from paper_lens.inference.contracts import strict_json, strict_wire_schema, validate_content
from paper_lens.inference.copilot import EventAudit, child_environment, session_options


def event(kind, **data):
    return SimpleNamespace(to_dict=lambda: {"type": kind, "data": data})


def usage(**values):
    return event(
        "assistant.usage",
        **{
            "model": "fixture",
            "isByok": False,
            "finishReason": "stop",
            "availableToolCount": 0,
            **values,
        },
    )


@pytest.mark.parametrize(
    "text", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '```json\n{"x":1}\n```']
)
def test_strict_json_rejects_ambiguous_model_output(text):
    with pytest.raises(ValueError):
        strict_json(text)


def test_reused_contract_accepts_pydantic_local_definitions():
    from paper_lens.models import AnswerDraft

    _, _, validator = InferenceRequest(
        model="fixture",
        system="Ground the answer.",
        user="Question",
        response_schema=AnswerDraft.model_json_schema(),
    ).prepared()
    value = '{"status":"answered","claims":[{"text":"Fact","citations":["c"]}]}'
    assert validate_content(value, validator)["claims"][0]["citations"] == ["c"]


@pytest.mark.parametrize(
    "value",
    [
        {"facts": [], "confidence": 0.5},
        {"facts": ["first", "second"], "confidence": 0.5},
        {"facts": ["x"], "confidence": 0.5},
        {"facts": ["first"], "confidence": 1.5},
    ],
)
def test_native_structural_projection_keeps_full_bounds_in_local_validation(value):
    import copy
    import json

    from jsonschema import Draft202012Validator

    schema = {
        "type": "object",
        "properties": {
            "facts": {
                "type": "array",
                "minItems": 1,
                "maxItems": 1,
                "items": {"type": "string", "minLength": 3},
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["facts", "confidence"],
        "additionalProperties": False,
    }
    original = copy.deepcopy(schema)
    wire = strict_wire_schema(schema)
    Draft202012Validator(wire).validate(value)
    _, _, validator = InferenceRequest(
        model="fixture", system="Check.", user="Evidence.", response_schema=schema
    ).prepared()
    with pytest.raises(InferenceError) as rejected:
        validate_content(json.dumps(value), validator)
    assert rejected.value.code == "schema_violation"
    assert schema == original


def test_runtime_boundary_excludes_tools_memory_instructions_and_mcp():
    options = session_options("Only this system message")
    assert not options["available_tools"] and not options["tools"]
    assert options["excluded_tools"] == ["builtin:*", "mcp:*", "custom:*"]
    assert options["system_message"]["mode"] == "replace"
    assert options["memory"] == {"enabled": False}
    assert not options["mcp_servers"]
    assert options["skip_custom_instructions"]


@pytest.mark.parametrize(
    "unexpected",
    [
        event("tool.execution_start", toolName="read_file"),
        event("assistant.message", toolRequests=[{"name": "read_file"}]),
        usage(availableToolCount=1),
        event("session.mcp_servers_loaded", servers=[{"status": "connected"}]),
        event("system.message", content="Unexpected repository instructions"),
    ],
)
def test_unexpected_runtime_activity_is_rejected(unexpected):
    audit = EventAudit()
    audit.observe(usage())
    audit.observe(unexpected)
    with pytest.raises(InferenceError):
        audit.verify("fixture")


def test_runtime_requires_one_observed_matching_non_byok_call():
    for events in [[], [usage(), usage()], [usage(model="other")], [usage(isByok=True)]]:
        audit = EventAudit()
        for item in events:
            audit.observe(item)
        with pytest.raises(InferenceError):
            audit.verify("fixture")
    audit = EventAudit()
    audit.observe(usage())
    assert audit.verify("fixture") == "fixture"
    assert audit.metadata()["usd_cost"] is None


def test_azure_credentials_and_tool_approvals_do_not_reach_child(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("COPILOT_ALLOW_ALL", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    env = child_environment()
    assert "AZURE_OPENAI_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert "COPILOT_ALLOW_ALL" not in env
    assert env["COPILOT_TELEMETRY_DISABLED"] == "true"


async def test_cleanup_failure_preserves_caller_cancellation():
    from paper_lens.inference._lifecycle import finish_cleanup

    started, release = asyncio.Event(), asyncio.Event()

    async def cleanup():
        started.set()
        await release.wait()
        raise InferenceError("cleanup", "Cleanup failed")

    task = asyncio.create_task(finish_cleanup(cleanup()))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_missing_runtime_cannot_claim_session_deleted(tmp_path):
    from paper_lens.inference.copilot import CopilotProvider

    executable = tmp_path / "fixture.exe"
    executable.write_bytes(b"fixture")
    provider = CopilotProvider(executable)
    receipt = {"session_deleted": False}
    with pytest.raises(InferenceError, match="Session cleanup failed"):
        await provider._delete_session(None, "session", True, receipt)
    assert receipt["session_deleted"] is False
    assert receipt["cleanup_errors"] == [{"operation": "delete", "error_class": "InferenceError"}]


@pytest.mark.parametrize("disconnect_fails", [False, True])
async def test_completed_session_detaches_before_deletion_and_retains_failures(
    tmp_path, disconnect_fails
):
    from paper_lens.inference.copilot import CopilotProvider

    operations = []

    async def disconnect():
        operations.append("disconnect")
        if disconnect_fails:
            raise RuntimeError("Detach failed")

    async def delete(session_id):
        assert session_id == "session"
        assert operations == ["disconnect"]
        operations.append("delete")

    executable = tmp_path / "fixture.exe"
    executable.write_bytes(b"fixture")
    provider = CopilotProvider(executable)
    provider._client = SimpleNamespace(delete_session=delete)
    receipt = {"session_deleted": False}
    cleanup = provider._delete_session(
        SimpleNamespace(disconnect=disconnect), "session", True, receipt
    )
    if disconnect_fails:
        with pytest.raises(InferenceError, match="Session cleanup failed"):
            await cleanup
        assert provider._poisoned
        assert receipt["cleanup_errors"] == [
            {"operation": "disconnect", "error_class": "RuntimeError"}
        ]
    else:
        await cleanup
        assert receipt["session_disconnected"]
    assert receipt["session_deleted"]
    assert operations == ["disconnect", "delete"]


async def test_schema_is_sent_on_the_runtime_rpc_and_still_validated_locally(tmp_path):
    import copy

    from paper_lens.inference.copilot import CopilotProvider

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean", "default": True}},
        "additionalProperties": False,
    }
    original = copy.deepcopy(schema)
    observed = {}

    async def create_session(**options):
        async def send(user, **kwargs):
            observed.update(kwargs)
            options["on_event"](usage())
            return SimpleNamespace(data=SimpleNamespace(content='{"ok":true}'))

        async def disconnect():
            observed["disconnected"] = True

        return SimpleNamespace(send_and_wait=send, disconnect=disconnect)

    async def delete(session_id):
        observed["deleted"] = True

    executable = tmp_path / "fixture.exe"
    executable.write_bytes(b"fixture")
    provider = CopilotProvider(executable)
    provider._client = SimpleNamespace(create_session=create_session, delete_session=delete)
    provider._models = {"fixture": {"provider": {"kind": "copilot"}}}
    result = await provider.generate(
        InferenceRequest(model="fixture", system="Fixture", user="{}", response_schema=schema)
    )
    assert observed["response_schema"]["required"] == ["ok"]
    assert "default" not in observed["response_schema"]["properties"]["ok"]
    assert schema == original
    assert result.parsed == {"ok": True}
    assert result.receipt["runtime_response_schema_requested"]
    assert result.receipt["runtime_response_schema_sha256"]
    assert observed["disconnected"] and observed["deleted"]


async def test_completed_response_survives_session_cleanup_failure(tmp_path):
    from paper_lens.inference.copilot import CopilotProvider

    async def create_session(**options):
        async def send(_user, **_kwargs):
            options["on_event"](usage())
            return SimpleNamespace(data=SimpleNamespace(content='{"ok":true}'))

        async def disconnect():
            raise RuntimeError("Detach failed")

        return SimpleNamespace(send_and_wait=send, disconnect=disconnect)

    async def delete(_session_id):
        return None

    executable = tmp_path / "fixture.exe"
    executable.write_bytes(b"fixture")
    provider = CopilotProvider(executable)
    provider._client = SimpleNamespace(create_session=create_session, delete_session=delete)
    provider._models = {"fixture": {"provider": {"kind": "copilot"}}}

    result = await provider.generate(
        InferenceRequest(
            model="fixture",
            system="Fixture",
            user="{}",
            response_schema={
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        )
    )

    assert result.parsed == {"ok": True}
    assert result.receipt["provider_reusable"] is False
    assert result.receipt["cleanup_error_class"] == "cleanup"
    assert result.receipt["cleanup_errors"] == [
        {"operation": "disconnect", "error_class": "RuntimeError"}
    ]
    assert provider._poisoned
