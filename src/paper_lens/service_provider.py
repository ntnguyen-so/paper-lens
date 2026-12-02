"""Optional tool-free Chat Completions transport for a service-owned account.

No automatic retries, SDK agents, tools, redirects, environment proxies, or local
Copilot credentials are used. All responses are locally schema checked.
"""

from __future__ import annotations

import asyncio
import copy
import time
from typing import Any

import httpx

from .inference.contracts import (
    InferenceError,
    InferenceRequest,
    InferenceResponse,
    strict_json,
    validate_content,
)


def strict_wire_schema(schema: dict) -> dict:
    """Adapt authored Pydantic schemas without mutating local validation semantics."""
    result = copy.deepcopy(schema)

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            value.pop("default", None)
            for key, child in list(value.items()):
                if key in {"properties", "$defs", "definitions", "patternProperties"}:
                    for item in child.values():
                        visit(item)
                elif key not in {"const", "enum", "examples"}:
                    visit(child)
            if value.get("type") == "object" or "properties" in value:
                value["required"] = list(value.get("properties", {}))
                value["additionalProperties"] = False

    visit(result)
    return result


class OpenAIServiceProvider:
    def __init__(
        self, url: str, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.url = url.rstrip("/") + "/chat/completions"
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"},
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def generate(self, request: InferenceRequest) -> InferenceResponse:
        system, user, validator = request.prepared()
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "tools": [],
            "tool_choice": "none",
            "stream": False,
            "max_completion_tokens": 4096,
        }
        if request.reasoning_effort:
            payload["reasoning_effort"] = request.reasoning_effort
        if request.response_schema is not None:
            authored_schema = request.authored_response_schema()
            assert authored_schema is not None
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "paper_lens_response",
                    "schema": strict_wire_schema(authored_schema),
                    "strict": True,
                },
            }
        started = time.monotonic()
        try:
            async with asyncio.timeout(request.timeout_seconds):
                async with self.client.stream(
                    "POST", self.url, json=payload, timeout=request.timeout_seconds
                ) as response:
                    if response.status_code != 200:
                        raise InferenceError(
                            "provider_http", "Service provider rejected the request"
                        )
                    body = bytearray()
                    async for part in response.aiter_bytes():
                        if len(body) + len(part) > 256_000:
                            raise InferenceError(
                                "response_limit", "Provider response exceeded limit"
                            )
                        body.extend(part)
        except httpx.TimeoutException:
            raise TimeoutError("Service provider timed out") from None
        except httpx.HTTPError:
            raise ConnectionError("Service provider is unavailable") from None
        receipt: dict[str, Any] = {
            "provider": "openai-compatible",
            "requested_model": request.model,
            "observed_model": None,
            "elapsed_seconds": time.monotonic() - started,
            "usage": {},
            "tools": False,
        }
        try:
            data = strict_json(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
            observed = data.get("model")
            receipt["observed_model"] = observed if isinstance(observed, str) else None
            usage = data.get("usage")
            if isinstance(usage, dict):
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    value = usage.get(key)
                    if (
                        isinstance(value, int)
                        and not isinstance(value, bool)
                        and 0 <= value <= 10**9
                    ):
                        receipt["usage"][key] = value
            choices = data["choices"]
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError
            choice = choices[0]
            message = choice["message"]
            if (
                choice.get("finish_reason") != "stop"
                or message.get("tool_calls")
                or message.get("function_call")
                or message.get("refusal")
            ):
                raise ValueError
            text = message["content"]
            parsed = validate_content(text, validator)
            return InferenceResponse(text=text, parsed=parsed, receipt=receipt)
        except InferenceError as error:
            error.receipt = receipt
            raise
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeError, RecursionError):
            raise InferenceError(
                "invalid_response", "Invalid service provider response", receipt=receipt
            ) from None
