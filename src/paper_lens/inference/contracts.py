"""Provider-neutral request, response, strict-JSON and schema contracts."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any, Protocol

from jsonschema import Draft202012Validator, SchemaError, ValidationError


class InferenceError(RuntimeError):
    """Structured provider-boundary failure safe for JSON diagnostics."""

    def __init__(
        self,
        code: str,
        message: str,
        receipt: dict | None = None,
        *,
        response_text: str | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.receipt = receipt if receipt is not None else {}
        self.response_text = response_text

    def to_dict(self) -> dict:
        return {
            "status": "failed",
            "error_class": self.code,
            "message": str(self),
            "receipt": self.receipt,
        }


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("non-finite JSON number")


def strict_json(text: str) -> object:
    """Decode JSON while rejecting duplicate keys and non-finite numbers."""

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=finite_float,
    )


def canonical(value: object) -> str:
    """Serialize a JSON-compatible value with stable ordering and finite numbers."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False)


def strict_wire_schema(schema: dict) -> dict:
    """Use the providers' common structural subset; validate all authored bounds locally."""
    result = copy.deepcopy(schema)
    local_constraints = {
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minItems",
        "maxItems",
        "uniqueItems",
    }

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            value.pop("default", None)
            for constraint in local_constraints:
                value.pop(constraint, None)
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


@dataclass(frozen=True)
class InferenceRequest:
    """Provider request whose ``prepared()`` method enforces the local contract."""

    model: str
    system: str
    user: str
    response_schema: dict | None = None
    reasoning_effort: str | None = None
    timeout_seconds: float = 90

    def authored_response_schema(self) -> dict | None:
        if self.response_schema is None:
            return None
        if not isinstance(self.response_schema, dict):
            raise InferenceError("invalid_schema", "Schema must be an object")
        try:
            schema = strict_json(
                json.dumps(
                    self.response_schema,
                    ensure_ascii=True,
                    allow_nan=False,
                )
            )
            if not isinstance(schema, dict):
                raise ValueError("Schema must remain an object after JSON serialization")
            return schema
        except (ValueError, TypeError, RecursionError) as error:
            raise InferenceError("invalid_schema", "Invalid response schema") from error

    def prepared(self) -> tuple[str, str, Draft202012Validator | None]:
        for name in ("model", "system", "user"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise InferenceError("invalid_request", f"{name} must be nonempty text")
        if self.model.lower() in {"auto", "fusion"}:
            raise InferenceError("unsupported_control", "An explicit model is required")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 0 < self.timeout_seconds <= 300
        ):
            raise InferenceError("invalid_request", "Timeout must be in (0, 300] seconds")
        if self.reasoning_effort is not None and not isinstance(self.reasoning_effort, str):
            raise InferenceError("invalid_request", "reasoning_effort must be text")
        system, user, validator = self.system, self.user, None
        if self.response_schema is not None:
            authored_schema = self.authored_response_schema()

            checked_references: dict[str, int] = {}
            identifiers: list[str] = []
            schema: dict

            def check_references(value: object, active: tuple[str, ...] = ()) -> int:
                depth = 0
                if isinstance(value, dict):
                    if "$dynamicRef" in value:
                        raise InferenceError(
                            "unsupported_control", "Dynamic schema references are not supported"
                        )
                    identifiers.extend(
                        key for key in ("$id", "$anchor", "$dynamicAnchor") if key in value
                    )
                    if "$ref" in value:
                        reference = value["$ref"]
                        prefix = "#/$defs/"
                        name = (
                            reference[len(prefix) :]
                            if isinstance(reference, str) and reference.startswith(prefix)
                            else ""
                        )
                        if (
                            not name
                            or not name.isascii()
                            or not name.replace("_", "").replace("-", "").isalnum()
                            or name not in schema.get("$defs", {})
                            or name in active
                            or len(active) >= 32
                        ):
                            raise InferenceError(
                                "unsupported_control",
                                "Only existing acyclic root $defs references are supported",
                            )
                        if name not in checked_references:
                            checked_references[name] = check_references(
                                schema["$defs"][name], (*active, name)
                            )
                        depth = 1 + checked_references[name]
                        if len(active) + depth > 32:
                            raise InferenceError(
                                "unsupported_control", "Schema reference depth exceeds 32"
                            )
                    for child in value.values():
                        depth = max(depth, check_references(child, active))
                elif isinstance(value, list):
                    for child in value:
                        depth = max(depth, check_references(child, active))
                return depth

            try:
                decoded_schema = strict_json(canonical(authored_schema))
                if not isinstance(decoded_schema, dict):
                    raise ValueError("Schema must be an object")
                schema = decoded_schema
                check_references(schema)
                if checked_references and identifiers:
                    raise InferenceError(
                        "unsupported_control",
                        "Referenced schemas cannot redefine identifiers or anchors",
                    )
                if schema.get("$schema", "https://json-schema.org/draft/2020-12/schema") != (
                    "https://json-schema.org/draft/2020-12/schema"
                ):
                    raise InferenceError(
                        "unsupported_control", "Only JSON Schema Draft 2020-12 is supported"
                    )
                Draft202012Validator.check_schema(schema)
                validator = Draft202012Validator(schema)
                system += (
                    "\n\nReturn exactly one JSON value conforming to the following "
                    "JSON Schema. No markdown fences or additional text.\n" + canonical(schema)
                )
            except (ValueError, TypeError, RecursionError, SchemaError) as error:
                raise InferenceError("invalid_schema", "Invalid response schema") from error
        try:
            size = len(system.encode("utf-8")) + len(user.encode("utf-8"))
        except UnicodeError as error:
            raise InferenceError("invalid_request", "Prompts must be valid UTF-8") from error
        if size > 256_000:
            raise InferenceError("invalid_request", "Prompt exceeds 256000 bytes")
        return system, user, validator


def validate_content(text: str, validator: Draft202012Validator | None) -> object:
    """Validate response size, strict JSON syntax and the requested schema."""
    if not isinstance(text, str) or not text.strip():
        raise InferenceError("empty_response", "No final assistant text")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeError as error:
        raise InferenceError("invalid_response", "Response is not valid UTF-8") from error
    if size > 128_000:
        raise InferenceError("response_limit", "Response exceeds 128000 bytes")
    if validator is None:
        return None
    try:
        value = strict_json(text)
    except (ValueError, RecursionError) as error:
        raise InferenceError(
            "malformed_json", "Response is not strict JSON", response_text=text
        ) from error
    try:
        validator.validate(value)
    except ValidationError as error:
        raise InferenceError(
            "schema_violation",
            "Response does not conform to the response schema",
            response_text=text,
        ) from error
    return value


@dataclass(frozen=True)
class InferenceResponse:
    """Provider text, optional parsed value and auditable transport receipt."""

    text: str
    parsed: object
    receipt: dict


class InferenceProvider(Protocol):
    """Minimal async inference interface consumed by the triage workflow."""

    async def generate(self, request: InferenceRequest) -> InferenceResponse: ...
