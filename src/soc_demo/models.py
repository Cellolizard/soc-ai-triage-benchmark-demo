"""Shared model request, response, usage, and tool contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

from .domain import SchemaError


class ModelError(SchemaError):
    """Raised when a model request or response violates the model contract."""


class ModelResponseStatus(str, Enum):
    """Describes the terminal or pending state of a model response."""

    COMPLETED = "completed"
    REQUIRES_ACTION = "requires_action"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Defines one function tool that a model may call."""

    name: str
    description: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        _require_identifier(self.name, "tool name")
        _require_text(self.description, "tool description")
        copied = _copy_json_object(self.parameters, "tool parameters")
        object.__setattr__(self, "parameters", copied)

    def to_function_tool(self) -> dict[str, Any]:
        """Return the function-tool declaration."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": deepcopy(dict(self.parameters)),
        }


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """Contains one provider-neutral model request."""

    run_id: str
    call_id: str
    provider: str
    model: str
    input: Any
    requested_at: str
    system_instruction: str | None = None
    response_schema: Mapping[str, Any] | None = None
    tools: tuple[ToolDefinition, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("call_id", self.call_id),
            ("provider", self.provider),
            ("model", self.model),
        ):
            _require_identifier(value, name)
        _require_timestamp(self.requested_at, "requested_at")
        object.__setattr__(self, "input", _copy_json_value(self.input, "input"))
        if self.system_instruction is not None:
            _require_text(self.system_instruction, "system_instruction")
        if self.response_schema is not None:
            copied_schema = _copy_json_object(self.response_schema, "response_schema")
            object.__setattr__(self, "response_schema", copied_schema)
        for tool in self.tools:
            if not isinstance(tool, ToolDefinition):
                raise ModelError("tools must contain ToolDefinition values")


@dataclass(frozen=True, slots=True)
class ModelUsage:
    """Records provider-reported token usage for one model response."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    thought_tokens: int | None = None
    tool_use_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("input_tokens", self.input_tokens),
            ("output_tokens", self.output_tokens),
            ("thought_tokens", self.thought_tokens),
            ("tool_use_tokens", self.tool_use_tokens),
            ("cached_tokens", self.cached_tokens),
            ("total_tokens", self.total_tokens),
        ):
            if value is not None:
                _require_nonnegative_integer(value, name)


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Contains one model-requested function call."""

    call_id: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        _require_identifier(self.call_id, "tool call ID")
        _require_identifier(self.name, "tool name")
        copied = _copy_json_object(self.arguments, "tool arguments")
        object.__setattr__(self, "arguments", copied)


@dataclass(frozen=True, slots=True)
class NormalizedJsonOutput:
    """Contains parsed JSON output after basic schema validation."""

    value: Mapping[str, Any]
    raw_text: str

    def __post_init__(self) -> None:
        copied = _copy_json_object(self.value, "normalized output")
        object.__setattr__(self, "value", copied)
        _require_text(self.raw_text, "raw_text")


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Contains a normalized response from a model provider."""

    call_id: str
    response_id: str | None
    provider: str
    model: str
    status: ModelResponseStatus
    output_text: str | None
    normalized_output: NormalizedJsonOutput | None
    tool_calls: tuple[ToolCall, ...]
    usage: ModelUsage
    received_at: str
    simulated_latency_ms: int = 0
    actual_latency_ms: int | None = None
    raw_response: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("call_id", self.call_id),
            ("provider", self.provider),
            ("model", self.model),
        ):
            _require_identifier(value, name)
        if self.response_id is not None:
            _require_identifier(self.response_id, "response_id")
        if not isinstance(self.status, ModelResponseStatus):
            raise ModelError("status must be a ModelResponseStatus value")
        if self.output_text is not None:
            _require_text(self.output_text, "output_text")
        if self.normalized_output is not None and not isinstance(
            self.normalized_output, NormalizedJsonOutput
        ):
            raise ModelError("normalized_output must be a NormalizedJsonOutput value")
        for tool_call in self.tool_calls:
            if not isinstance(tool_call, ToolCall):
                raise ModelError("tool_calls must contain ToolCall values")
        if not isinstance(self.usage, ModelUsage):
            raise ModelError("usage must be a ModelUsage value")
        _require_timestamp(self.received_at, "received_at")
        _require_nonnegative_integer(self.simulated_latency_ms, "simulated_latency_ms")
        if self.actual_latency_ms is not None:
            _require_nonnegative_integer(self.actual_latency_ms, "actual_latency_ms")
        copied_response = _copy_json_object(self.raw_response, "raw_response")
        object.__setattr__(self, "raw_response", copied_response)


class ModelClient(Protocol):
    """Defines the provider-neutral model call boundary."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate one normalized model response."""


@dataclass(frozen=True, slots=True)
class HttpJsonResponse:
    """Contains one JSON HTTP response returned by a model transport."""

    status_code: int
    body: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.status_code, int) or not 100 <= self.status_code <= 599:
            raise ModelError("status_code must be a valid HTTP status code")
        copied = _copy_json_object(self.body, "HTTP response body")
        object.__setattr__(self, "body", copied)


class JsonTransport(Protocol):
    """Defines the HTTP boundary used by a provider adapter."""

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_seconds: float,
    ) -> HttpJsonResponse:
        """Send one JSON POST request."""


def normalize_json_output(
    output_text: str,
    response_schema: Mapping[str, Any],
) -> NormalizedJsonOutput:
    """Parse and validate a JSON object against a supported schema subset."""
    _require_text(output_text, "output_text")
    copied_schema = _copy_json_object(response_schema, "response_schema")
    try:
        parsed = json.loads(output_text)
    except json.JSONDecodeError as error:
        raise ModelError("model output is not valid JSON") from error
    if not isinstance(parsed, Mapping):
        raise ModelError("model output must be a JSON object")
    _validate_json_schema(parsed, copied_schema, "output")
    return NormalizedJsonOutput(parsed, output_text)


def _validate_json_schema(value: Any, schema: Mapping[str, Any], path: str) -> None:
    schema_type = schema.get("type")
    if schema_type == "object":
        if not isinstance(value, Mapping):
            raise ModelError(f"{path} must be an object")
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise ModelError(f"{path} schema properties must be an object")
        required = schema.get("required", ())
        if not isinstance(required, Sequence) or isinstance(required, (str, bytes)):
            raise ModelError(f"{path} schema required must be an array")
        for key in required:
            if not isinstance(key, str) or key not in value:
                raise ModelError(f"{path} is missing required field {key!r}")
        if schema.get("additionalProperties") is False:
            unknown = set(value) - set(properties)
            if unknown:
                raise ModelError(f"{path} contains unknown fields: {sorted(unknown)}")
        for key, child_schema in properties.items():
            if key in value:
                if not isinstance(child_schema, Mapping):
                    raise ModelError(f"{path}.{key} schema must be an object")
                _validate_json_schema(value[key], child_schema, f"{path}.{key}")
        return
    if schema_type == "array":
        if not isinstance(value, list):
            raise ModelError(f"{path} must be an array")
        item_schema = schema.get("items")
        if item_schema is not None:
            if not isinstance(item_schema, Mapping):
                raise ModelError(f"{path} item schema must be an object")
            for index, item in enumerate(value):
                _validate_json_schema(item, item_schema, f"{path}[{index}]")
        return
    if schema_type == "string" and not isinstance(value, str):
        raise ModelError(f"{path} must be a string")
    if schema_type == "integer" and (
        not isinstance(value, int) or isinstance(value, bool)
    ):
        raise ModelError(f"{path} must be an integer")
    if schema_type == "number" and (
        not isinstance(value, (int, float)) or isinstance(value, bool)
    ):
        raise ModelError(f"{path} must be a number")
    if schema_type == "boolean" and not isinstance(value, bool):
        raise ModelError(f"{path} must be a boolean")
    if schema_type not in {None, "string", "integer", "number", "boolean"}:
        raise ModelError(f"{path} has an unsupported schema type")
    if "enum" in schema:
        allowed = schema["enum"]
        if not isinstance(allowed, Sequence) or isinstance(allowed, (str, bytes)):
            raise ModelError(f"{path} enum must be an array")
        if value not in allowed:
            raise ModelError(f"{path} contains a value outside the enum")


def _copy_json_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ModelError(f"{name} must be a JSON object")
    copied = deepcopy(dict(value))
    _copy_json_value(copied, name)
    return copied


def _copy_json_value(value: Any, name: str) -> Any:
    try:
        copied = deepcopy(value)
        json.dumps(copied, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ModelError(f"{name} must contain only JSON-compatible values") from error
    return copied


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ModelError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be a non-empty string")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ModelError(f"{name} must be a non-negative integer")


def _require_timestamp(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be an ISO 8601 timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ModelError(f"{name} must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise ModelError(f"{name} must include a timezone")
