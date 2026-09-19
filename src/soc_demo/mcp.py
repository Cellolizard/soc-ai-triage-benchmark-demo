"""Define mock MCP-shaped tools for deterministic enrichment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .domain import (
    CacheMode,
    EnrichmentAttempt,
    EnrichmentFixture,
    FaultInjection,
)
from .enrichment import EnrichmentRequest
from .enrichment_mock import MockEnrichmentProvider
from .enrichment_service import EnrichmentService
from .errors import WorkflowError
from .models import ToolCall, ToolDefinition


class McpError(WorkflowError):
    """Raised when a mock MCP tool call is invalid."""


class McpToolExecutionStatus(str, Enum):
    """Describe whether one requested MCP call completed successfully."""

    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class McpToolDefinition:
    """Define one enrichment tool exposed to a model."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    provider: str
    operation: str
    target_argument: str = "target"

    def __post_init__(self) -> None:
        _require_identifier(self.name, "tool name")
        _require_text(self.description, "tool description")
        _require_text(self.provider, "provider")
        _require_identifier(self.operation, "operation")
        _require_identifier(self.target_argument, "target_argument")
        copied = _copy_json_object(self.parameters, "tool parameters")
        object.__setattr__(self, "parameters", copied)

    def to_model_definition(self) -> ToolDefinition:
        """Return the provider-neutral model tool declaration."""
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=deepcopy(dict(self.parameters)),
        )


@dataclass(frozen=True, slots=True)
class McpToolResult:
    """Contain the normalized output of one mock MCP tool call."""

    tool_call_id: str
    tool_name: str
    output: Mapping[str, Any]
    enrichment_attempt: EnrichmentAttempt

    def __post_init__(self) -> None:
        _require_identifier(self.tool_call_id, "tool_call_id")
        _require_identifier(self.tool_name, "tool_name")
        copied = _copy_json_object(self.output, "tool output")
        object.__setattr__(self, "output", copied)
        if not isinstance(self.enrichment_attempt, EnrichmentAttempt):
            raise McpError("enrichment_attempt must be an EnrichmentAttempt value")

    def as_model_input(self) -> dict[str, Any]:
        """Return the tool result in a model-compatible format."""
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "output": deepcopy(dict(self.output)),
        }


@dataclass(frozen=True, slots=True)
class McpToolExecution:
    """Link a model-requested call to its normalized result and timeline."""

    response_id: str | None
    turn_index: int
    call_ordinal: int
    start_offset_ms: int
    end_offset_ms: int
    tool_call: ToolCall
    status: McpToolExecutionStatus
    output: Mapping[str, Any] | None = None
    attempt_id: str | None = None
    error_code: str | None = None
    released_to_model: bool = False
    model_call_id: str | None = None

    def __post_init__(self) -> None:
        if self.response_id is not None:
            _require_identifier(self.response_id, "response_id")
        if self.model_call_id is not None:
            _require_identifier(self.model_call_id, "model_call_id")
        if self.response_id is None and self.model_call_id is None:
            raise McpError("MCP execution requires a model call or response ID")
        for name in ("turn_index", "call_ordinal", "start_offset_ms", "end_offset_ms"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise McpError(f"{name} must be a non-negative integer")
        if self.end_offset_ms < self.start_offset_ms:
            raise McpError("end_offset_ms must not precede start_offset_ms")
        if not isinstance(self.tool_call, ToolCall):
            raise McpError("tool_call must be a ToolCall value")
        if not isinstance(self.status, McpToolExecutionStatus):
            raise McpError("status must be an McpToolExecutionStatus value")
        if not isinstance(self.released_to_model, bool):
            raise McpError("released_to_model must be a boolean")
        if self.status is McpToolExecutionStatus.COMPLETED:
            if self.output is None or self.attempt_id is None or self.error_code is not None:
                raise McpError("completed calls require output and an attempt ID")
            _require_identifier(self.attempt_id, "attempt_id")
            copied = _copy_json_object(self.output, "tool output")
            object.__setattr__(self, "output", copied)
        elif (
            self.output is not None or self.attempt_id is not None
            or self.error_code is None or self.released_to_model
        ):
            raise McpError("failed calls require an error code and cannot release a result")
        if self.error_code is not None:
            _require_identifier(self.error_code, "error_code")


@dataclass(slots=True)
class MockMcpServer:
    """Execute model-requested enrichment against synthetic fixtures."""

    definitions: tuple[McpToolDefinition, ...]
    enrichment_fixtures: tuple[EnrichmentFixture, ...]
    fault_schedule: tuple[FaultInjection, ...] = ()
    cache_mode: CacheMode = CacheMode.COLD
    cache_seed: tuple[EnrichmentAttempt, ...] = ()
    cache_latency_ms: int = 0
    scenario_fingerprint: str = "unversioned-scenario"
    provider_version: str = "mock-mcp-provider-v1"
    _service: EnrichmentService = field(init=False, repr=False)
    _definitions_by_name: dict[str, McpToolDefinition] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        copied_definitions = tuple(self.definitions)
        for definition in copied_definitions:
            if not isinstance(definition, McpToolDefinition):
                raise McpError("definitions must contain McpToolDefinition values")
        names = tuple(definition.name for definition in copied_definitions)
        if len(names) != len(set(names)):
            raise McpError("tool definitions must have unique names")
        _require_identifier(self.scenario_fingerprint, "scenario_fingerprint")
        _require_identifier(self.provider_version, "provider_version")
        self._definitions_by_name = {
            definition.name: definition for definition in copied_definitions
        }
        provider = MockEnrichmentProvider(
            self.enrichment_fixtures,
            fault_schedule=self.fault_schedule,
            provider_version=self.provider_version,
        )
        self._service = EnrichmentService(
            provider,
            cache_mode=self.cache_mode,
            cache_seed=self.cache_seed,
            cache_latency_ms=self.cache_latency_ms,
            scenario_fingerprint=self.scenario_fingerprint,
            provider_version=self.provider_version,
        )
        self.definitions = copied_definitions

    @property
    def history(self) -> tuple[EnrichmentAttempt, ...]:
        """Return the enrichment attempts produced by this server."""
        return self._service.history

    def model_tools(self) -> tuple[ToolDefinition, ...]:
        """Return the tool declarations for a model request."""
        return tuple(definition.to_model_definition() for definition in self.definitions)

    def call(
        self,
        run_id: str,
        tool_call: ToolCall,
        requested_at: str,
    ) -> McpToolResult:
        """Execute one model-requested enrichment lookup."""
        if not isinstance(tool_call, ToolCall):
            raise McpError("tool_call must be a ToolCall value")
        definition = self._definitions_by_name.get(tool_call.name)
        if definition is None:
            raise McpError(f"unknown MCP tool {tool_call.name!r}")
        arguments = dict(tool_call.arguments)
        if definition.parameters.get("additionalProperties") is False:
            declared = definition.parameters.get("properties", {})
            if not isinstance(declared, Mapping) or arguments.keys() - declared.keys():
                raise McpError(f"MCP tool {tool_call.name} received undeclared arguments")
        target = arguments.get(definition.target_argument)
        if not isinstance(target, str) or not target.strip():
            raise McpError(
                f"MCP tool {tool_call.name} requires a non-empty "
                f"{definition.target_argument!r} argument"
            )
        request = EnrichmentRequest(
            run_id=run_id,
            call_id=f"mcp-{tool_call.call_id}",
            provider=definition.provider,
            operation=definition.operation,
            target=target,
            requested_at=requested_at,
        )
        attempt = self._service.lookup(request)
        output = tool_output_for_attempt(attempt)
        return McpToolResult(tool_call.call_id, tool_call.name, output, attempt)


def tool_output_for_attempt(attempt: EnrichmentAttempt) -> dict[str, Any]:
    """Return the normalized MCP output represented by an enrichment attempt."""
    return {
        "attempt_id": attempt.attempt_id,
        "provider": attempt.provider,
        "operation": attempt.operation,
        "target": attempt.target,
        "observed_at": attempt.observed_at,
        "evidence_status": attempt.evidence_status.value,
        "response": deepcopy(attempt.response),
        "usage_units": attempt.usage_units,
        "cost_usd": attempt.cost_usd,
        "cache_hit": attempt.cache_hit,
        "error_code": attempt.error_code,
    }


def _copy_json_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise McpError(f"{name} must be a JSON object")
    copied = deepcopy(dict(value))
    try:
        json.dumps(copied, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise McpError(f"{name} must contain only JSON-compatible values") from error
    return copied


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise McpError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise McpError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise McpError(f"{name} must be a non-empty string")
