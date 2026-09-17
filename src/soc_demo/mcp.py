"""Define mock MCP-shaped tools for deterministic enrichment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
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
        output = {
            "attempt_id": attempt.attempt_id,
            "provider": attempt.provider,
            "operation": attempt.operation,
            "target": attempt.target,
            "observed_at": attempt.observed_at,
            "evidence_status": attempt.evidence_status.value,
            "response": attempt.response,
            "usage_units": attempt.usage_units,
            "cost_usd": attempt.cost_usd,
            "cache_hit": attempt.cache_hit,
            "error_code": attempt.error_code,
        }
        return McpToolResult(tool_call.call_id, tool_call.name, output, attempt)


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
