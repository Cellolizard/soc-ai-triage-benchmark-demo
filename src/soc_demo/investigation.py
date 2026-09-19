"""Define bounded investigations that can request human evidence and resume."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from .decision_contracts import DecisionContract
from .domain import ArtifactRef, Case, EnrichmentAttempt, Event
from .errors import WorkflowError
from .human_tasks import (
    HumanTaskError,
    HumanTaskResult,
    HumanTaskScript,
    HumanTaskStatus,
    HumanTaskSubject,
    _duration,
    _fingerprint,
    _identifier,
    _text,
)
from .mcp import McpToolDefinition, McpToolExecution, McpToolResult
from .sops import ResolvedSopBundle

if TYPE_CHECKING:
    from .experiment import DecisionResult


@dataclass(frozen=True, slots=True)
class HumanTaskIntent:
    """Describe requested work without choosing its run ID or submission time."""

    request_id: str
    task_type: str
    subject: HumanTaskSubject
    requester_id: str
    timeout_ms: int
    reason: str

    def __post_init__(self) -> None:
        for name in ("request_id", "task_type", "requester_id"):
            _identifier(getattr(self, name), name)
        if not isinstance(self.subject, HumanTaskSubject):
            raise HumanTaskError("subject must be a HumanTaskSubject value")
        _duration(self.timeout_ms, "timeout_ms")
        _text(self.reason, "reason")


@dataclass(frozen=True, slots=True)
class InvestigationConfig:
    """Pin mock evidence sources, task scripts, and acquisition limits for a run.

    Human-task scripts remain private to the runner. MCP tool definitions are the
    only tool capabilities made available to a resumable decision component.
    """

    configuration_id: str
    version: str
    max_human_tasks: int
    max_task_timeout_ms: int
    scripts: tuple[HumanTaskScript, ...] = field(repr=False)
    max_mcp_tool_calls: int = 0
    mcp_tool_definitions: tuple[McpToolDefinition, ...] = ()

    def __post_init__(self) -> None:
        _identifier(self.configuration_id, "configuration_id")
        _identifier(self.version, "version")
        _duration(self.max_human_tasks, "max_human_tasks")
        _duration(self.max_task_timeout_ms, "max_task_timeout_ms")
        try:
            scripts = tuple(self.scripts)
        except TypeError as error:
            raise HumanTaskError("scripts must be iterable") from error
        if any(not isinstance(script, HumanTaskScript) for script in scripts):
            raise HumanTaskError("scripts must contain HumanTaskScript values")
        object.__setattr__(self, "scripts", deepcopy(scripts))
        _duration(self.max_mcp_tool_calls, "max_mcp_tool_calls")
        try:
            tool_definitions = tuple(self.mcp_tool_definitions)
        except TypeError as error:
            raise HumanTaskError("mcp_tool_definitions must be iterable") from error
        if any(not isinstance(item, McpToolDefinition) for item in tool_definitions):
            raise HumanTaskError(
                "mcp_tool_definitions must contain McpToolDefinition values"
            )
        names = tuple(item.name for item in tool_definitions)
        if len(names) != len(set(names)):
            raise HumanTaskError("MCP tool names must be unique")
        if bool(tool_definitions) != bool(self.max_mcp_tool_calls):
            raise HumanTaskError(
                "MCP tool definitions and a positive call limit must be configured together"
            )
        object.__setattr__(self, "mcp_tool_definitions", deepcopy(tool_definitions))

    @property
    def reference(self) -> ArtifactRef:
        """Bind acquisition settings to a content reference.

        Returns:
            ArtifactRef: The configuration identity and content hash.
        """
        values = {
            "configuration_id": self.configuration_id,
            "version": self.version,
            "max_human_tasks": self.max_human_tasks,
            "max_task_timeout_ms": self.max_task_timeout_ms,
            "scripts": self.scripts,
        }
        if self.mcp_tool_definitions:
            values["max_mcp_tool_calls"] = self.max_mcp_tool_calls
            values["mcp_tool_definitions"] = self.mcp_tool_definitions
        return ArtifactRef(self.configuration_id, self.version, _fingerprint(values))


@dataclass(frozen=True, slots=True)
class HumanTaskUpdate:
    """Expose a completed task's outcome without private script or labor metadata."""

    task_id: str
    request_id: str
    status: HumanTaskStatus
    completed_at: str
    error_code: str | None


@dataclass(frozen=True, slots=True)
class InvestigationContext:
    """Supply the evidence and tools available at the beginning of a turn.

    Attributes:
        run_id: Identifier of the experiment run.
        started_at: Start time used for run-relative timestamps.
        logical_time: Timestamp at the start of this turn.
        offset_ms: Milliseconds elapsed before this turn starts.
        turn_index: Zero-based index of this decision turn.
        case: The source case projected to the current logical time.
        task_updates: Outcomes of earlier human tasks without private script data.
        enrichment_attempts: Enrichment released in earlier turns.
        sop_bundle: Resolved SOP material available to the decision component.
        decision_contract: Optional contract for normalized decisions.
        mcp_tool_definitions: Tool capabilities configured for this run.
        mcp_tool_results: Completed MCP results from earlier turns.
        previous_model_response_id: Response ID associated with those tool calls.
        previous_model_call_id: Local request ID associated with those tool calls.

    The context does not expose the source scenario, task scripts, fixtures, or
    enrichment service. The case includes only evidence available at this turn.
    """

    run_id: str
    started_at: str
    logical_time: str
    offset_ms: int
    turn_index: int
    case: Case
    task_updates: tuple[HumanTaskUpdate, ...]
    enrichment_attempts: tuple[EnrichmentAttempt, ...]
    sop_bundle: ResolvedSopBundle | None
    decision_contract: DecisionContract | None
    mcp_tool_definitions: tuple[McpToolDefinition, ...] = ()
    mcp_tool_results: tuple[McpToolResult, ...] = ()
    previous_model_response_id: str | None = None
    previous_model_call_id: str | None = None


class ResumableDecisionComponent(Protocol):
    """Define a decision turn that either requests evidence or finishes triage."""

    def advance(self, context: InvestigationContext) -> DecisionResult:
        """Return only this turn's work, using absolute run-relative stage offsets."""


@dataclass(frozen=True, slots=True)
class InvestigationTurn:
    """Describe one decision turn and the work completed before resumption."""

    turn_index: int
    start_offset_ms: int
    completion_offset_ms: int
    model_request_ids: tuple[str, ...] = ()
    task_request_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("turn_index", "start_offset_ms", "completion_offset_ms"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise WorkflowError(f"{name} must be a non-negative integer")
        if self.completion_offset_ms < self.start_offset_ms:
            raise WorkflowError("turn completion must not precede its start")
        try:
            request_ids = tuple(self.model_request_ids)
        except TypeError as error:
            raise WorkflowError("model_request_ids must be iterable") from error
        for request_id in request_ids:
            _identifier(request_id, "model request ID")
        if len(set(request_ids)) != len(request_ids):
            raise WorkflowError("model_request_ids must not contain duplicates")
        object.__setattr__(self, "model_request_ids", request_ids)
        if self.task_request_id is not None:
            _identifier(self.task_request_id, "task_request_id")


@dataclass(frozen=True, slots=True)
class InvestigationTrace:
    """Retain the acquisition configuration and completed work outside the scenario."""

    configuration_ref: ArtifactRef
    task_results: tuple[HumanTaskResult, ...]
    turn_offsets_ms: tuple[int, ...]
    version: str = "investigation-runner-v1"
    component_version: str = field(default="unversioned-component", kw_only=True)
    turns: tuple[InvestigationTurn, ...] = field(default=(), kw_only=True)
    mcp_tool_executions: tuple[McpToolExecution, ...] = field(default=(), kw_only=True)


def visible_investigation_case(original: Case, as_of: str, collected: tuple[Event, ...]) -> Case:
    """Project the source case and collected evidence available at a turn's start."""
    def timestamp(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    cutoff = timestamp(as_of)
    if timestamp(original.opened_at) > cutoff:
        raise WorkflowError("investigation cannot begin before the case opens")
    events = tuple(event for event in original.events if timestamp(event.occurred_at) <= cutoff)
    event_keys = {(event.source_namespace, event.event_id) for event in events}
    alerts = tuple(replace(
        alert, event_ids=tuple(event_id for event_id in alert.event_ids
                               if (alert.source_namespace, event_id) in event_keys),
    ) for alert in original.alerts if timestamp(alert.created_at) <= cutoff)
    if not alerts:
        raise WorkflowError("investigation requires an alert available at its start")
    if any((event.source_namespace, event.event_id) in event_keys for event in collected):
        raise WorkflowError("collected evidence conflicts with an existing event")
    visible_entity_keys = {(alert.source_namespace, entity_id)
                           for alert in alerts for entity_id in alert.entity_ids}
    all_alert_entity_keys = {(alert.source_namespace, entity_id)
                            for alert in original.alerts for entity_id in alert.entity_ids}
    entities = tuple(entity for entity in original.entities
                     if (entity.source_namespace, entity.entity_id) in visible_entity_keys
                     or (entity.source_namespace, entity.entity_id) not in all_alert_entity_keys)
    return deepcopy(replace(original, alerts=alerts, events=events + collected, entities=entities))
