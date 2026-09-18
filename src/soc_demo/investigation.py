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
    """Pin private task scripts and explicit acquisition limits for a run."""

    configuration_id: str
    version: str
    max_human_tasks: int
    max_task_timeout_ms: int
    scripts: tuple[HumanTaskScript, ...] = field(repr=False)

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

    @property
    def reference(self) -> ArtifactRef:
        """Bind timing, labor, observations, and limits to the configuration."""
        return ArtifactRef(self.configuration_id, self.version, _fingerprint(self))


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
    """Supply the evidence available at the beginning of a decision turn.

    The case includes released human observations. Enrichment attempts contain
    only work reported in earlier turns. No scenario, script, or service is exposed.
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


class ResumableDecisionComponent(Protocol):
    """Define a decision turn that either requests evidence or finishes triage."""

    def advance(self, context: InvestigationContext) -> DecisionResult:
        """Return only this turn's work, using absolute run-relative stage offsets."""


@dataclass(frozen=True, slots=True)
class InvestigationTrace:
    """Retain the acquisition configuration and completed work outside the scenario."""

    configuration_ref: ArtifactRef
    task_results: tuple[HumanTaskResult, ...]
    turn_offsets_ms: tuple[int, ...]
    version: str = "investigation-runner-v1"
    component_version: str = field(default="unversioned-component", kw_only=True)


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
