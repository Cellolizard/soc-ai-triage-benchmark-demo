"""Define timed human evidence requests and synthetic response scripts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DecimalException,
    InvalidOperation,
    localcontext,
)
from enum import Enum
from typing import Any

from .domain import ArtifactRef, Event
from .errors import WorkflowError
from .trace import StageSpan


class HumanTaskError(WorkflowError):
    """Raised when a human task cannot be scheduled or interpreted unambiguously."""


class HumanTaskStatus(str, Enum):
    """Describe task completion, not instruction authenticity or action approval."""

    COMPLETED = "completed"
    NO_RESPONSE = "no_response"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class HumanTaskPhaseKind(str, Enum):
    """Separate active labor from queue and external response delays."""

    QUEUE = "human_task_queue"
    HANDLING = "human_task_handling"
    EXTERNAL_WAIT = "human_task_wait"


@dataclass(frozen=True, slots=True)
class HumanTaskSubject:
    """Bind a request to a source record and its complete content."""

    source_namespace: str
    record_id: str
    content_hash: str

    def __post_init__(self) -> None:
        _identifier(self.source_namespace, "source_namespace")
        _identifier(self.record_id, "record_id")
        if (
            not isinstance(self.content_hash, str) or len(self.content_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.content_hash)
        ):
            raise HumanTaskError("content_hash must be a lowercase SHA-256 digest")


def subject_from_event(event: Event) -> HumanTaskSubject:
    """Bind an event's complete normalized content without authenticating its source."""
    if not isinstance(event, Event):
        raise HumanTaskError("subject requires an Event value")
    return HumanTaskSubject(event.source_namespace, event.event_id, _fingerprint(event))


@dataclass(frozen=True, slots=True)
class HumanTaskRequest:
    """Request evidence about a bound subject within an explicit elapsed-time budget."""

    request_id: str
    run_id: str
    task_type: str
    subject: HumanTaskSubject
    requester_id: str
    requested_at: str
    timeout_ms: int
    reason: str

    def __post_init__(self) -> None:
        for name in ("request_id", "run_id", "task_type", "requester_id"):
            _identifier(getattr(self, name), name)
        if not isinstance(self.subject, HumanTaskSubject):
            raise HumanTaskError("subject must be a HumanTaskSubject value")
        _timestamp(self.requested_at)
        _duration(self.timeout_ms, "timeout_ms")
        _text(self.reason, "reason")


@dataclass(frozen=True, slots=True)
class HumanTaskPhase:
    """Define one sequential interval in a synthetic task."""

    kind: HumanTaskPhaseKind
    duration_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, HumanTaskPhaseKind):
            raise HumanTaskError("kind must be a HumanTaskPhaseKind value")
        _duration(self.duration_ms, "duration_ms")


@dataclass(frozen=True, slots=True)
class HumanLaborRate:
    """Declare a worker role's loaded cost and workable hours without inferring a tier."""

    role: str
    annual_loaded_cost_usd: str | None
    annual_workable_hours: str | None

    def __post_init__(self) -> None:
        _identifier(self.role, "role")
        if (self.annual_loaded_cost_usd is None) != (self.annual_workable_hours is None):
            raise HumanTaskError("labor cost and workable hours must both be known or both be null")
        if self.annual_loaded_cost_usd is not None:
            _decimal(self.annual_loaded_cost_usd, "annual_loaded_cost_usd")
            if _decimal(self.annual_workable_hours, "annual_workable_hours") <= 0:
                raise HumanTaskError("annual_workable_hours must be positive")

    def cost_for(self, handling_ms: int) -> str | None:
        """Charge active handling only; unknown rates remain unknown when work occurs."""
        _duration(handling_ms, "handling_ms")
        if handling_ms == 0:
            return "0"
        if self.annual_loaded_cost_usd is None:
            return None
        try:
            with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
                amount = (Decimal(self.annual_loaded_cost_usd) / Decimal(self.annual_workable_hours)
                          * Decimal(handling_ms) / Decimal(3_600_000))
        except DecimalException as error:
            raise HumanTaskError("labor inputs exceed the supported decimal range") from error
        return format(amount, "f")


@dataclass(frozen=True, slots=True)
class HumanTaskScript:
    """Pin private synthetic work and observations for an exact task and subject.

    Scripts are simulator inputs, not model context. A completed response is an
    observation; its authenticity and evidentiary meaning require separate policy.
    """

    script_id: str
    version: str
    task_type: str
    subject: HumanTaskSubject
    worker_id: str
    labor_rate: HumanLaborRate
    phases: tuple[HumanTaskPhase, ...]
    outcome: HumanTaskStatus
    observation: Mapping[str, Any] | None = field(default=None, repr=False)
    error_code: str | None = None

    def __post_init__(self) -> None:
        for name in ("script_id", "version", "task_type", "worker_id"):
            _identifier(getattr(self, name), name)
        if not isinstance(self.subject, HumanTaskSubject):
            raise HumanTaskError("subject must be a HumanTaskSubject value")
        if not isinstance(self.labor_rate, HumanLaborRate):
            raise HumanTaskError("labor_rate must be a HumanLaborRate value")
        try:
            phases = tuple(self.phases)
        except TypeError as error:
            raise HumanTaskError("phases must be iterable") from error
        if not phases or any(not isinstance(phase, HumanTaskPhase) for phase in phases):
            raise HumanTaskError("phases must contain HumanTaskPhase values")
        object.__setattr__(self, "phases", phases)
        if (
            not isinstance(self.outcome, HumanTaskStatus)
            or self.outcome is HumanTaskStatus.TIMED_OUT
        ):
            raise HumanTaskError("scripts require completed, no_response, or failed outcomes")
        if self.outcome is HumanTaskStatus.COMPLETED:
            if not isinstance(self.observation, Mapping) or not self.observation:
                raise HumanTaskError("completed tasks require an observation object")
            observation = deepcopy(dict(self.observation))
            _fingerprint(observation)
            object.__setattr__(self, "observation", _json_value(observation))
        elif self.observation is not None:
            raise HumanTaskError("unsuccessful tasks must not contain an observation")
        if self.outcome is HumanTaskStatus.FAILED:
            _identifier(self.error_code, "error_code")
        elif self.error_code is not None:
            raise HumanTaskError("only failed scripts may specify an error code")


@dataclass(frozen=True, slots=True)
class HumanTaskReceipt:
    """Acknowledge a request without exposing scripted timing or observations."""

    task_id: str
    request: HumanTaskRequest
    deadline_at: str


@dataclass(frozen=True, slots=True)
class HumanTaskResult:
    """Record terminal work, incurred labor, and evidence available after completion."""

    task_id: str
    service_version: str
    request: HumanTaskRequest
    script_ref: ArtifactRef
    worker_id: str
    labor_rate: HumanLaborRate
    status: HumanTaskStatus
    completed_at: str
    stage_spans: tuple[StageSpan, ...]
    handling_ms: int
    labor_cost_usd: str | None
    evidence_event: Event | None
    error_code: str | None

    @property
    def unknown_charge_count(self) -> int:
        """Count incurred labor whose rate was not supplied."""
        return int(self.labor_cost_usd is None)


def _fingerprint(value: Any) -> str:
    try:
        encoded = json.dumps(
            _json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise HumanTaskError("task records require finite JSON values with string keys") from error
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_value(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _json_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value or any(char.isspace() for char in value):
        raise HumanTaskError(f"{name} must be a non-empty string without whitespace")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise HumanTaskError(f"{name} must be a non-empty string")


def _duration(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise HumanTaskError(f"{name} must be a non-negative integer")


def _timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise HumanTaskError("task timestamps must be ISO 8601 values") from error
    if parsed.tzinfo is None:
        raise HumanTaskError("task timestamps must include a timezone")
    if parsed.microsecond % 1000:
        raise HumanTaskError("task timestamps must use millisecond precision")
    return parsed


def _decimal(value: object, name: str) -> Decimal:
    try:
        if not isinstance(value, str):
            raise ValueError
        parsed = Decimal(value)
    except (ValueError, InvalidOperation) as error:
        raise HumanTaskError(f"{name} must be a finite non-negative decimal string") from error
    if not parsed.is_finite() or parsed < 0:
        raise HumanTaskError(f"{name} must be a finite non-negative decimal string")
    return parsed
