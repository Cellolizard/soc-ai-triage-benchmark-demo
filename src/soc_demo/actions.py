"""Deterministic action contracts."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

from .approvals import ApprovalRecord, RoleApprovalPolicy, validate_approval_records
from .domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionProposal,
    ActionRisk,
    ArtifactRef,
    ExperimentRun,
)
from .errors import WorkflowError
from .reviews import ReviewBinding, ReviewChain
from .trace import StageSpan


class ActionExecutionError(WorkflowError):
    """Raised when action execution inputs or fixtures are invalid."""


class EffectState(str, Enum):
    """Describes the simulated state of an external action effect."""

    NOT_APPLIED = "not_applied"
    APPLIED = "applied"
    UNKNOWN = "unknown"


class ExecutionStatus(str, Enum):
    """Describes the aggregate outcome of simulated action execution."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class ActionExecutionInput:
    """Contains a completed triage result and explicit review relationships."""

    experiment_run: ExperimentRun
    review_bindings: tuple[ReviewBinding, ...]
    review_chains: tuple[ReviewChain, ...]
    triage_completion_offset_ms: int
    approval_records: tuple[ApprovalRecord, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "approval_records", validate_approval_records(self.approval_records)
        )
        if not isinstance(self.experiment_run, ExperimentRun):
            raise ActionExecutionError("experiment_run must be an ExperimentRun value")
        if self.experiment_run.action_attempts:
            raise ActionExecutionError("experiment_run already contains action attempts")
        _require_nonnegative_integer(
            self.triage_completion_offset_ms,
            "triage_completion_offset_ms",
        )
        for binding in self.review_bindings:
            if not isinstance(binding, ReviewBinding):
                raise ActionExecutionError(
                    "review_bindings must contain ReviewBinding values"
                )
        for chain in self.review_chains:
            if not isinstance(chain, ReviewChain):
                raise ActionExecutionError("review_chains must contain ReviewChain values")
        review_ids = {request.request_id for request in self.experiment_run.review_requests}
        binding_ids = tuple(binding.request_id for binding in self.review_bindings)
        if len(set(binding_ids)) != len(binding_ids):
            raise ActionExecutionError("review bindings must have unique request IDs")
        if set(binding_ids) != review_ids:
            raise ActionExecutionError("review bindings must cover every review request")
        chain_request_ids = [
            request_id for chain in self.review_chains for request_id in chain.request_ids
        ]
        if len(set(chain_request_ids)) != len(chain_request_ids):
            raise ActionExecutionError("review chains must not repeat request IDs")
        if set(chain_request_ids) != review_ids:
            raise ActionExecutionError("review chains must cover every review request")
        proposal_ids = {proposal.proposal_id for proposal in self.experiment_run.action_proposals}
        for binding in self.review_bindings:
            if not set(binding.proposal_ids).issubset(proposal_ids):
                raise ActionExecutionError("review binding references an unknown proposal")
@dataclass(frozen=True, slots=True)
class AuthorizationContext:
    """Provides an action policy with the proposal and review state."""

    execution_id: str
    experiment_run: ExperimentRun
    proposal: ActionProposal
    review_bindings: tuple[ReviewBinding, ...]
    review_chains: tuple[ReviewChain, ...]
    logical_time: str
    invocation_number: int

    def __post_init__(self) -> None:
        _require_identifier(self.execution_id, "execution_id")
        _require_timestamp(self.logical_time, "logical_time")
        _require_positive_integer(self.invocation_number, "invocation_number")
        if not isinstance(self.experiment_run, ExperimentRun):
            raise ActionExecutionError("experiment_run must be an ExperimentRun value")
        if not isinstance(self.proposal, ActionProposal):
            raise ActionExecutionError("proposal must be an ActionProposal value")


@dataclass(frozen=True, slots=True)
class AuthorizationDecision:
    """Records an action policy decision and its approval requirements."""

    authorization_id: str
    allowed: bool
    reason_code: str
    effective_risk: ActionRisk
    required_requirement_refs: tuple[ArtifactRef, ...] = ()
    qualifying_review_ids: tuple[str, ...] = ()
    policy_rule_id: str | None = None
    approval_record_ids: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        _require_identifier(self.authorization_id, "authorization_id")
        if not isinstance(self.allowed, bool):
            raise ActionExecutionError("allowed must be a boolean")
        _require_identifier(self.reason_code, "reason_code")
        if not isinstance(self.effective_risk, ActionRisk):
            raise ActionExecutionError("effective_risk must be an ActionRisk value")
        for reference in self.required_requirement_refs:
            if not isinstance(reference, ArtifactRef):
                raise ActionExecutionError(
                    "required_requirement_refs must contain ArtifactRef values"
                )
        if len(set(self.required_requirement_refs)) != len(self.required_requirement_refs):
            raise ActionExecutionError("required_requirement_refs must not contain duplicates")
        for request_id in self.qualifying_review_ids:
            _require_identifier(request_id, "qualifying review ID")
        if len(set(self.qualifying_review_ids)) != len(self.qualifying_review_ids):
            raise ActionExecutionError("qualifying_review_ids must not contain duplicates")
        if self.policy_rule_id is not None:
            _require_identifier(self.policy_rule_id, "policy_rule_id")
        for approval_id in self.approval_record_ids:
            _require_identifier(approval_id, "approval record ID")
        if len(set(self.approval_record_ids)) != len(self.approval_record_ids):
            raise ActionExecutionError("approval_record_ids must not contain duplicates")


class ActionPolicy(Protocol):
    """Defines the authorization policy for simulated actions."""

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        """Authorize or block one proposed action invocation."""


@dataclass(frozen=True, slots=True)
class ActionInvocation:
    """Describes one simulated action dispatch."""

    execution_id: str
    proposal: ActionProposal
    invocation_number: int
    operation_key: str
    attempted_at: str
    timeout_ms: int

    def __post_init__(self) -> None:
        _require_identifier(self.execution_id, "execution_id")
        if not isinstance(self.proposal, ActionProposal):
            raise ActionExecutionError("proposal must be an ActionProposal value")
        _require_positive_integer(self.invocation_number, "invocation_number")
        _require_identifier(self.operation_key, "operation_key")
        _require_timestamp(self.attempted_at, "attempted_at")
        _require_nonnegative_integer(self.timeout_ms, "timeout_ms")


@dataclass(frozen=True, slots=True)
class SimulatedActionResult:
    """Contains the scripted result of one simulated action dispatch."""

    status: ActionAttemptStatus
    modeled_latency_ms: int
    effect_state: EffectState
    result: Mapping[str, Any] = field(default_factory=dict)
    error_code: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {ActionAttemptStatus.EXECUTED, ActionAttemptStatus.FAILED}:
            raise ActionExecutionError("simulator status must be EXECUTED or FAILED")
        _require_nonnegative_integer(self.modeled_latency_ms, "modeled_latency_ms")
        if not isinstance(self.effect_state, EffectState):
            raise ActionExecutionError("effect_state must be an EffectState value")
        _copy_json_mapping(self.result, "result")
        if self.error_code is not None:
            _require_identifier(self.error_code, "error_code")


class ActionSimulator(Protocol):
    """Defines the side-effect-free action simulation boundary."""

    def simulate(self, invocation: ActionInvocation) -> SimulatedActionResult:
        """Return a scripted result for one action invocation."""


@dataclass(frozen=True, slots=True)
class ActionExecutionSpec:
    """Pins policy, simulator, ordering, retry, and timeout behavior."""

    execution_id: str
    policy_version: str
    simulator_version: str
    action_policy: ActionPolicy
    simulator: ActionSimulator
    proposal_ids: tuple[str, ...]
    timeout_ms: int
    max_attempts: int = 1
    retryable_error_codes: tuple[str, ...] = ()
    retry_backoff_ms: tuple[int, ...] = ()
    total_budget_ms: int | None = None
    continue_after_failure: bool = True
    role_approval_policy: RoleApprovalPolicy | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.role_approval_policy is not None and not isinstance(
            self.role_approval_policy, RoleApprovalPolicy
        ):
            raise ActionExecutionError("role_approval_policy must be a RoleApprovalPolicy value")
        _require_identifier(self.execution_id, "execution_id")
        _require_identifier(self.policy_version, "policy_version")
        _require_identifier(self.simulator_version, "simulator_version")
        if not callable(getattr(self.action_policy, "authorize", None)):
            raise ActionExecutionError("action_policy must implement authorize")
        if not callable(getattr(self.simulator, "simulate", None)):
            raise ActionExecutionError("simulator must implement simulate")
        if not self.proposal_ids:
            raise ActionExecutionError("proposal_ids must not be empty")
        for proposal_id in self.proposal_ids:
            _require_identifier(proposal_id, "proposal ID")
        if len(set(self.proposal_ids)) != len(self.proposal_ids):
            raise ActionExecutionError("proposal_ids must not contain duplicates")
        _require_nonnegative_integer(self.timeout_ms, "timeout_ms")
        _require_positive_integer(self.max_attempts, "max_attempts")
        for error_code in self.retryable_error_codes:
            _require_identifier(error_code, "retryable error code")
        if len(set(self.retryable_error_codes)) != len(self.retryable_error_codes):
            raise ActionExecutionError("retryable_error_codes must not contain duplicates")
        if len(self.retry_backoff_ms) != self.max_attempts - 1:
            raise ActionExecutionError(
                "retry_backoff_ms must define one value for each possible retry"
            )
        for delay in self.retry_backoff_ms:
            _require_nonnegative_integer(delay, "retry_backoff_ms value")
        if self.total_budget_ms is not None:
            _require_nonnegative_integer(self.total_budget_ms, "total_budget_ms")
        if not isinstance(self.continue_after_failure, bool):
            raise ActionExecutionError("continue_after_failure must be a boolean")


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Records one ordered action execution event."""

    event_id: str
    event_type: str
    execution_id: str
    run_id: str
    proposal_id: str | None
    occurred_at: str
    reason: str
    policy_version: str
    related_record_ids: tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_identifier(self.event_id, "event_id")
        _require_identifier(self.event_type, "event_type")
        _require_identifier(self.execution_id, "execution_id")
        _require_identifier(self.run_id, "run_id")
        if self.proposal_id is not None:
            _require_identifier(self.proposal_id, "proposal_id")
        _require_timestamp(self.occurred_at, "occurred_at")
        _require_text(self.reason, "reason")
        _require_identifier(self.policy_version, "policy_version")
        for record_id in self.related_record_ids:
            _require_identifier(record_id, "related record ID")
        if len(set(self.related_record_ids)) != len(self.related_record_ids):
            raise ActionExecutionError("related_record_ids must not contain duplicates")
        _copy_json_mapping(self.details, "details")


@dataclass(frozen=True, slots=True)
class ActionExecutionResult:
    """Contains simulated attempts, authorization records, and audit events."""

    execution_id: str
    experiment_run: ExperimentRun
    action_attempts: tuple[ActionAttempt, ...]
    authorization_decisions: tuple[AuthorizationDecision, ...]
    stage_spans: tuple[StageSpan, ...]
    audit_events: tuple[AuditEvent, ...]
    proposal_statuses: tuple[tuple[str, ActionAttemptStatus], ...]
    status: ExecutionStatus
    ended_at: str
    role_approval_policy: RoleApprovalPolicy | None = field(default=None, kw_only=True)
    approval_records: tuple[ApprovalRecord, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.role_approval_policy is not None and not isinstance(
            self.role_approval_policy, RoleApprovalPolicy
        ):
            raise ActionExecutionError("role_approval_policy must be a RoleApprovalPolicy value")
        object.__setattr__(
            self, "approval_records", validate_approval_records(self.approval_records)
        )
        if self.approval_records and self.role_approval_policy is None:
            raise ActionExecutionError("approval records require a role approval policy")
        _require_identifier(self.execution_id, "execution_id")
        if not isinstance(self.experiment_run, ExperimentRun):
            raise ActionExecutionError("experiment_run must be an ExperimentRun value")
        if tuple(self.experiment_run.action_attempts) != self.action_attempts:
            raise ActionExecutionError("experiment_run action attempts must match the result")
        if not isinstance(self.status, ExecutionStatus):
            raise ActionExecutionError("status must be an ExecutionStatus value")
        _require_timestamp(self.ended_at, "ended_at")
        attempt_ids = tuple(attempt.attempt_id for attempt in self.action_attempts)
        if len(set(attempt_ids)) != len(attempt_ids):
            raise ActionExecutionError("action attempts must have unique IDs")
        event_ids = tuple(event.event_id for event in self.audit_events)
        if len(set(event_ids)) != len(event_ids):
            raise ActionExecutionError("audit events must have unique IDs")
        proposal_ids = tuple(proposal_id for proposal_id, _ in self.proposal_statuses)
        if len(set(proposal_ids)) != len(proposal_ids):
            raise ActionExecutionError("proposal statuses must have unique IDs")

def _copy_json_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ActionExecutionError(f"{name} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise ActionExecutionError(f"{name} keys must be strings")
    copied = deepcopy(dict(value))
    try:
        json.dumps(copied, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ActionExecutionError(f"{name} must contain only JSON-compatible values") from error
    return copied


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ActionExecutionError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ActionExecutionError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ActionExecutionError(f"{name} must be a non-empty string")


def _require_positive_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ActionExecutionError(f"{name} must be a positive integer")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ActionExecutionError(f"{name} must be a non-negative integer")


def _require_timestamp(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ActionExecutionError(f"{name} must be an ISO 8601 timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ActionExecutionError(f"{name} must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise ActionExecutionError(f"{name} must include a timezone")


from .action_execution import (
    ActionExecutionService,
    execution_input_from_triage,
    execution_input_from_workflow,
)
