"""Simulate timed human decisions for a pending, blocked approval route."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .approval_routing import OwnerIdentityBinding, RoutePlanReadiness, check_pending_route_plan
from .approvals import ApprovalError, ApprovalRecord, RoleApprovalPolicy, approval_binding_hash
from .domain import ActionGateDecision, ApprovalRole, ReviewOutcome
from .human_task_service import HumanTaskService
from .human_tasks import (
    HumanLaborRate,
    HumanTaskPhase,
    HumanTaskReceipt,
    HumanTaskRequest,
    HumanTaskResult,
    HumanTaskScript,
    HumanTaskStatus,
    HumanTaskSubject,
    _fingerprint,
    _timestamp,
)


@dataclass(frozen=True, slots=True)
class ApprovalResponseScript:
    """Define one synthetic role response, schedule, and loaded labor rate."""

    script_id: str
    version: str
    requirement_id: str
    approver_id: str
    request_offset_ms: int
    timeout_ms: int
    phases: tuple[HumanTaskPhase, ...]
    labor_rate: HumanLaborRate
    decision: ReviewOutcome | None
    valid_for_ms: int | None
    reason: str | None

    def __post_init__(self) -> None:
        for name in ("script_id", "version", "requirement_id", "approver_id"):
            _identifier(getattr(self, name), name)
        for name in ("request_offset_ms", "timeout_ms"):
            _duration(getattr(self, name), name)
        if not isinstance(self.phases, tuple) or not self.phases or any(
            not isinstance(phase, HumanTaskPhase) for phase in self.phases
        ):
            raise ApprovalError("phases must contain HumanTaskPhase values")
        if not isinstance(self.labor_rate, HumanLaborRate):
            raise ApprovalError("labor_rate must be a HumanLaborRate value")
        if self.decision is None:
            if self.valid_for_ms is not None or self.reason is not None:
                raise ApprovalError("a nonresponse must not specify a decision validity or reason")
        elif isinstance(self.decision, ReviewOutcome) and self.decision in (
            ReviewOutcome.APPROVED, ReviewOutcome.REJECTED
        ):
            if type(self.valid_for_ms) is not int or self.valid_for_ms < 1:
                raise ApprovalError("valid_for_ms must be a positive integer for a decision")
            if not isinstance(self.reason, str) or not self.reason.strip():
                raise ApprovalError("reason must explain a completed decision")
        else:
            raise ApprovalError("decision must be approved, rejected, or absent")


@dataclass(frozen=True, slots=True)
class ApprovalSimulationResult:
    """Retain requests, completed work, and decisions without changing the gate."""

    readiness: RoutePlanReadiness
    receipts: tuple[HumanTaskReceipt, ...]
    task_results: tuple[HumanTaskResult, ...]
    approval_records: tuple[ApprovalRecord, ...]
    in_flight_requirement_ids: tuple[str, ...]


def simulate_pending_approvals(
    run_id: str,
    gate: ActionGateDecision,
    policy: RoleApprovalPolicy,
    owner_bindings: tuple[OwnerIdentityBinding, ...],
    scripts: tuple[ApprovalResponseScript, ...],
    as_of: str,
) -> ApprovalSimulationResult:
    """Release only completed synthetic decisions at the specified logical time."""
    _identifier(run_id, "run_id")
    readiness = check_pending_route_plan(gate, policy, owner_bindings)
    if not readiness.can_request:
        raise ApprovalError(f"pending route is not ready: {readiness.reason_code}")
    request = gate.approval_request
    plan = readiness.plan
    now = _timestamp(as_of)
    requested_at = _timestamp(request.requested_at)
    if now < requested_at:
        raise ApprovalError("as_of must not precede the pending request")
    try:
        configured = tuple(scripts)
    except TypeError as error:
        raise ApprovalError("scripts must be iterable") from error
    if any(not isinstance(script, ApprovalResponseScript) for script in configured):
        raise ApprovalError("scripts must contain ApprovalResponseScript values")
    required = {item.requirement_id: item for item in plan.requirements}
    if (
        len(configured) != len(required)
        or {script.requirement_id for script in configured} != set(required)
        or len({script.script_id for script in configured}) != len(configured)
    ):
        raise ApprovalError("scripts must identify each required role exactly once")
    by_requirement = {script.requirement_id: script for script in configured}
    principals = {principal.principal_id: principal for principal in policy.principals}
    requester = principals[plan.requester_id]
    approver_people = set()
    for requirement in plan.requirements:
        script = by_requirement[requirement.requirement_id]
        principal = principals.get(script.approver_id)
        if requirement.authority.role is ApprovalRole.SERVICE_OWNER and (
            script.approver_id != readiness.owner_binding.principal_id
        ):
            raise ApprovalError("response must name the bound service owner")
        if (
            principal is None or not principal.human
            or requirement.authority not in principal.grants
        ):
            raise ApprovalError("response approver must hold the required role")
        if requester.human and principal.person_id == requester.person_id:
            raise ApprovalError("requester cannot approve the pending route")
        if principal.person_id in approver_people:
            raise ApprovalError("responses require distinct human approvers")
        approver_people.add(principal.person_id)
        if script.labor_rate.role != requirement.authority.role.value:
            raise ApprovalError("labor rate role must match the approval role")

    binding_hash = approval_binding_hash(run_id, gate.proposal, plan)
    subject = HumanTaskSubject(
        "approval_request", request.request_id,
        _fingerprint((run_id, gate, policy, readiness.owner_binding)),
    )
    service = HumanTaskService(run_id, request.requested_at, tuple(
        _task_script(by_requirement[item.requirement_id], subject)
        for item in plan.requirements
    ))
    receipts = []
    results = []
    records = []
    pending = []
    for requirement in plan.requirements:
        script = by_requirement[requirement.requirement_id]
        requested = _at(requested_at, script.request_offset_ms)
        if requested > now:
            pending.append(requirement.requirement_id)
            continue
        task_request = HumanTaskRequest(
            f"{request.request_id}-{requirement.requirement_id}", run_id,
            _task_type(requirement.requirement_id), subject, plan.requester_id,
            requested.isoformat(), script.timeout_ms,
            "Obtain a decision on the scoped pending action request.",
        )
        receipt = service.submit(task_request)
        receipts.append(receipt)
        result = service.collect(receipt.task_id, as_of)
        if result is None:
            pending.append(requirement.requirement_id)
            continue
        results.append(result)
        if result.status is not HumanTaskStatus.COMPLETED:
            continue
        observation = result.evidence_event.payload["observation"]
        decision = ReviewOutcome(observation["decision"])
        records.append(ApprovalRecord(
            f"{request.request_id}-{requirement.requirement_id}", run_id,
            request.proposal_id, requirement.requirement_id, result.worker_id,
            binding_hash, decision, result.completed_at,
            _at(_timestamp(result.completed_at), observation["valid_for_ms"]).isoformat(),
            observation["reason"],
        ))
    return ApprovalSimulationResult(
        readiness, tuple(receipts), tuple(results), tuple(records), tuple(pending),
    )


def _task_script(script: ApprovalResponseScript, subject: HumanTaskSubject) -> HumanTaskScript:
    observation = None if script.decision is None else {
        "decision": script.decision.value,
        "valid_for_ms": script.valid_for_ms,
        "reason": script.reason,
    }
    return HumanTaskScript(
        script.script_id, script.version, _task_type(script.requirement_id), subject,
        script.approver_id, script.labor_rate, script.phases,
        HumanTaskStatus.NO_RESPONSE if observation is None else HumanTaskStatus.COMPLETED,
        observation,
    )


def _task_type(requirement_id: str) -> str:
    return f"approval_{requirement_id}"


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise ApprovalError(f"{name} must be a non-empty string without whitespace")


def _duration(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ApprovalError(f"{name} must be a non-negative integer")


def _at(start: datetime, offset_ms: int) -> datetime:
    try:
        return (start.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms))
    except OverflowError as error:
        raise ApprovalError("approval timing exceeds the supported timestamp range") from error
