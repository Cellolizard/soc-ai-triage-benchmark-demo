"""Simulate timed human decisions for a pending, blocked approval route."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

from .action_scripts import ActionSimulationScript
from .approval_routing import OwnerIdentityBinding, RoutePlanReadiness, check_pending_route_plan
from .approvals import ApprovalError, ApprovalRecord, RoleApprovalPolicy, approval_binding_hash
from .domain import ActionGateDecision, ActionReleaseDecision, ApprovalRole, ReviewOutcome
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
    _decimal,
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

    def __post_init__(self) -> None:
        if not isinstance(self.readiness, RoutePlanReadiness):
            raise ApprovalError("readiness must be a RoutePlanReadiness value")
        for name, values, record_type in (
            ("receipts", self.receipts, HumanTaskReceipt),
            ("task_results", self.task_results, HumanTaskResult),
            ("approval_records", self.approval_records, ApprovalRecord),
        ):
            if not isinstance(values, tuple) or any(
                not isinstance(value, record_type) for value in values
            ):
                raise ApprovalError(f"{name} must contain {record_type.__name__} values")
        if not isinstance(self.in_flight_requirement_ids, tuple) or any(
            not isinstance(item, str) or not item for item in self.in_flight_requirement_ids
        ):
            raise ApprovalError("in_flight_requirement_ids must contain identifiers")
        if len(set(self.in_flight_requirement_ids)) != len(self.in_flight_requirement_ids):
            raise ApprovalError("in_flight_requirement_ids must be unique")


@dataclass(frozen=True, slots=True)
class ApprovalSimulationPlan:
    """Pin the synthetic identities and responses for one pending approval route."""

    policy: RoleApprovalPolicy
    owner_bindings: tuple[OwnerIdentityBinding, ...]
    scripts: tuple[ApprovalResponseScript, ...]
    action_script: ActionSimulationScript | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.policy, RoleApprovalPolicy):
            raise ApprovalError("policy must be a RoleApprovalPolicy value")
        if not isinstance(self.owner_bindings, tuple) or any(
            not isinstance(item, OwnerIdentityBinding) for item in self.owner_bindings
        ):
            raise ApprovalError("owner_bindings must contain OwnerIdentityBinding values")
        if not isinstance(self.scripts, tuple) or any(
            not isinstance(item, ApprovalResponseScript) for item in self.scripts
        ):
            raise ApprovalError("scripts must contain ApprovalResponseScript values")
        if self.action_script is not None and not isinstance(
            self.action_script, ActionSimulationScript
        ):
            raise ApprovalError("action_script must be an ActionSimulationScript value")


@dataclass(frozen=True, slots=True)
class ApprovalSimulationTrace:
    """Bind synthetic approval work to its route and accounting baseline."""

    gate_id: str
    plan: ApprovalSimulationPlan
    as_of: str
    result: ApprovalSimulationResult
    base_ended_at: str
    base_analyst_cost_usd: str
    base_unknown_charge_count: int
    base_stage_span_count: int
    release_decision: ActionReleaseDecision | None = None

    def __post_init__(self) -> None:
        _identifier(self.gate_id, "gate_id")
        if not isinstance(self.plan, ApprovalSimulationPlan):
            raise ApprovalError("plan must be an ApprovalSimulationPlan value")
        _timestamp(self.as_of)
        _timestamp(self.base_ended_at)
        if not isinstance(self.result, ApprovalSimulationResult):
            raise ApprovalError("result must be an ApprovalSimulationResult value")
        _decimal(self.base_analyst_cost_usd, "base_analyst_cost_usd")
        _duration(self.base_unknown_charge_count, "base_unknown_charge_count")
        _duration(self.base_stage_span_count, "base_stage_span_count")
        if self.release_decision is not None:
            if not isinstance(self.release_decision, ActionReleaseDecision):
                raise ApprovalError("release_decision must be an ActionReleaseDecision value")
            if self.release_decision.gate_id != self.gate_id:
                raise ApprovalError("release_decision must identify the simulated gate")
            if (
                self.result.readiness.plan is None
                or self.release_decision.proposal.proposal_id
                != self.result.readiness.plan.proposal_id
            ):
                raise ApprovalError("release_decision must match the approval plan")


def simulate_pending_approvals(
    run_id: str,
    gate: ActionGateDecision,
    policy: RoleApprovalPolicy,
    owner_bindings: tuple[OwnerIdentityBinding, ...],
    scripts: tuple[ApprovalResponseScript, ...],
    as_of: str,
    *,
    run_started_at: str | None = None,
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
    service_started_at = request.requested_at if run_started_at is None else run_started_at
    if _timestamp(service_started_at) > requested_at:
        raise ApprovalError("run_started_at must not follow the pending request")
    service = HumanTaskService(run_id, service_started_at, tuple(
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


def record_pending_approval_simulation(
    triage_result: TriageResult,
    plan: ApprovalSimulationPlan,
) -> TriageResult:
    """Add terminal A2 or A3 work to the run timeline and labor cost.

    Args:
        triage_result: Completed triage containing one pending approval gate.
        plan: Explicit role identities, owner bindings, and response scripts.

    Returns:
        TriageResult: A copy containing the approval trace and updated accounting.

    Raises:
        ApprovalError: The run has no unique pending approval route or the plan is invalid.
    """
    from .experiment import TriageResult

    if not isinstance(triage_result, TriageResult):
        raise ApprovalError("triage_result must be a TriageResult value")
    if not isinstance(plan, ApprovalSimulationPlan):
        raise ApprovalError("plan must be an ApprovalSimulationPlan value")
    if triage_result.approval_simulation is not None:
        raise ApprovalError("triage_result already contains an approval simulation")
    run = triage_result.experiment_run
    pending = tuple(
        gate for gate in run.action_gate_decisions
        if gate.approval_request is not None
        and gate.approval_request.authority_class in {"A2", "A3"}
    )
    if len(pending) != 1:
        raise ApprovalError("triage_result must contain one pending A2 or A3 route")
    gate = pending[0]
    as_of = _scheduled_cutoff(gate, plan.scripts)
    simulation = simulate_pending_approvals(
        run.run_id, gate, plan.policy, plan.owner_bindings, plan.scripts, as_of,
        run_started_at=run.started_at,
    )
    if simulation.in_flight_requirement_ids:
        raise ApprovalError("scheduled approval responses must reach a terminal state")

    task_spans = tuple(
        span for result in simulation.task_results for span in result.stage_spans
    )
    existing_span_ids = {span.stage_id for span in triage_result.stage_spans}
    if any(span.stage_id in existing_span_ids for span in task_spans):
        raise ApprovalError("approval task stages must not repeat existing stage IDs")
    labor_costs = tuple(
        Decimal(result.labor_cost_usd)
        for result in simulation.task_results
        if result.labor_cost_usd is not None
    )
    unknown_charges = sum(result.unknown_charge_count for result in simulation.task_results)
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        labor_cost = sum(labor_costs, Decimal(0))
        analyst_cost = Decimal(triage_result.cost.analyst_cost_usd) + labor_cost
    completed_at = max(
        (_timestamp(run.ended_at), *(
            _timestamp(result.completed_at) for result in simulation.task_results
        )),
    ).astimezone(timezone.utc).isoformat()
    trace = ApprovalSimulationTrace(
        gate.gate_id,
        plan,
        as_of,
        simulation,
        run.ended_at,
        triage_result.cost.analyst_cost_usd,
        triage_result.cost.unknown_charge_count,
        len(triage_result.stage_spans),
    )
    return replace(
        triage_result,
        experiment_run=replace(run, ended_at=completed_at),
        stage_spans=triage_result.stage_spans + task_spans,
        cost=replace(
            triage_result.cost,
            analyst_cost_usd=format(analyst_cost, "f"),
            unknown_charge_count=(
                triage_result.cost.unknown_charge_count + unknown_charges
            ),
        ),
        approval_simulation=trace,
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


def _scheduled_cutoff(
    gate: ActionGateDecision,
    scripts: tuple[ApprovalResponseScript, ...],
) -> str:
    request = gate.approval_request
    if request is None:
        raise ApprovalError("gate must contain a pending approval request")
    finish_offsets = tuple(
        script.request_offset_ms + min(
            sum(phase.duration_ms for phase in script.phases), script.timeout_ms,
        )
        for script in scripts
    )
    if not finish_offsets:
        raise ApprovalError("scripts must not be empty")
    return _at(_timestamp(request.requested_at), max(finish_offsets)).isoformat()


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
