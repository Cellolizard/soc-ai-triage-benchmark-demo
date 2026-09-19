"""Reconcile saved metrics with their source run records."""

from collections import Counter
from dataclasses import fields
from typing import Any

from .actions import ActionExecutionResult, AuditEvent, AuthorizationDecision
from .action_gates.message_quarantine import routing_matches_gate
from .approvals import (
    ApprovalPlan,
    ApprovalPrincipal,
    ApprovalRecord,
    ApprovalRequirement,
    ApprovalRole,
    AuthorityScope,
    RoleApprovalPolicy,
    RoleGrant,
    check_role_approvals,
    validate_approval_records,
)
from .decision_contracts import DecisionContract, DecisionQuestion, validate_evidence_references
from .domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    ActionRoutingStatus,
    ActionRisk,
    ActionTargetScope,
    AnalystTier,
    ArtifactRef,
    CacheMode,
    DecisionRecord,
    EnrichmentAttempt,
    Event,
    EventFinding,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    ExperimentRun,
    Judgment,
    PendingApprovalRequest,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    RunMode,
    SchemaError,
)
from .experiment import AnalystCostModel, AnalystRate, ExperimentInput, TriageResult
from .failures import RunFailure
from .human_tasks import (
    HumanLaborRate, HumanTaskPhase, HumanTaskPhaseKind, HumanTaskRequest, HumanTaskResult,
    HumanTaskScript, HumanTaskStatus, HumanTaskSubject,
)
from .investigation import InvestigationConfig, InvestigationTrace, InvestigationTurn
from .investigation_validation import restore_investigation_case
from .metric_records import CostBreakdown, RunMetrics, RunTrace
from .metrics import calculate_run_metrics
from .mcp import McpToolDefinition, McpToolExecution, McpToolExecutionStatus
from .models import ToolCall
from .scenarios import load_scenario, validate_scenario_ref
from .trace import StageSpan


def validate_snapshot_metrics(document: dict[str, Any], metrics: RunMetrics) -> None:
    """Reject missing source records or metrics that disagree with them."""
    inputs = document["experiment_input"]
    triage = document["triage_result"]
    action = document["action_result"]
    _require_fields(ExperimentInput, inputs)
    _require_fields(TriageResult, triage)
    if action is not None:
        _require_fields(ActionExecutionResult, action)
    run = _record(ExperimentRun, (action or triage)["experiment_run"])
    if action is not None:
        _validate_role_approvals(action, run)
    scenario = load_scenario(inputs["scenario"])
    validate_scenario_ref(scenario, run.scenario_ref)
    failure = _record(RunFailure, triage["failure"]) if triage["failure"] is not None else None
    spans = _records(StageSpan, triage["stage_spans"])
    cost = _record(CostBreakdown, triage["cost"])
    case = scenario.case
    investigation = triage.get("investigation")
    if investigation is not None:
        case = restore_investigation_case(
            case, _record(ExperimentRun, triage["experiment_run"]),
            _record(InvestigationTrace, investigation),
            _record(InvestigationConfig, document["investigation_config"]), spans, cost,
            _record(AnalystCostModel, inputs["spec"]["analyst_cost_model"]),
            schema_version=document["schema_version"],
            model_requests=triage["model_requests"],
            model_responses=triage["model_responses"],
            typesafe_requests=triage["typesafe_requests"],
            typesafe_responses=triage["typesafe_responses"],
            expected_sop_bundle=inputs["sop_bundle"],
            expected_decision_contract=(
                _record(DecisionContract, inputs["decision_contract"]).as_input()
                if inputs.get("decision_contract") is not None else None
            ),
            failure=triage["failure"],
        )
    _validate_action_gate_evidence(run, case)
    if inputs.get("decision_contract") is not None:
        contract = _record(DecisionContract, inputs["decision_contract"])
        for decision in run.decisions:
            contract.validate(
                decision, case, run.enrichment_attempts, run.action_proposals
            )
    else:
        for decision in run.decisions:
            if investigation is not None or any(
                judgment.event_findings for judgment in decision.judgments
            ):
                validate_evidence_references(
                    decision, case, run.enrichment_attempts, run.action_proposals
                )
    if (triage["status"] == "failed") != (failure is not None):
        raise SchemaError("failed triage requires a failure record")
    if action is not None:
        spans += _records(StageSpan, action["stage_spans"])
    trace = RunTrace(
        experiment_run=run,
        stage_spans=spans,
        cost=cost,
        audit_events=_records(AuditEvent, action["audit_events"]) if action is not None else (),
        scenario_family=scenario.family.value,
        severity=scenario.severity.value,
        failure=failure,
    )
    if metrics != calculate_run_metrics(trace):
        raise SchemaError("snapshot metrics do not match the source records")
    if any(span.end_offset_ms > metrics.total_latency_ms for span in spans):
        raise SchemaError("snapshot stage extends beyond the recorded run")


def _record(record_type, value):
    _require_fields(record_type, value)
    converted = dict(value)
    for name, converter in _CONVERTERS.get(record_type, {}).items():
        if name in value:
            converted[name] = converter(value[name])
    return record_type(**converted)


def _require_fields(record_type, value):
    expected = {field.name for field in fields(record_type) if field.init}
    optional = {
        ExperimentInput: {"decision_contract"},
        TriageResult: {"investigation"},
        InvestigationConfig: {"max_mcp_tool_calls", "mcp_tool_definitions"},
        InvestigationTrace: {"turns", "mcp_tool_executions"},
        McpToolExecution: {"model_call_id"},
        Judgment: {"event_findings"},
        ActionExecutionResult: {"role_approval_policy", "approval_records"},
        AuthorizationDecision: {"approval_record_ids"},
        ExperimentRun: {"action_gate_decisions"},
        ActionProposal: {"target_scope"},
        ActionGateDecision: {"approval_request", "routing_status"},
        ReviewRequest: {"assessment_question_id"},
    }.get(record_type, set())
    if (
        not isinstance(value, dict)
        or set(value) - expected
        or (expected - set(value)) - optional
    ):
        raise SchemaError("saved record fields do not match the snapshot schema")


def _tuple(value):
    if not isinstance(value, list):
        raise SchemaError("saved record sequences must be JSON arrays")
    return tuple(value)


def _records(record_type, values):
    return tuple(_record(record_type, value) for value in _tuple(values))


def _validate_role_approvals(action, run):
    approvals = validate_approval_records(
        _records(ApprovalRecord, action.get("approval_records", []))
    )
    decisions = _records(AuthorizationDecision, action["authorization_decisions"])
    known = {record.approval_id for record in approvals}
    if any(set(decision.approval_record_ids) - known for decision in decisions):
        raise SchemaError("authorization references an unknown approval record")
    value = action.get("role_approval_policy")
    if value is None:
        if approvals:
            raise SchemaError("approval records require a role approval policy")
        return
    policy = _record(RoleApprovalPolicy, value)
    proposals = {proposal.proposal_id: proposal for proposal in run.action_proposals}
    for attempt in run.action_attempts:
        if attempt.status not in {ActionAttemptStatus.EXECUTED, ActionAttemptStatus.FAILED}:
            continue
        check = check_role_approvals(
            policy, run.run_id, proposals[attempt.proposal_id], approvals, attempt.attempted_at
        )
        if not check.allowed:
            raise SchemaError("recorded action invocation lacks required role approvals")


def _validate_action_gate_evidence(run, case):
    known = Counter([("case", case.case_id)])
    for source_type, records, attribute in (
        ("alert", case.alerts, "alert_id"),
        ("event", case.events, "event_id"),
        ("entity", case.entities, "entity_id"),
        ("enrichment", run.enrichment_attempts, "attempt_id"),
    ):
        known.update((source_type, getattr(record, attribute)) for record in records)
    for gate in run.action_gate_decisions:
        if not routing_matches_gate(gate, run.enrichment_attempts):
            raise SchemaError("saved action route does not match its mailbox evidence")
        refs = list(gate.proposal.evidence_refs)
        refs.extend(
            reference for condition in gate.conditions
            for reference in condition.evidence_refs
        )
        if gate.approval_request is not None:
            refs.extend(gate.approval_request.evidence_refs)
        if any(
            known[(reference.source_type, reference.reference_id)] != 1
            for reference in refs
        ):
            raise SchemaError("action gate evidence must identify one available source record")


_CONVERTERS = {
    InvestigationConfig: {
        "scripts": lambda value: _records(HumanTaskScript, value),
        "mcp_tool_definitions": lambda value: _records(McpToolDefinition, value),
    },
    InvestigationTrace: {
        "configuration_ref": lambda value: _record(ArtifactRef, value),
        "task_results": lambda value: _records(HumanTaskResult, value),
        "turn_offsets_ms": _tuple,
        "turns": lambda value: _records(InvestigationTurn, value),
        "mcp_tool_executions": lambda value: _records(McpToolExecution, value),
    },
    InvestigationTurn: {"model_request_ids": _tuple},
    McpToolExecution: {
        "tool_call": lambda value: _record(ToolCall, value),
        "status": McpToolExecutionStatus,
    },
    HumanTaskScript: {
        "subject": lambda value: _record(HumanTaskSubject, value),
        "labor_rate": lambda value: _record(HumanLaborRate, value),
        "phases": lambda value: _records(HumanTaskPhase, value),
        "outcome": HumanTaskStatus,
    },
    HumanTaskPhase: {"kind": HumanTaskPhaseKind},
    HumanTaskRequest: {"subject": lambda value: _record(HumanTaskSubject, value)},
    HumanTaskResult: {
        "request": lambda value: _record(HumanTaskRequest, value),
        "script_ref": lambda value: _record(ArtifactRef, value),
        "labor_rate": lambda value: _record(HumanLaborRate, value),
        "status": HumanTaskStatus,
        "stage_spans": lambda value: _records(StageSpan, value),
        "evidence_event": lambda value: _record(Event, value) if value is not None else None,
    },
    AnalystCostModel: {"rates": lambda value: _records(AnalystRate, value)},
    AnalystRate: {"tier": AnalystTier},
    RoleApprovalPolicy: {
        "principals": lambda value: _records(ApprovalPrincipal, value),
        "scopes": lambda value: _records(AuthorityScope, value),
        "plans": lambda value: _records(ApprovalPlan, value),
    },
    ApprovalPrincipal: {"grants": lambda value: _records(RoleGrant, value)},
    ApprovalPlan: {"requirements": lambda value: _records(ApprovalRequirement, value)},
    ApprovalRequirement: {"authority": lambda value: _record(RoleGrant, value)},
    RoleGrant: {"role": ApprovalRole},
    ApprovalRecord: {"outcome": ReviewOutcome},
    AuthorizationDecision: {
        "effective_risk": ActionRisk,
        "required_requirement_refs": lambda value: _records(ArtifactRef, value),
        "qualifying_review_ids": _tuple,
        "approval_record_ids": _tuple,
    },
    DecisionContract: {"questions": lambda value: _records(DecisionQuestion, value)},
    ExperimentRun: {
        "scenario_ref": lambda value: _record(ArtifactRef, value),
        "sop_bundle_ref": lambda value: _record(ArtifactRef, value),
        "configuration_ref": lambda value: _record(ArtifactRef, value),
        "arm": ExperimentArm,
        "mode": RunMode,
        "cache_mode": CacheMode,
        "decisions": lambda value: _records(DecisionRecord, value),
        "enrichment_attempts": lambda value: _records(EnrichmentAttempt, value),
        "action_proposals": lambda value: _records(ActionProposal, value),
        "action_attempts": lambda value: _records(ActionAttempt, value),
        "action_gate_decisions": lambda value: _records(ActionGateDecision, value),
        "review_requests": lambda value: _records(ReviewRequest, value),
    },
    DecisionRecord: {
        "judgments": lambda value: _records(Judgment, value),
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "proposed_action_ids": _tuple,
    },
    Judgment: {
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "event_findings": lambda value: _records(EventFinding, value),
    },
    EventFinding: {"evidence_refs": lambda value: _records(EvidenceRef, value)},
    EnrichmentAttempt: {"evidence_status": EvidenceStatus},
    ActionProposal: {
        "risk": ActionRisk,
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "target_scope": lambda value: (
            _record(ActionTargetScope, value) if value is not None else None
        ),
    },
    ActionGateCondition: {
        "status": ActionGateConditionStatus,
        "evidence_refs": lambda value: _records(EvidenceRef, value),
    },
    ActionGateDecision: {
        "proposal": lambda value: _record(ActionProposal, value),
        "outcome": ActionGateOutcome,
        "routing_status": lambda value: (
            ActionRoutingStatus(value) if value is not None else None
        ),
        "conditions": lambda value: _records(ActionGateCondition, value),
        "requirement_ref": lambda value: (
            _record(ArtifactRef, value) if value is not None else None
        ),
        "approval_request": lambda value: (
            _record(PendingApprovalRequest, value) if value is not None else None
        ),
    },
    PendingApprovalRequest: {
        "required_roles": lambda value: tuple(ApprovalRole(item) for item in _tuple(value)),
        "requirement_refs": lambda value: _records(ArtifactRef, value),
        "evidence_refs": lambda value: _records(EvidenceRef, value),
    },
    ActionAttempt: {"status": ActionAttemptStatus},
    ReviewRequest: {
        "analyst_tier": AnalystTier,
        "permitted_responses": _tuple,
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "resolution": lambda value: _record(ReviewResolution, value) if value is not None else None,
    },
    ReviewResolution: {"outcome": ReviewOutcome},
    StageSpan: {"record_ids": _tuple},
    AuditEvent: {"related_record_ids": _tuple},
}
