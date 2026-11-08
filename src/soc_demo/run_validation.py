"""Reconcile saved metrics with their source run records."""

import hashlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import fields, replace
from datetime import timedelta
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from typing import Any

from .actions import (
    ActionExecutionResult,
    AuditEvent,
    AuthorizationDecision,
)
from .action_scripts import ActionSimulationScript, EffectState
from .action_gates import routing_matches_gate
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
from .approval_routing import OwnerIdentityBinding, RoutePlanReadiness
from .action_gates.approval_release import evaluate_a3_release
from .action_gates.endpoint_isolation_release import evaluate_endpoint_isolation_release
from .action_gates.export_restriction_release import evaluate_export_restriction_release
from .approval_simulation import (
    ApprovalResponseScript,
    ApprovalSimulationPlan,
    ApprovalSimulationResult,
    ApprovalSimulationTrace,
    simulate_pending_approvals,
)
from .decision_contracts import DecisionContract, DecisionQuestion, validate_evidence_references
from .decision_snapshot_validation import validate_decision_calls
from .domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionReleaseDecision,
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
    RequirementKind,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    RunMode,
    SchemaError,
    SopBundle,
    SopDocument,
    SopRequirement,
    to_json,
)
from .experiment import AnalystCostModel, AnalystRate, ExperimentInput, TriageResult
from .failures import RunFailure
from .human_tasks import (
    HumanLaborRate, HumanTaskPhase, HumanTaskPhaseKind, HumanTaskReceipt,
    HumanTaskRequest, HumanTaskResult, HumanTaskScript, HumanTaskStatus,
    HumanTaskSubject,
    _timestamp,
)
from .investigation import InvestigationConfig, InvestigationTrace, InvestigationTurn
from .investigation_validation import restore_investigation_case
from .metric_records import CostBreakdown, RunMetrics, RunTrace
from .metrics import calculate_run_metrics
from .mcp import McpToolDefinition, McpToolExecution, McpToolExecutionStatus
from .models import ToolCall
from .scenarios import load_scenario, validate_scenario_ref
from .sops import ResolvedSopBundle
from .trace import StageSpan


def validate_snapshot_metrics(document: dict[str, Any], metrics: RunMetrics) -> None:
    """Reject missing source records or metrics that disagree with them."""
    workflow_version = document.get("workflow_schema_version", document["schema_version"])
    inputs = document["experiment_input"]
    triage = document["triage_result"]
    action = document["action_result"]
    _require_fields(ExperimentInput, inputs)
    _require_fields(TriageResult, triage)
    if action is not None:
        _require_fields(ActionExecutionResult, action)
    triage_run = _record(ExperimentRun, triage["experiment_run"])
    run = _record(ExperimentRun, (action or triage)["experiment_run"])
    if action is not None:
        _validate_role_approvals(action, run)
    scenario = load_scenario(inputs["scenario"])
    validate_scenario_ref(scenario, run.scenario_ref)
    failure = _record(RunFailure, triage["failure"]) if triage["failure"] is not None else None
    spans = _records(StageSpan, triage["stage_spans"])
    cost = _record(CostBreakdown, triage["cost"])
    if document["schema_version"] == 7:
        provider_unknown = validate_decision_calls(document, triage_run, spans, cost, failure)
        tasks = (triage.get("investigation") or {}).get("task_results", [])
        approval_tasks = (triage.get("approval_simulation") or {}).get("result", {}).get("task_results", [])
        unknown = (
            provider_unknown
            + sum(item.cost_usd is None for item in run.enrichment_attempts)
            + sum(task["labor_cost_usd"] is None for task in (*tasks, *approval_tasks))
        )
        if cost.unknown_charge_count != unknown:
            raise SchemaError("decision run unknown charge count does not match its records")
        if action and any(span["kind"] == "decision_model_call" for span in action["stage_spans"]):
            raise SchemaError("decision calls must be linked to triage stages")
    approval_simulation = (
        _record(ApprovalSimulationTrace, triage["approval_simulation"])
        if triage.get("approval_simulation") is not None else None
    )
    analyst_cost_model = _record(AnalystCostModel, inputs["spec"]["analyst_cost_model"])
    approval_stage_ids = _validate_approval_simulation(
        approval_simulation,
        triage,
        triage_run,
        spans,
        cost,
        inputs["spec"]["configuration"]["settings"],
        analyst_cost_model,
        workflow_version,
    )
    case = scenario.case
    investigation = triage.get("investigation")
    if investigation is not None:
        investigation_run = triage_run
        if approval_simulation is not None and workflow_version == 6:
            release_start = (approval_simulation.base_stage_span_count
                             + len(approval_stage_ids))
            release_ids = {record_id for span in spans[release_start:]
                           for record_id in span.record_ids}
            investigation_run = replace(triage_run, enrichment_attempts=tuple(
                attempt for attempt in triage_run.enrichment_attempts
                if attempt.attempt_id not in release_ids))
        case = restore_investigation_case(
            case, investigation_run,
            _record(InvestigationTrace, investigation),
            _record(InvestigationConfig, document["investigation_config"]), spans, cost,
            analyst_cost_model,
            schema_version=workflow_version,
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
            approval_stage_ids=approval_stage_ids,
        )
    has_sop_gate = any(
        gate.proposal.action_name in {
            "isolate_endpoint", "restrict_cloud_workload_network", "restrict_data_export",
        }
        for gate in run.action_gate_decisions
    )
    sop_bundle = (
        _record(ResolvedSopBundle, inputs["sop_bundle"])
        if has_sop_gate and inputs.get("sop_bundle") is not None else None
    )
    if approval_simulation is not None and approval_simulation.release_decision is not None:
        _validate_approval_release(
            approval_simulation, triage_run, case, sop_bundle,
            workflow_version,
        )
    _validate_action_gate_evidence(run, case, sop_bundle)
    expected_task_stage_ids = set(approval_stage_ids)
    if investigation is not None:
        expected_task_stage_ids.update(
            span.stage_id
            for task in _records(HumanTaskResult, investigation["task_results"])
            for span in task.stage_spans
        )
    recorded_task_stage_ids = {
        span.stage_id for span in spans
        if span.kind.startswith("human_task_") or span.stage_id.startswith("human-task-")
    }
    if recorded_task_stage_ids != expected_task_stage_ids:
        raise SchemaError("saved human-task stages must belong to one recorded task trace")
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
        approval_simulation=approval_simulation,
    )
    if metrics != calculate_run_metrics(trace):
        raise SchemaError("snapshot metrics do not match the source records")
    if any(span.end_offset_ms > metrics.total_latency_ms for span in spans):
        raise SchemaError("snapshot stage extends beyond the recorded run")


def _validate_approval_simulation(
    simulation, triage, run, spans, cost, settings, analyst_cost_model, schema_version,
):
    """Reconcile recorded approval work with its blocked route and accounting."""
    if simulation is None:
        return ()
    if not isinstance(settings, Mapping):
        raise SchemaError("approval simulation requires pinned configuration settings")
    expected_plan_ref = settings.get("approval_simulation_plan_ref")
    actual_plan_ref = hashlib.sha256(
        to_json(simulation.plan).encode("utf-8"),
    ).hexdigest()
    if expected_plan_ref != actual_plan_ref:
        raise SchemaError("approval simulation plan does not match the pinned configuration")
    gates = tuple(gate for gate in run.action_gate_decisions if gate.gate_id == simulation.gate_id)
    if len(gates) != 1:
        raise SchemaError("approval simulation must identify one saved action gate")
    gate = gates[0]
    if gate.outcome is not ActionGateOutcome.BLOCKED or gate.approval_request is None:
        raise SchemaError("approval simulation requires a blocked pending route")
    authority_class = gate.approval_request.authority_class
    if authority_class not in {"A2", "A3"}:
        raise SchemaError("approval simulation must identify an A2 or A3 route")
    if gate.proposal.proposal_id in {item.proposal_id for item in run.action_proposals}:
        raise SchemaError("pending approval candidate must remain outside actionable proposals")
    replayed = simulate_pending_approvals(
        run.run_id,
        gate,
        simulation.plan.policy,
        simulation.plan.owner_bindings,
        simulation.plan.scripts,
        simulation.as_of,
        run_started_at=run.started_at,
    )
    if replayed != simulation.result or replayed.in_flight_requirement_ids:
        raise SchemaError("saved approval work does not match its pinned route scripts")
    if schema_version in {5, 6}:
        if authority_class not in {"A2", "A3"}:
            raise SchemaError("saved releases require a supported approval route")
    elif simulation.release_decision is not None:
        raise SchemaError("approval releases require snapshot schema version 5 or later")

    investigation = triage.get("investigation")
    investigation_tasks = (
        _records(HumanTaskResult, investigation["task_results"])
        if investigation is not None else ()
    )
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        minimum_base_cost = sum(
            (Decimal(task.labor_cost_usd or "0") for task in investigation_tasks),
            Decimal(0),
        ) + sum(
            (
                analyst_cost_model.cost_for(
                    request.analyst_tier, request.active_handling_time_ms,
                )
                for request in run.review_requests
            ),
            Decimal(0),
        )
    base_enrichment_attempts = tuple(
        attempt for attempt in run.enrichment_attempts
        if _timestamp(attempt.attempted_at) <= _timestamp(simulation.base_ended_at)
    )
    minimum_base_unknown_charges = sum(
        task.unknown_charge_count for task in investigation_tasks
    )
    minimum_base_unknown_charges += sum(
        attempt.cost_usd is None for attempt in base_enrichment_attempts
    )
    minimum_base_unknown_charges += _unknown_provider_charges(triage, settings)
    minimum_base_unknown_charges += sum(call["unknown_charge"] for call in triage.get("decision_calls", []))
    if (
        Decimal(simulation.base_analyst_cost_usd) < minimum_base_cost
        or simulation.base_unknown_charge_count < minimum_base_unknown_charges
    ):
        raise SchemaError("approval baseline omits recorded investigation or review labor")

    task_spans = tuple(
        span for task in replayed.task_results for span in task.stage_spans
    )
    approval_span_end = simulation.base_stage_span_count + len(task_spans)
    if approval_span_end > len(spans):
        raise SchemaError("approval task stages do not match their recorded tasks")
    if tuple(spans[simulation.base_stage_span_count:approval_span_end]) != task_spans:
        raise SchemaError("approval task stages do not match the shared run timeline")
    release_spans = tuple(spans[approval_span_end:])
    if schema_version == 6:
        release_attempts = tuple(
            attempt for attempt in run.enrichment_attempts
            if attempt.operation in {
                "configuration_item_release_check",
                "host_state_release_check",
                "export_scope_release_check",
            }
        )
        span_attempt_ids = tuple(
            record_id for span in release_spans for record_id in span.record_ids
        )
        if (
            any(span.kind != "enrichment" for span in release_spans)
            or sorted(span_attempt_ids)
            != sorted(attempt.attempt_id for attempt in release_attempts)
        ):
            raise SchemaError("release lookup stages must match their recorded attempts")
        approval_end = _timestamp(simulation.as_of)
        if any(
            _timestamp(attempt.attempted_at) < approval_end
            or _timestamp(attempt.observed_at) < approval_end
            for attempt in release_attempts
        ):
            raise SchemaError("release lookups must follow approval completion")
        if any(
            _timestamp(run.started_at) + timedelta(milliseconds=span.start_offset_ms)
            != approval_end
            for span in release_spans
        ):
            raise SchemaError("release lookups must start after approval completes")
    elif release_spans:
        raise SchemaError("release lookup stages require snapshot schema version 6")
    labor_costs = tuple(
        Decimal(task.labor_cost_usd)
        for task in replayed.task_results if task.labor_cost_usd is not None
    )
    unknown_charges = sum(task.unknown_charge_count for task in replayed.task_results)
    release_check_unknown_charges = sum(
        attempt.cost_usd is None
        and attempt.operation in {
            "configuration_item_release_check",
            "host_state_release_check",
            "export_scope_release_check",
        }
        for attempt in run.enrichment_attempts
    )
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        expected_cost = Decimal(simulation.base_analyst_cost_usd) + sum(
            labor_costs, Decimal(0),
        )
    if (
        cost.analyst_cost_usd != format(expected_cost, "f")
        or cost.unknown_charge_count
        != (
            simulation.base_unknown_charge_count
            + unknown_charges
            + release_check_unknown_charges
        )
    ):
        raise SchemaError("approval labor does not match the recorded run cost")
    expected_ended_at = max(
        (_timestamp(simulation.base_ended_at), *(
            _timestamp(task.completed_at) for task in replayed.task_results
        ), *(
            _timestamp(run.started_at) + timedelta(milliseconds=span.end_offset_ms)
            for span in release_spans
        )),
    )
    if _timestamp(run.ended_at) != expected_ended_at:
        raise SchemaError("approval completion does not match the recorded run duration")
    return tuple(span.stage_id for span in task_spans)


def _validate_approval_release(simulation, run, case, sop_bundle, schema_version):
    """Reconcile a saved release against its gate, evidence, and approval records."""
    gate, = (
        item for item in run.action_gate_decisions
        if item.gate_id == simulation.gate_id
    )
    if gate.proposal.action_name in {"isolate_endpoint", "restrict_data_export"}:
        decision, = run.decisions
        evaluator = (evaluate_export_restriction_release
                     if gate.proposal.action_name == "restrict_data_export"
                     else evaluate_endpoint_isolation_release)
        expected = evaluator(
            run.run_id,
            gate,
            simulation.plan.policy,
            simulation.plan.owner_bindings,
            simulation.result.approval_records,
            simulation.release_decision.evaluated_at,
            simulation.plan.action_script,
            case,
            decision,
            run.enrichment_attempts,
            sop_bundle,
            approval_completed_at=(
                simulation.as_of if schema_version == 6 else None
            ),
        )
    else:
        expected = evaluate_a3_release(
            run.run_id,
            gate,
            simulation.plan.policy,
            simulation.plan.owner_bindings,
            simulation.result.approval_records,
            simulation.as_of,
            simulation.plan.action_script,
        )
    if simulation.release_decision != expected:
        raise SchemaError("saved release does not match its gate and approval evidence")


def _unknown_provider_charges(triage, settings):
    """Count provider requests whose recorded cost cannot be determined."""
    live_settings = settings.get("live_provider")
    mock_settings = settings.get("mock_provider_assumptions")
    if isinstance(live_settings, Mapping):
        rate_cards = {
            "model": live_settings.get("llm_rate_card_usd_per_1k"),
            "typesafe": live_settings.get("typesafe_rate_card_usd_per_1k"),
        }
    else:
        mock_settings = mock_settings if isinstance(mock_settings, Mapping) else {}
        rate_cards = {
            "model": {
                "input": mock_settings.get("model_input_cost_per_1k_usd"),
                "output": mock_settings.get("model_output_cost_per_1k_usd"),
            },
            "typesafe": {
                "input": mock_settings.get("typesafe_input_cost_per_1k_usd"),
                "output": mock_settings.get("typesafe_output_cost_per_1k_usd"),
            },
        }
    unknown = 0
    for request_name, response_name, provider in (
        ("model_requests", "model_responses", "model"),
        ("typesafe_requests", "typesafe_responses", "typesafe"),
    ):
        responses = {
            response.get("call_id"): response
            for response in triage[response_name]
        }
        rates = rate_cards[provider]
        rates_known = (
            isinstance(rates, Mapping)
            and rates.get("input") is not None
            and rates.get("output") is not None
        )
        for request in triage[request_name]:
            response = responses.get(request.get("call_id"))
            usage = response.get("usage") if isinstance(response, Mapping) else None
            if (
                not rates_known
                or not isinstance(usage, Mapping)
                or usage.get("input_tokens") is None
                or usage.get("output_tokens") is None
            ):
                unknown += 1
    return unknown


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
        TriageResult: {"investigation", "approval_simulation", "decision_calls"},
        CostBreakdown: {"decision_model_costs"},
        ApprovalSimulationPlan: {"action_script"},
        InvestigationConfig: {"max_mcp_tool_calls", "mcp_tool_definitions"},
        InvestigationTrace: {"turns", "mcp_tool_executions"},
        McpToolExecution: {"model_call_id"},
        Judgment: {"event_findings"},
        ActionExecutionResult: {"role_approval_policy", "approval_records"},
        ApprovalSimulationTrace: {"release_decision"},
        AuthorizationDecision: {"approval_record_ids"},
        ExperimentRun: {"action_gate_decisions", "action_release_decisions"},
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


def _validate_action_gate_evidence(run, case, sop_bundle):
    known = Counter([("case", case.case_id)])
    for source_type, records, attribute in (
        ("alert", case.alerts, "alert_id"),
        ("event", case.events, "event_id"),
        ("entity", case.entities, "entity_id"),
        ("enrichment", run.enrichment_attempts, "attempt_id"),
    ):
        known.update((source_type, getattr(record, attribute)) for record in records)
    for gate in run.action_gate_decisions:
        required_questions = {
            "isolate_endpoint": {"process_execution", "containment_eligibility"},
            "restrict_data_export": {"identity_attribution", "authorization_scope", "containment_eligibility"},
            "restrict_cloud_workload_network": {
                "workload_identity", "containment_eligibility",
            },
        }.get(gate.proposal.action_name, set())
        decision = next((record for record in run.decisions if required_questions.issubset(
            {item.question_id for item in record.judgments}
        )), None) if required_questions else None
        if not routing_matches_gate(
            gate, case, decision, run.enrichment_attempts, sop_bundle,
        ):
            raise SchemaError("saved action route does not match its source evidence and SOP")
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
    ResolvedSopBundle: {
        "bundle": lambda value: _record(SopBundle, value),
        "requirements": lambda value: _records(SopRequirement, value),
        "inherited_bundle_refs": lambda value: _records(ArtifactRef, value),
        "overridden_requirement_refs": lambda value: _records(ArtifactRef, value),
    },
    SopBundle: {
        "documents": lambda value: _records(SopDocument, value),
        "requirements": lambda value: _records(SopRequirement, value),
        "parent_bundle_ref": lambda value: (
            _record(ArtifactRef, value) if value is not None else None
        ),
    },
    SopDocument: {
        "parent_document_ref": lambda value: (
            _record(ArtifactRef, value) if value is not None else None
        ),
        "links": lambda value: _records(ArtifactRef, value),
    },
    SopRequirement: {
        "kind": RequirementKind,
        "override_of": lambda value: (
            _record(ArtifactRef, value) if value is not None else None
        ),
    },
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
    HumanTaskReceipt: {
        "request": lambda value: _record(HumanTaskRequest, value),
    },
    HumanTaskResult: {
        "request": lambda value: _record(HumanTaskRequest, value),
        "script_ref": lambda value: _record(ArtifactRef, value),
        "labor_rate": lambda value: _record(HumanLaborRate, value),
        "status": HumanTaskStatus,
        "stage_spans": lambda value: _records(StageSpan, value),
        "evidence_event": lambda value: _record(Event, value) if value is not None else None,
    },
    ApprovalResponseScript: {
        "phases": lambda value: _records(HumanTaskPhase, value),
        "labor_rate": lambda value: _record(HumanLaborRate, value),
        "decision": lambda value: ReviewOutcome(value) if value is not None else None,
    },
    ApprovalSimulationPlan: {
        "policy": lambda value: _record(RoleApprovalPolicy, value),
        "owner_bindings": lambda value: _records(OwnerIdentityBinding, value),
        "scripts": lambda value: _records(ApprovalResponseScript, value),
        "action_script": lambda value: (
            _record(ActionSimulationScript, value) if value is not None else None
        ),
    },
    ApprovalSimulationResult: {
        "readiness": lambda value: _record(RoutePlanReadiness, value),
        "receipts": lambda value: _records(HumanTaskReceipt, value),
        "task_results": lambda value: _records(HumanTaskResult, value),
        "approval_records": lambda value: _records(ApprovalRecord, value),
        "in_flight_requirement_ids": _tuple,
    },
    ApprovalSimulationTrace: {
        "plan": lambda value: _record(ApprovalSimulationPlan, value),
        "result": lambda value: _record(ApprovalSimulationResult, value),
        "release_decision": lambda value: (
            _record(ActionReleaseDecision, value) if value is not None else None
        ),
    },
    RoutePlanReadiness: {
        "plan": lambda value: _record(ApprovalPlan, value) if value is not None else None,
        "owner_binding": lambda value: (
            _record(OwnerIdentityBinding, value) if value is not None else None
        ),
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
    ActionSimulationScript: {
        "status": ActionAttemptStatus,
        "effect_state": EffectState,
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
        "action_release_decisions": lambda value: _records(ActionReleaseDecision, value),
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
    ActionReleaseDecision: {
        "proposal": lambda value: _record(ActionProposal, value),
        "outcome": ActionGateOutcome,
        "conditions": lambda value: _records(ActionGateCondition, value),
        "approval_record_ids": _tuple,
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
