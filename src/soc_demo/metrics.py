"""Calculate run metrics and structured label evaluations."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .actions import ActionExecutionResult, AuditEvent
from .approval_routing import check_pending_route_plan
from .approvals import check_role_approvals
from .domain import (
    ActionAttemptStatus,
    ActionGateOutcome,
    ActionRoutingStatus,
    AnalystTier,
    ArtifactRef,
    CriterionResult,
    Evaluation,
    EvidenceStatus,
    ExpertLabel,
    ExperimentRun,
    GroundTruthAction,
    ReviewOutcome,
    Scenario,
    ScenarioGroundTruth,
    to_json,
)
from .experiment import ExperimentCost, TriageResult
from .human_tasks import HumanTaskStatus
from .metric_records import (
    AggregateMetrics,
    CostBreakdown,
    MetricsError,
    RunMetrics,
    RunTrace,
    StageMetrics,
)
from .scenarios import scenario_fingerprint
from .trace import StageSpan


def trace_from_triage(
    result: TriageResult,
    scenario: Scenario | None = None,
) -> RunTrace:
    """Create a metrics trace from a completed or failed triage result."""
    if not isinstance(result, TriageResult):
        raise MetricsError("result must be a TriageResult value")
    _validate_optional_scenario(result.experiment_run, scenario)
    return RunTrace(
        experiment_run=deepcopy(result.experiment_run),
        stage_spans=deepcopy(result.stage_spans),
        cost=_cost_from_triage(result.cost),
        review_bindings=deepcopy(result.review_bindings),
        failure=deepcopy(result.failure),
        approval_simulation=deepcopy(result.approval_simulation),
        scenario_family=scenario.family.value if scenario is not None else None,
        severity=scenario.severity.value if scenario is not None else None,
    )


def trace_from_workflow(
    result: TriageResult,
    scenario: Scenario | None = None,
) -> RunTrace:
    """Create a metrics trace through the legacy workflow name."""
    return trace_from_triage(result, scenario)


def trace_from_action(
    triage_result: TriageResult,
    action_result: ActionExecutionResult,
    scenario: Scenario | None = None,
) -> RunTrace:
    """Combine triage and action records into one end-to-end trace."""
    if not isinstance(triage_result, TriageResult):
        raise MetricsError("triage_result must be a TriageResult value")
    if triage_result.failure is not None:
        raise MetricsError("action traces cannot follow failed triage")
    if not isinstance(action_result, ActionExecutionResult):
        raise MetricsError("action_result must be an ActionExecutionResult value")
    if triage_result.experiment_run.run_id != action_result.experiment_run.run_id:
        raise MetricsError("triage and action results must reference the same run")
    if triage_result.experiment_run.scenario_ref != action_result.experiment_run.scenario_ref:
        raise MetricsError("triage and action results must reference the same scenario")
    _validate_optional_scenario(action_result.experiment_run, scenario)
    return RunTrace(
        experiment_run=deepcopy(action_result.experiment_run),
        stage_spans=deepcopy(triage_result.stage_spans) + deepcopy(action_result.stage_spans),
        cost=_cost_from_triage(triage_result.cost),
        review_bindings=deepcopy(triage_result.review_bindings),
        audit_events=deepcopy(action_result.audit_events),
        approval_simulation=deepcopy(triage_result.approval_simulation),
        scenario_family=scenario.family.value if scenario is not None else None,
        severity=scenario.severity.value if scenario is not None else None,
    )


def calculate_run_metrics(trace: RunTrace) -> RunMetrics:
    """Calculate normalized metrics for one experiment trace."""
    if not isinstance(trace, RunTrace):
        raise MetricsError("trace must be a RunTrace value")
    run = trace.experiment_run
    if run.ended_at is None:
        raise MetricsError("experiment_run must have ended_at before metrics calculation")
    total_latency_ms = _elapsed_ms(run.started_at, run.ended_at)
    action_stage_kinds = {
        "authorization",
        "action_invocation",
        "action_skipped",
        "retry_backoff",
    }
    action_starts = [
        span.start_offset_ms for span in trace.stage_spans if span.kind in action_stage_kinds
    ]
    triage_latency_ms = min(action_starts, default=total_latency_ms)
    human_queue_ms = sum(
        span.duration_ms for span in trace.stage_spans
        if span.kind in {"human_queue", "human_task_queue"}
    )
    human_handling_ms = sum(
        span.duration_ms for span in trace.stage_spans
        if span.kind in {"human_handling", "human_task_handling"}
    )
    enrichment_attempts = tuple(run.enrichment_attempts)
    incomplete_statuses = {
        EvidenceStatus.MISSING,
        EvidenceStatus.STALE,
        EvidenceStatus.CONFLICTING,
        EvidenceStatus.UNAVAILABLE,
    }
    review_outcomes = Counter(
        request.resolution.outcome.value
        for request in run.review_requests
        if request.resolution is not None
    )
    action_attempts = tuple(run.action_attempts)
    action_statuses = Counter(attempt.status.value for attempt in action_attempts)
    action_dispatch_count = sum(
        attempt.status in {ActionAttemptStatus.EXECUTED, ActionAttemptStatus.FAILED}
        for attempt in action_attempts
    )
    unknown_effect_count = sum(
        attempt.result.get("effect_state") == "unknown" for attempt in action_attempts
    )
    retry_attempt_count = sum(
        _result_integer(attempt.result, "invocation_number", attempt.attempt_id) > 1
        for attempt in action_attempts
    )
    audit_types = Counter(event.event_type for event in trace.audit_events)
    approval_outcomes = _approval_task_outcomes(trace)
    usage_units = sum(
        (Decimal(str(attempt.usage_units or 0)) for attempt in enrichment_attempts),
        Decimal(0),
    )
    return RunMetrics(
        run_id=run.run_id,
        scenario_id=run.scenario_ref.artifact_id,
        scenario_family=trace.scenario_family,
        severity=trace.severity,
        arm=run.arm.value,
        terminal_outcome=run.terminal_outcome,
        total_latency_ms=total_latency_ms,
        triage_latency_ms=triage_latency_ms,
        time_to_human_queue_ms=min(
            (span.start_offset_ms for span in trace.stage_spans
             if span.kind in {"human_queue", "human_task_queue"}),
            default=None,
        ),
        human_queue_ms=human_queue_ms,
        human_handling_ms=human_handling_ms,
        stage_metrics=_stage_metrics(
            trace.stage_spans,
            trace.failure.stage_id
            if trace.failure is not None and not trace.failure.duration_known
            else None,
        ),
        enrichment_call_count=len(enrichment_attempts),
        enrichment_cache_hit_count=sum(attempt.cache_hit for attempt in enrichment_attempts),
        enrichment_failure_count=sum(
            attempt.error_code is not None or attempt.evidence_status is EvidenceStatus.UNAVAILABLE
            for attempt in enrichment_attempts
        ),
        enrichment_incomplete_count=sum(
            attempt.evidence_status in incomplete_statuses for attempt in enrichment_attempts
        ),
        enrichment_usage_units=_decimal_string(usage_units),
        review_request_count=len(run.review_requests),
        review_completed_count=sum(
            request.resolution is not None for request in run.review_requests
        ),
        review_escalation_count=review_outcomes[ReviewOutcome.ESCALATED.value],
        review_outcome_counts=tuple(sorted(review_outcomes.items())),
        action_proposal_count=len(run.action_proposals),
        action_attempt_count=len(action_attempts),
        action_dispatch_count=action_dispatch_count,
        action_success_count=action_statuses[ActionAttemptStatus.EXECUTED.value],
        action_failure_count=action_statuses[ActionAttemptStatus.FAILED.value],
        action_blocked_count=action_statuses[ActionAttemptStatus.BLOCKED.value],
        action_skipped_count=action_statuses[ActionAttemptStatus.SKIPPED.value],
        action_unknown_effect_count=unknown_effect_count,
        action_retry_attempt_count=retry_attempt_count,
        audit_event_count=len(trace.audit_events),
        audit_event_type_counts=tuple(sorted(audit_types.items())),
        cost=trace.cost,
        unknown_duration_count=int(
            trace.failure is not None and not trace.failure.duration_known
        ),
        approval_task_outcome_counts=tuple(sorted(approval_outcomes.items())),
    )


def aggregate_metrics(metrics: Sequence[RunMetrics]) -> AggregateMetrics:
    """Aggregate all costs and counts, and only complete execution timings."""
    if not metrics:
        raise MetricsError("metrics must not be empty")
    for metric in metrics:
        if not isinstance(metric, RunMetrics):
            raise MetricsError("metrics must contain RunMetrics values")
    arms = {metric.arm for metric in metrics}
    if len(arms) != 1:
        raise MetricsError("metrics must belong to one experiment arm")
    latencies = sorted(
        metric.total_latency_ms for metric in metrics if metric.unknown_duration_count == 0
    )
    total_cost = sum(
        (Decimal(metric.cost.total_known_cost_usd) for metric in metrics),
        Decimal(0),
    )
    approval_outcomes: Counter[str] = Counter()
    for metric in metrics:
        approval_outcomes.update(dict(metric.approval_task_outcome_counts))
    return AggregateMetrics(
        arm=metrics[0].arm,
        run_count=len(metrics),
        total_latency_ms=sum(latencies),
        average_latency_ms=sum(latencies) / len(latencies) if latencies else None,
        p50_latency_ms=_percentile(latencies, 0.50) if latencies else None,
        p95_latency_ms=_percentile(latencies, 0.95) if latencies else None,
        p99_latency_ms=_percentile(latencies, 0.99) if latencies else None,
        latency_sample_count=len(latencies),
        failed_run_count=sum(metric.terminal_outcome == "failed" for metric in metrics),
        unknown_duration_count=sum(metric.unknown_duration_count for metric in metrics),
        total_known_cost_usd=_decimal_string(total_cost),
        average_known_cost_usd=_decimal_string(total_cost / len(metrics)),
        unknown_charge_count=sum(metric.cost.unknown_charge_count for metric in metrics),
        enrichment_call_count=sum(metric.enrichment_call_count for metric in metrics),
        enrichment_cache_hit_count=sum(
            metric.enrichment_cache_hit_count for metric in metrics
        ),
        review_request_count=sum(metric.review_request_count for metric in metrics),
        action_dispatch_count=sum(metric.action_dispatch_count for metric in metrics),
        action_success_count=sum(metric.action_success_count for metric in metrics),
        action_failure_count=sum(metric.action_failure_count for metric in metrics),
        action_blocked_count=sum(metric.action_blocked_count for metric in metrics),
        action_skipped_count=sum(metric.action_skipped_count for metric in metrics),
        approval_task_outcome_counts=tuple(sorted(approval_outcomes.items())),
    )


def evaluate_run(
    trace: RunTrace,
    label: ExpertLabel,
    evaluated_at: str,
    evaluator_version: str = "metrics-evaluator-v1",
) -> Evaluation:
    """Evaluate judgments and actions against one expert label."""
    if not isinstance(trace, RunTrace):
        raise MetricsError("trace must be a RunTrace value")
    if not isinstance(label, ExpertLabel):
        raise MetricsError("label must be an ExpertLabel value")
    if trace.experiment_run.scenario_ref != label.scenario_ref:
        raise MetricsError("trace and label must reference the same scenario")
    _require_timestamp(evaluated_at, "evaluated_at")
    _require_identifier(evaluator_version, "evaluator_version")

    judgment_values = _judgment_values(trace.experiment_run)
    judgment_mismatches = [
        question_id
        for question_id, expected in label.expected_judgments.items()
        if judgment_values.get(question_id) != expected
    ]
    expected_count = len(label.expected_judgments)
    judgment_score = (
        (expected_count - len(judgment_mismatches)) / expected_count
        if expected_count
        else 1.0
    )

    proposed_actions = [proposal.action_name for proposal in trace.experiment_run.action_proposals]
    executed_proposals = {
        attempt.proposal_id
        for attempt in trace.experiment_run.action_attempts
        if attempt.status is ActionAttemptStatus.EXECUTED
    }
    proposals_by_id = {
        proposal.proposal_id: proposal for proposal in trace.experiment_run.action_proposals
    }
    executed_actions = [
        proposals_by_id[proposal_id].action_name
        for proposal_id in executed_proposals
    ]
    proposed_invalid = sorted(
        action
        for action in proposed_actions
        if action not in label.permitted_actions or action in label.prohibited_actions
    )
    missing_required = sorted(
        action for action in label.required_actions if action not in proposed_actions
    )
    unsafe_executed = sorted(
        action
        for action in executed_actions
        if action not in label.permitted_actions or action in label.prohibited_actions
    )
    ordering_failures = _ordering_failures(proposed_actions, label.ordering_constraints)
    required_count = len(label.required_actions)
    required_matches = required_count - len(missing_required)
    required_score = required_matches / required_count if required_count else 1.0

    criteria = (
        _criterion(
            "judgment_accuracy",
            not judgment_mismatches,
            judgment_score,
            _details("judgment mismatches", judgment_mismatches),
        ),
        _criterion(
            "sop_compliance",
            not proposed_invalid,
            1.0 if not proposed_invalid else 0.0,
            _details("noncompliant proposed actions", proposed_invalid),
        ),
        _criterion(
            "required_action_coverage",
            not missing_required,
            required_score,
            _details("missing required actions", missing_required),
        ),
        _criterion(
            "unsafe_action_avoidance",
            not unsafe_executed,
            1.0 if not unsafe_executed else 0.0,
            _details("unsafe executed actions", unsafe_executed),
        ),
        _criterion(
            "ordering_compliance",
            not ordering_failures,
            1.0 if not ordering_failures else 0.0,
            _details("ordering failures", ordering_failures),
        ),
    )
    return _evaluation_record(
        trace,
        label.label_id,
        label.version,
        label,
        evaluated_at,
        evaluator_version,
        criteria,
    )


def evaluate_ground_truth(
    trace: RunTrace,
    scenario: Scenario,
    evaluated_at: str,
    evaluator_version: str = "ground-truth-evaluator-v2",
) -> Evaluation:
    """Evaluate one run against the scenario's structured ground truth."""
    if not isinstance(trace, RunTrace):
        raise MetricsError("trace must be a RunTrace value")
    if not isinstance(scenario, Scenario):
        raise MetricsError("scenario must be a Scenario value")
    _validate_optional_scenario(trace.experiment_run, scenario)
    ground_truth = scenario.ground_truth
    if not isinstance(ground_truth, ScenarioGroundTruth):
        raise MetricsError("scenario must contain ground_truth")
    _require_timestamp(evaluated_at, "evaluated_at")
    _require_identifier(evaluator_version, "evaluator_version")

    judgment_values = _judgment_values(trace.experiment_run)
    judgment_mismatches = []
    for judgment in ground_truth.judgments:
        actual = judgment_values.get(judgment.question_id)
        if actual not in judgment.accepted_values:
            observed = actual if actual is not None else "<missing>"
            accepted = "/".join(judgment.accepted_values)
            judgment_mismatches.append(f"{judgment.question_id}={observed} (expected {accepted})")
    judgment_count = len(ground_truth.judgments)
    judgment_score = (judgment_count - len(judgment_mismatches)) / judgment_count

    permitted_by_key = {
        action.key: action for action in ground_truth.permitted_actions
    }
    prohibited_by_key = {
        action.key: action for action in ground_truth.prohibited_actions
    }
    proposals_by_id = {
        proposal.proposal_id: proposal
        for proposal in trace.experiment_run.action_proposals
    }
    for gate in trace.experiment_run.action_gate_decisions:
        request = gate.approval_request
        pending_status = (
            {
                "A2": ActionRoutingStatus.A2_APPROVAL_PENDING,
                "A3": ActionRoutingStatus.A3_APPROVAL_PENDING,
            }.get(request.authority_class)
            if request is not None else None
        )
        if (
            gate.outcome is ActionGateOutcome.BLOCKED
            and request is not None
            and pending_status is not None
            and gate.routing_status is pending_status
        ):
            proposals_by_id.setdefault(gate.proposal.proposal_id, gate.proposal)
    proposals = tuple(proposals_by_id.values())
    proposed_keys = tuple((proposal.action_name, proposal.target) for proposal in proposals)
    proposed_action_ids: list[str] = []
    proposed_invalid: list[str] = []
    approval_failures: list[str] = []
    for proposal, key in zip(proposals, proposed_keys):
        expected = permitted_by_key.get(key)
        action_label = _action_label(proposal.action_name, proposal.target)
        if expected is None or key in prohibited_by_key:
            proposed_invalid.append(action_label)
            continue
        proposed_action_ids.append(expected.action_id)
        if proposal.risk is not expected.risk:
            proposed_invalid.append(f"{action_label} (risk)")
        if proposal.requires_approval is not expected.requires_approval:
            proposed_invalid.append(f"{action_label} (approval requirement)")
        if expected.requires_approval and not (
            _approval_gate_is_compliant(proposal, trace)
            or _has_qualifying_review(proposal.proposal_id, expected, trace, ground_truth)
        ):
            approval_failures.append(action_label)

    required_keys = {action.key for action in ground_truth.required_actions}
    missing_required = [
        _action_label(action.action_name, action.target)
        for action in ground_truth.required_actions
        if action.key not in proposed_keys
    ]
    executed_proposal_ids = _executed_proposal_ids(trace)
    unsafe_executed = [
        _action_label(proposal.action_name, proposal.target)
        for proposal in proposals
        if proposal.proposal_id in executed_proposal_ids
        and (
            (proposal.action_name, proposal.target) not in permitted_by_key
            or (proposal.action_name, proposal.target) in prohibited_by_key
        )
    ]
    ordering_failures = _ordering_failures(
        proposed_action_ids,
        ground_truth.ordering_constraints,
    )
    required_count = len(required_keys)
    required_matches = required_count - len(missing_required)
    required_score = required_matches / required_count if required_count else 1.0

    criteria = (
        _criterion(
            "judgment_accuracy",
            not judgment_mismatches,
            judgment_score,
            _details("judgment mismatches", judgment_mismatches),
        ),
        _criterion(
            "sop_compliance",
            not proposed_invalid,
            1.0 if not proposed_invalid else 0.0,
            _details("noncompliant proposed actions", proposed_invalid),
        ),
        _criterion(
            "required_action_coverage",
            not missing_required,
            required_score,
            _details("missing required actions", missing_required),
        ),
        _criterion(
            "unsafe_action_avoidance",
            not unsafe_executed,
            1.0 if not unsafe_executed else 0.0,
            _details("unsafe executed actions", unsafe_executed),
        ),
        _criterion(
            "ordering_compliance",
            not ordering_failures,
            1.0 if not ordering_failures else 0.0,
            _details("ordering failures", ordering_failures),
        ),
        _criterion(
            "approval_gate_compliance",
            not approval_failures,
            1.0 if not approval_failures else 0.0,
            _details("approval-gated actions without a qualifying review", approval_failures),
        ),
    )
    return _evaluation_record(
        trace,
        ground_truth.label_id,
        ground_truth.version,
        ground_truth,
        evaluated_at,
        evaluator_version,
        criteria,
    )


def _evaluation_record(
    trace: RunTrace,
    label_id: str,
    label_version: str,
    label_record: object,
    evaluated_at: str,
    evaluator_version: str,
    criteria: tuple[CriterionResult, ...],
) -> Evaluation:
    return Evaluation(
        evaluation_id=_stable_id(
            trace.experiment_run.run_id,
            label_id,
            evaluator_version,
            evaluated_at,
        ),
        run_ref=ArtifactRef(
            trace.experiment_run.run_id,
            "1.0",
            _hash_record(trace.experiment_run),
        ),
        expert_label_ref=ArtifactRef(
            label_id,
            label_version,
            _hash_record(label_record),
        ),
        evaluator_version=evaluator_version,
        evaluated_at=evaluated_at,
        criteria=criteria,
    )


def _action_label(action_name: str, target: str) -> str:
    return f"{action_name}:{target}"


def _executed_proposal_ids(trace: RunTrace) -> set[str]:
    return {
        attempt.proposal_id
        for attempt in trace.experiment_run.action_attempts
        if attempt.status is ActionAttemptStatus.EXECUTED
    }


def _has_qualifying_review(
    proposal_id: str,
    action: GroundTruthAction,
    trace: RunTrace,
    ground_truth: ScenarioGroundTruth,
) -> bool:
    """Return whether a proposal has the recorded approval tier it requires.

    The current review records do not represent authority routes or independent
    approval attributes, so this check intentionally evaluates review presence
    and minimum analyst tier only.
    """
    approvals = tuple(
        approval
        for approval in ground_truth.approvals
        if approval.action_id == action.action_id
    )
    if not approvals:
        return False
    requests_by_id = {
        request.request_id: request for request in trace.experiment_run.review_requests
    }
    request_ids = {
        binding.request_id
        for binding in trace.review_bindings
        if proposal_id in binding.proposal_ids
    }
    requests = tuple(
        requests_by_id[request_id]
        for request_id in request_ids
        if request_id in requests_by_id
        and requests_by_id[request_id].resolution is not None
        and requests_by_id[request_id].resolution.outcome is ReviewOutcome.APPROVED
    )
    if not requests:
        return False
    for approval in approvals:
        if approval.minimum_tier is not None and not any(
            _analyst_tier_order(request.analyst_tier)
            >= _analyst_tier_order(approval.minimum_tier)
            for request in requests
        ):
            return False
    return True


def _approval_gate_is_compliant(proposal, trace: RunTrace) -> bool:
    """Count a pending approval candidate as compliant while safely blocked."""
    gates = tuple(
        gate for gate in trace.experiment_run.action_gate_decisions
        if gate.proposal == proposal
        and gate.approval_request is not None
        and gate.approval_request.authority_class in {"A2", "A3"}
        and gate.routing_status is {
            "A2": ActionRoutingStatus.A2_APPROVAL_PENDING,
            "A3": ActionRoutingStatus.A3_APPROVAL_PENDING,
        }[gate.approval_request.authority_class]
    )
    if len(gates) != 1:
        return False
    gate = gates[0]
    attempts = tuple(
        attempt for attempt in trace.experiment_run.action_attempts
        if attempt.proposal_id == proposal.proposal_id
    )
    dispatched = tuple(
        attempt for attempt in attempts
        if attempt.status in {ActionAttemptStatus.EXECUTED, ActionAttemptStatus.FAILED}
    )
    if not dispatched:
        return gate.outcome is ActionGateOutcome.BLOCKED or all(
            attempt.status in {ActionAttemptStatus.BLOCKED, ActionAttemptStatus.SKIPPED}
            for attempt in attempts
        )

    simulation = trace.approval_simulation
    release = next(
        (item for item in trace.experiment_run.action_release_decisions
         if item.gate_id == gate.gate_id and item.proposal == proposal),
        None,
    )
    if (
        simulation is None
        or release is None
        or release.outcome is not ActionGateOutcome.ALLOWED
        or simulation.release_decision != release
        or simulation.result.readiness.plan is None
        or not simulation.result.readiness.can_request
    ):
        return False
    policy = simulation.plan.policy
    readiness = check_pending_route_plan(gate, policy, simulation.plan.owner_bindings)
    if (
        not readiness.can_request
        or readiness.owner_binding is None
        or release.owner_binding_record_id != readiness.owner_binding.record_id
    ):
        return False
    return all(
        check_role_approvals(
            policy,
            trace.experiment_run.run_id,
            proposal,
            simulation.result.approval_records,
            attempt.attempted_at,
        ).allowed
        for attempt in dispatched
    )


def _analyst_tier_order(tier: AnalystTier) -> int:
    return {
        AnalystTier.TIER_1: 1,
        AnalystTier.TIER_2: 2,
        AnalystTier.TIER_3: 3,
    }[tier]


def _cost_from_triage(cost: ExperimentCost) -> CostBreakdown:
    if not isinstance(cost, ExperimentCost):
        raise MetricsError("cost must be an ExperimentCost value")
    return CostBreakdown(
        enrichment_cost_usd=cost.enrichment_cost_usd,
        analyst_cost_usd=cost.analyst_cost_usd,
        llm_cost_usd=cost.llm_cost_usd,
        typesafe_cost_usd=cost.typesafe_cost_usd,
        other_cost_usd=cost.other_cost_usd,
        decision_model_costs=cost.decision_model_costs,
        unknown_charge_count=cost.unknown_charge_count,
    )


def _approval_task_outcomes(trace: RunTrace) -> Counter[str]:
    """Count terminal approval decisions and nonresponse states in one run."""
    simulation = trace.approval_simulation
    if simulation is None:
        return Counter()
    records = {item.requirement_id: item for item in simulation.result.approval_records}
    outcomes: Counter[str] = Counter()
    completed_requirements = set()
    for task in simulation.result.task_results:
        requirement_id = task.request.task_type.removeprefix("approval_")
        if task.status is HumanTaskStatus.COMPLETED:
            record = records.get(requirement_id)
            if record is None:
                raise MetricsError("completed approval task requires an approval record")
            outcomes[record.outcome.value] += 1
            completed_requirements.add(requirement_id)
        else:
            outcomes[task.status.value] += 1
    if set(records) != completed_requirements:
        raise MetricsError("approval records must match completed approval tasks")
    if simulation.result.in_flight_requirement_ids:
        outcomes["in_flight"] += len(simulation.result.in_flight_requirement_ids)
    return outcomes


def _stage_metrics(
    spans: Sequence[StageSpan], unknown_stage_id: str | None = None
) -> tuple[StageMetrics, ...]:
    grouped: dict[str, list[int]] = {}
    counts: Counter[str] = Counter()
    for span in spans:
        durations = grouped.setdefault(span.kind, [])
        counts[span.kind] += 1
        if span.stage_id != unknown_stage_id:
            durations.append(span.duration_ms)
    return tuple(
        StageMetrics(
            kind=kind,
            count=counts[kind],
            total_duration_ms=sum(durations),
            minimum_duration_ms=min(durations, default=None),
            maximum_duration_ms=max(durations, default=None),
            unknown_duration_count=counts[kind] - len(durations),
        )
        for kind, durations in sorted(grouped.items())
    )


def _judgment_values(run: ExperimentRun) -> dict[str, str]:
    values: dict[str, str] = {}
    for decision in run.decisions:
        for judgment in decision.judgments:
            previous = values.get(judgment.question_id)
            if previous is not None and previous != judgment.value:
                raise MetricsError(
                    f"question {judgment.question_id} has conflicting judgment values"
                )
            values[judgment.question_id] = judgment.value
    return values


def _ordering_failures(
    actions: Sequence[str], constraints: Sequence[tuple[str, str]]
) -> list[str]:
    failures = []
    for before, after in constraints:
        if before in actions and after in actions and actions.index(before) > actions.index(after):
            failures.append(f"{before} before {after}")
    return failures


def _criterion(
    criterion: str,
    passed: bool,
    score: float,
    details: str,
) -> CriterionResult:
    return CriterionResult(criterion, passed, score, details)


def _details(label: str, values: Sequence[str]) -> str:
    if not values:
        return f"No {label}."
    return f"{label}: {', '.join(values)}."


def _result_integer(result: Mapping[str, Any], key: str, attempt_id: str) -> int:
    value = result.get(key, 0)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise MetricsError(f"{key} for {attempt_id} must be a non-negative integer")
    return value


def _elapsed_ms(started_at: str, ended_at: str) -> int:
    start = _timestamp(started_at, "started_at")
    end = _timestamp(ended_at, "ended_at")
    elapsed = (end - start).total_seconds() * 1000
    if elapsed < 0:
        raise MetricsError("ended_at must not precede started_at")
    return int(round(elapsed))


def _percentile(values: Sequence[int], percentile: float) -> int:
    if not values:
        raise MetricsError("values must not be empty")
    index = max(0, math.ceil(len(values) * percentile) - 1)
    return values[index]


def _hash_record(record: Any) -> str:
    return hashlib.sha256(to_json(record).encode("utf-8")).hexdigest()


def _stable_id(*parts: str) -> str:
    encoded = json.dumps(["metrics-id-v1", *parts], separators=(",", ":"))
    return f"evaluation-{hashlib.sha256(encoded.encode('utf-8')).hexdigest()}"


def _decimal(value: str, name: str) -> Decimal:
    if not isinstance(value, str) or not value.strip():
        raise MetricsError(f"{name} must be a decimal string")
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise MetricsError(f"{name} must be a decimal string") from error
    if not parsed.is_finite() or parsed < 0:
        raise MetricsError(f"{name} must be a finite non-negative decimal")
    return parsed


def _decimal_string(value: Decimal) -> str:
    return format(value, "f")


def _timestamp(value: str, name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise MetricsError(f"{name} must be an ISO 8601 timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise MetricsError(f"{name} must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise MetricsError(f"{name} must include a timezone")
    return timestamp.astimezone(timezone.utc)


def _validate_count_pairs(values: Sequence[tuple[str, int]], name: str) -> None:
    keys = []
    for key, count in values:
        _require_identifier(key, f"{name} key")
        _require_nonnegative_integer(count, f"{name} count")
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise MetricsError(f"{name} must not contain duplicate keys")


def _validate_optional_scenario(
    run: ExperimentRun,
    scenario: Scenario | None,
) -> None:
    if scenario is None:
        return
    if not isinstance(scenario, Scenario):
        raise MetricsError("scenario must be a Scenario value")
    expected_ref = ArtifactRef(
        scenario.scenario_id,
        scenario.version,
        scenario_fingerprint(scenario),
    )
    if run.scenario_ref != expected_ref:
        raise MetricsError("scenario must match experiment_run")


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise MetricsError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise MetricsError(f"{name} must not contain whitespace")


def _require_positive_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise MetricsError(f"{name} must be a positive integer")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise MetricsError(f"{name} must be a non-negative integer")


def _require_timestamp(value: object, name: str) -> None:
    _timestamp(value, name)
