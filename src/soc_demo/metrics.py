"""Run metrics and expert-label evaluation for SOC experiments."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .actions import ActionExecutionResult, AuditEvent
from .domain import (
    ActionAttemptStatus,
    ArtifactRef,
    CriterionResult,
    Evaluation,
    EvidenceStatus,
    ExpertLabel,
    ExperimentRun,
    ReviewOutcome,
    Scenario,
    SchemaError,
    to_json,
)
from .scenarios import scenario_fingerprint
from .trace import StageSpan
from .workflow import WorkflowCost, WorkflowResult


class MetricsError(SchemaError):
    """Raised when a metrics input or calculation is invalid."""


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Stores known costs by category as exact decimal strings."""

    enrichment_cost_usd: str = "0"
    analyst_cost_usd: str = "0"
    llm_cost_usd: str = "0"
    typesafe_cost_usd: str = "0"
    other_cost_usd: str = "0"
    unknown_charge_count: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("enrichment_cost_usd", self.enrichment_cost_usd),
            ("analyst_cost_usd", self.analyst_cost_usd),
            ("llm_cost_usd", self.llm_cost_usd),
            ("typesafe_cost_usd", self.typesafe_cost_usd),
            ("other_cost_usd", self.other_cost_usd),
        ):
            _decimal(value, name)
        _require_nonnegative_integer(self.unknown_charge_count, "unknown_charge_count")

    @property
    def total_known_cost_usd(self) -> str:
        """Return the sum of all known cost categories."""
        total = sum(
            (
                Decimal(self.enrichment_cost_usd),
                Decimal(self.analyst_cost_usd),
                Decimal(self.llm_cost_usd),
                Decimal(self.typesafe_cost_usd),
                Decimal(self.other_cost_usd),
            ),
            Decimal(0),
        )
        return _decimal_string(total)


@dataclass(frozen=True, slots=True)
class RunTrace:
    """Combines a run with its timing, cost, and audit records."""

    experiment_run: ExperimentRun
    stage_spans: tuple[StageSpan, ...] = ()
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    audit_events: tuple[AuditEvent, ...] = ()
    scenario_family: str | None = None
    severity: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_run, ExperimentRun):
            raise MetricsError("experiment_run must be an ExperimentRun value")
        if not isinstance(self.cost, CostBreakdown):
            raise MetricsError("cost must be a CostBreakdown value")
        if self.scenario_family is not None:
            _require_identifier(self.scenario_family, "scenario_family")
        if self.severity is not None:
            _require_identifier(self.severity, "severity")
        stage_ids = []
        for span in self.stage_spans:
            if not isinstance(span, StageSpan):
                raise MetricsError("stage_spans must contain StageSpan values")
            stage_ids.append(span.stage_id)
        if len(stage_ids) != len(set(stage_ids)):
            raise MetricsError("stage_spans must have unique IDs")
        event_ids = []
        for event in self.audit_events:
            if not isinstance(event, AuditEvent):
                raise MetricsError("audit_events must contain AuditEvent values")
            if event.run_id != self.experiment_run.run_id:
                raise MetricsError("audit event run IDs must match experiment_run")
            event_ids.append(event.event_id)
        if len(event_ids) != len(set(event_ids)):
            raise MetricsError("audit_events must have unique IDs")


def trace_from_workflow(
    result: WorkflowResult,
    scenario: Scenario | None = None,
) -> RunTrace:
    """Create a metrics trace from a completed workflow result."""
    if not isinstance(result, WorkflowResult):
        raise MetricsError("result must be a WorkflowResult value")
    _validate_optional_scenario(result.experiment_run, scenario)
    return RunTrace(
        experiment_run=deepcopy(result.experiment_run),
        stage_spans=deepcopy(result.stage_spans),
        cost=_cost_from_workflow(result.cost),
        scenario_family=scenario.family.value if scenario is not None else None,
        severity=scenario.severity.value if scenario is not None else None,
    )


def trace_from_action(
    workflow_result: WorkflowResult,
    action_result: ActionExecutionResult,
    scenario: Scenario | None = None,
) -> RunTrace:
    """Combine workflow and action records into one end-to-end trace."""
    if not isinstance(workflow_result, WorkflowResult):
        raise MetricsError("workflow_result must be a WorkflowResult value")
    if not isinstance(action_result, ActionExecutionResult):
        raise MetricsError("action_result must be an ActionExecutionResult value")
    if workflow_result.experiment_run.run_id != action_result.experiment_run.run_id:
        raise MetricsError("workflow and action results must reference the same run")
    if workflow_result.experiment_run.scenario_ref != action_result.experiment_run.scenario_ref:
        raise MetricsError("workflow and action results must reference the same scenario")
    _validate_optional_scenario(action_result.experiment_run, scenario)
    return RunTrace(
        experiment_run=deepcopy(action_result.experiment_run),
        stage_spans=deepcopy(workflow_result.stage_spans) + deepcopy(action_result.stage_spans),
        cost=_cost_from_workflow(workflow_result.cost),
        audit_events=deepcopy(action_result.audit_events),
        scenario_family=scenario.family.value if scenario is not None else None,
        severity=scenario.severity.value if scenario is not None else None,
    )


@dataclass(frozen=True, slots=True)
class StageMetrics:
    """Summarizes one stage category across a run."""

    kind: str
    count: int
    total_duration_ms: int
    minimum_duration_ms: int
    maximum_duration_ms: int

    def __post_init__(self) -> None:
        _require_identifier(self.kind, "stage kind")
        _require_positive_integer(self.count, "stage count")
        for name, value in (
            ("total_duration_ms", self.total_duration_ms),
            ("minimum_duration_ms", self.minimum_duration_ms),
            ("maximum_duration_ms", self.maximum_duration_ms),
        ):
            _require_nonnegative_integer(value, name)
        if self.minimum_duration_ms > self.maximum_duration_ms:
            raise MetricsError("minimum_duration_ms must not exceed maximum_duration_ms")
        if self.maximum_duration_ms > self.total_duration_ms:
            raise MetricsError("maximum_duration_ms must not exceed total_duration_ms")


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Contains normalized speed, efficiency, safety, and cost metrics."""

    run_id: str
    scenario_id: str
    scenario_family: str | None
    severity: str | None
    arm: str
    terminal_outcome: str | None
    total_latency_ms: int
    triage_latency_ms: int
    time_to_human_queue_ms: int | None
    human_queue_ms: int
    human_handling_ms: int
    stage_metrics: tuple[StageMetrics, ...]
    enrichment_call_count: int
    enrichment_cache_hit_count: int
    enrichment_failure_count: int
    enrichment_incomplete_count: int
    enrichment_usage_units: str
    review_request_count: int
    review_completed_count: int
    review_escalation_count: int
    review_outcome_counts: tuple[tuple[str, int], ...]
    action_proposal_count: int
    action_attempt_count: int
    action_dispatch_count: int
    action_success_count: int
    action_failure_count: int
    action_blocked_count: int
    action_skipped_count: int
    action_unknown_effect_count: int
    action_retry_attempt_count: int
    audit_event_count: int
    audit_event_type_counts: tuple[tuple[str, int], ...]
    cost: CostBreakdown

    def __post_init__(self) -> None:
        _require_identifier(self.run_id, "run_id")
        _require_identifier(self.scenario_id, "scenario_id")
        if self.scenario_family is not None:
            _require_identifier(self.scenario_family, "scenario_family")
        if self.severity is not None:
            _require_identifier(self.severity, "severity")
        _require_identifier(self.arm, "arm")
        for name, value in (
            ("total_latency_ms", self.total_latency_ms),
            ("triage_latency_ms", self.triage_latency_ms),
            ("human_queue_ms", self.human_queue_ms),
            ("human_handling_ms", self.human_handling_ms),
            ("enrichment_call_count", self.enrichment_call_count),
            ("enrichment_cache_hit_count", self.enrichment_cache_hit_count),
            ("enrichment_failure_count", self.enrichment_failure_count),
            ("enrichment_incomplete_count", self.enrichment_incomplete_count),
            ("review_request_count", self.review_request_count),
            ("review_completed_count", self.review_completed_count),
            ("review_escalation_count", self.review_escalation_count),
            ("action_proposal_count", self.action_proposal_count),
            ("action_attempt_count", self.action_attempt_count),
            ("action_dispatch_count", self.action_dispatch_count),
            ("action_success_count", self.action_success_count),
            ("action_failure_count", self.action_failure_count),
            ("action_blocked_count", self.action_blocked_count),
            ("action_skipped_count", self.action_skipped_count),
            ("action_unknown_effect_count", self.action_unknown_effect_count),
            ("action_retry_attempt_count", self.action_retry_attempt_count),
            ("audit_event_count", self.audit_event_count),
        ):
            _require_nonnegative_integer(value, name)
        if self.time_to_human_queue_ms is not None:
            _require_nonnegative_integer(self.time_to_human_queue_ms, "time_to_human_queue_ms")
        _decimal(self.enrichment_usage_units, "enrichment_usage_units")
        if self.triage_latency_ms > self.total_latency_ms:
            raise MetricsError("triage_latency_ms must not exceed total_latency_ms")
        if self.enrichment_cache_hit_count > self.enrichment_call_count:
            raise MetricsError("enrichment cache hits must not exceed enrichment calls")
        if self.review_completed_count > self.review_request_count:
            raise MetricsError("completed reviews must not exceed review requests")
        if self.review_escalation_count > self.review_completed_count:
            raise MetricsError("review escalations must not exceed completed reviews")
        if self.action_dispatch_count != self.action_success_count + self.action_failure_count:
            raise MetricsError("action dispatch counts must equal successes plus failures")
        if self.action_attempt_count != (
            self.action_success_count
            + self.action_failure_count
            + self.action_blocked_count
            + self.action_skipped_count
        ):
            raise MetricsError("action attempt counts must reconcile by status")
        if self.action_unknown_effect_count > self.action_attempt_count:
            raise MetricsError("unknown effects must not exceed action attempts")
        if self.action_retry_attempt_count > self.action_attempt_count:
            raise MetricsError("retry attempts must not exceed action attempts")
        for stage in self.stage_metrics:
            if not isinstance(stage, StageMetrics):
                raise MetricsError("stage_metrics must contain StageMetrics values")
        _validate_count_pairs(self.review_outcome_counts, "review_outcome_counts")
        _validate_count_pairs(self.audit_event_type_counts, "audit_event_type_counts")
        if not isinstance(self.cost, CostBreakdown):
            raise MetricsError("cost must be a CostBreakdown value")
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
        span.duration_ms for span in trace.stage_spans if span.kind == "human_queue"
    )
    human_handling_ms = sum(
        span.duration_ms for span in trace.stage_spans if span.kind == "human_handling"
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
            (span.start_offset_ms for span in trace.stage_spans if span.kind == "human_queue"),
            default=None,
        ),
        human_queue_ms=human_queue_ms,
        human_handling_ms=human_handling_ms,
        stage_metrics=_stage_metrics(trace.stage_spans),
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
    )


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Summarizes metrics across a paired set of experiment runs."""

    arm: str
    run_count: int
    total_latency_ms: int
    average_latency_ms: float
    p50_latency_ms: int
    p95_latency_ms: int
    p99_latency_ms: int
    total_known_cost_usd: str
    average_known_cost_usd: str
    unknown_charge_count: int
    enrichment_call_count: int
    enrichment_cache_hit_count: int
    review_request_count: int
    action_dispatch_count: int
    action_success_count: int
    action_failure_count: int
    action_blocked_count: int
    action_skipped_count: int

    def __post_init__(self) -> None:
        _require_identifier(self.arm, "arm")
        _require_positive_integer(self.run_count, "run_count")
        for name, value in (
            ("total_latency_ms", self.total_latency_ms),
            ("p50_latency_ms", self.p50_latency_ms),
            ("p95_latency_ms", self.p95_latency_ms),
            ("p99_latency_ms", self.p99_latency_ms),
            ("unknown_charge_count", self.unknown_charge_count),
            ("enrichment_call_count", self.enrichment_call_count),
            ("enrichment_cache_hit_count", self.enrichment_cache_hit_count),
            ("review_request_count", self.review_request_count),
            ("action_dispatch_count", self.action_dispatch_count),
            ("action_success_count", self.action_success_count),
            ("action_failure_count", self.action_failure_count),
            ("action_blocked_count", self.action_blocked_count),
            ("action_skipped_count", self.action_skipped_count),
        ):
            _require_nonnegative_integer(value, name)
        if (
            not isinstance(self.average_latency_ms, (int, float))
            or isinstance(self.average_latency_ms, bool)
            or not math.isfinite(self.average_latency_ms)
            or self.average_latency_ms < 0
        ):
            raise MetricsError("average_latency_ms must be a finite non-negative number")
        if not self.p50_latency_ms <= self.p95_latency_ms <= self.p99_latency_ms:
            raise MetricsError("latency percentiles must be ordered")
        if self.enrichment_cache_hit_count > self.enrichment_call_count:
            raise MetricsError("enrichment cache hits must not exceed enrichment calls")
        _decimal(self.total_known_cost_usd, "total_known_cost_usd")
        _decimal(self.average_known_cost_usd, "average_known_cost_usd")


def aggregate_metrics(metrics: Sequence[RunMetrics]) -> AggregateMetrics:
    """Aggregate per-run metrics for one experiment arm."""
    if not metrics:
        raise MetricsError("metrics must not be empty")
    for metric in metrics:
        if not isinstance(metric, RunMetrics):
            raise MetricsError("metrics must contain RunMetrics values")
    arms = {metric.arm for metric in metrics}
    if len(arms) != 1:
        raise MetricsError("metrics must belong to one experiment arm")
    latencies = sorted(metric.total_latency_ms for metric in metrics)
    total_cost = sum(
        (Decimal(metric.cost.total_known_cost_usd) for metric in metrics),
        Decimal(0),
    )
    return AggregateMetrics(
        arm=metrics[0].arm,
        run_count=len(metrics),
        total_latency_ms=sum(latencies),
        average_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=_percentile(latencies, 0.50),
        p95_latency_ms=_percentile(latencies, 0.95),
        p99_latency_ms=_percentile(latencies, 0.99),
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
    return Evaluation(
        evaluation_id=_stable_id(trace.experiment_run.run_id, label.label_id, evaluated_at),
        run_ref=ArtifactRef(
            trace.experiment_run.run_id,
            "1.0",
            _hash_record(trace.experiment_run),
        ),
        expert_label_ref=ArtifactRef(
            label.label_id,
            label.version,
            _hash_record(label),
        ),
        evaluator_version=evaluator_version,
        evaluated_at=evaluated_at,
        criteria=criteria,
    )


def _cost_from_workflow(cost: WorkflowCost) -> CostBreakdown:
    if not isinstance(cost, WorkflowCost):
        raise MetricsError("cost must be a WorkflowCost value")
    return CostBreakdown(
        enrichment_cost_usd=cost.enrichment_cost_usd,
        analyst_cost_usd=cost.analyst_cost_usd,
        unknown_charge_count=cost.unknown_enrichment_charge_count,
    )


def _stage_metrics(spans: Sequence[StageSpan]) -> tuple[StageMetrics, ...]:
    grouped: dict[str, list[int]] = {}
    for span in spans:
        grouped.setdefault(span.kind, []).append(span.duration_ms)
    return tuple(
        StageMetrics(
            kind=kind,
            count=len(durations),
            total_duration_ms=sum(durations),
            minimum_duration_ms=min(durations),
            maximum_duration_ms=max(durations),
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
