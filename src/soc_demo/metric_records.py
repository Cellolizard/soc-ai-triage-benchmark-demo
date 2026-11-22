"""Store normalized experiment metrics records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from .actions import AuditEvent
from .approval_simulation import ApprovalSimulationTrace
from .decision_call_records import copy_decision_costs
from .domain import ExperimentRun, SchemaError
from .failures import RunFailure
from .reviews import ReviewBinding
from .trace import StageSpan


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
    decision_model_costs: Mapping[str, str] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision_model_costs", copy_decision_costs(self.decision_model_costs))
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
                *(Decimal(value) for value in self.decision_model_costs.values()),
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
    review_bindings: tuple[ReviewBinding, ...] = ()
    audit_events: tuple[AuditEvent, ...] = ()
    scenario_family: str | None = None
    severity: str | None = None
    failure: RunFailure | None = None
    approval_simulation: ApprovalSimulationTrace | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_run, ExperimentRun):
            raise MetricsError("experiment_run must be an ExperimentRun value")
        if not isinstance(self.cost, CostBreakdown):
            raise MetricsError("cost must be a CostBreakdown value")
        for binding in self.review_bindings:
            if not isinstance(binding, ReviewBinding):
                raise MetricsError("review_bindings must contain ReviewBinding values")
        binding_ids = tuple(binding.request_id for binding in self.review_bindings)
        if len(binding_ids) != len(set(binding_ids)):
            raise MetricsError("review_bindings must have unique request IDs")
        review_ids = {request.request_id for request in self.experiment_run.review_requests}
        if not set(binding_ids).issubset(review_ids):
            raise MetricsError("review_bindings must reference known review requests")
        if self.failure is not None and not isinstance(self.failure, RunFailure):
            raise MetricsError("failure must be a RunFailure value")
        if self.approval_simulation is not None and not isinstance(
            self.approval_simulation, ApprovalSimulationTrace
        ):
            raise MetricsError("approval_simulation must be an ApprovalSimulationTrace value")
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
        if self.failure is not None:
            if self.failure.stage_id not in stage_ids:
                raise MetricsError("failure must reference a recorded stage")
            if self.experiment_run.terminal_outcome != "failed":
                raise MetricsError("failure requires a failed terminal outcome")
        event_ids = []
        for event in self.audit_events:
            if not isinstance(event, AuditEvent):
                raise MetricsError("audit_events must contain AuditEvent values")
            if event.run_id != self.experiment_run.run_id:
                raise MetricsError("audit event run IDs must match experiment_run")
            event_ids.append(event.event_id)
        if len(event_ids) != len(set(event_ids)):
            raise MetricsError("audit_events must have unique IDs")


@dataclass(frozen=True, slots=True)
class StageMetrics:
    """Counts all stages and summarizes known durations as a recorded subtotal."""

    kind: str
    count: int
    total_duration_ms: int
    minimum_duration_ms: int | None
    maximum_duration_ms: int | None
    unknown_duration_count: int = 0

    def __post_init__(self) -> None:
        _require_identifier(self.kind, "stage kind")
        _require_positive_integer(self.count, "stage count")
        for name, value in (
            ("total_duration_ms", self.total_duration_ms),
            ("unknown_duration_count", self.unknown_duration_count),
        ):
            _require_nonnegative_integer(value, name)
        if self.unknown_duration_count > self.count:
            raise MetricsError("unknown_duration_count must not exceed stage count")
        if self.unknown_duration_count == self.count:
            if (
                self.total_duration_ms != 0
                or self.minimum_duration_ms is not None
                or self.maximum_duration_ms is not None
            ):
                raise MetricsError("unknown stage durations require zero total and null extrema")
            return
        _require_nonnegative_integer(self.minimum_duration_ms, "minimum_duration_ms")
        _require_nonnegative_integer(self.maximum_duration_ms, "maximum_duration_ms")
        if self.minimum_duration_ms > self.maximum_duration_ms:
            raise MetricsError("minimum_duration_ms must not exceed maximum_duration_ms")
        if self.maximum_duration_ms > self.total_duration_ms:
            raise MetricsError("maximum_duration_ms must not exceed total_duration_ms")


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Contains run metrics; latency is a recorded subtotal when duration is unknown."""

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
    unknown_duration_count: int = 0
    approval_task_outcome_counts: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.run_id, "run_id")
        _require_identifier(self.scenario_id, "scenario_id")
        if self.scenario_family is not None:
            _require_identifier(self.scenario_family, "scenario_family")
        if self.severity is not None:
            _require_identifier(self.severity, "severity")
        _require_identifier(self.arm, "arm")
        _require_nonnegative_integer(self.unknown_duration_count, "unknown_duration_count")
        if self.unknown_duration_count > 1:
            raise MetricsError("unknown_duration_count must not exceed one per run")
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
        _validate_count_pairs(
            self.approval_task_outcome_counts, "approval_task_outcome_counts",
        )
        if not isinstance(self.cost, CostBreakdown):
            raise MetricsError("cost must be a CostBreakdown value")


@dataclass(frozen=True, slots=True)
class AggregateMetrics:
    """Summarizes costs and operational counts across all runs.

    Latency uses complete execution timings, including known-duration failures.
    Latency summaries are null without samples.
    """

    arm: str
    run_count: int
    total_latency_ms: int
    average_latency_ms: float | None
    p50_latency_ms: int | None
    p95_latency_ms: int | None
    p99_latency_ms: int | None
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
    failed_run_count: int = 0
    unknown_duration_count: int = 0
    latency_sample_count: int | None = None
    approval_task_outcome_counts: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.arm, "arm")
        _require_positive_integer(self.run_count, "run_count")
        _require_nonnegative_integer(self.unknown_duration_count, "unknown_duration_count")
        if self.latency_sample_count is None:
            object.__setattr__(
                self, "latency_sample_count", self.run_count - self.unknown_duration_count
            )
        for name, value in (
            ("total_latency_ms", self.total_latency_ms),
            ("failed_run_count", self.failed_run_count),
            ("unknown_duration_count", self.unknown_duration_count),
            ("latency_sample_count", self.latency_sample_count),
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
        if self.failed_run_count > self.run_count:
            raise MetricsError("failed_run_count must not exceed run_count")
        if self.latency_sample_count + self.unknown_duration_count != self.run_count:
            raise MetricsError("latency sample and unknown duration counts must sum to run_count")
        if self.latency_sample_count == 0:
            if self.total_latency_ms != 0 or any(value is not None for value in (
                self.average_latency_ms, self.p50_latency_ms,
                self.p95_latency_ms, self.p99_latency_ms,
            )):
                raise MetricsError("empty latency samples require zero total and null summaries")
        else:
            for name in ("p50_latency_ms", "p95_latency_ms", "p99_latency_ms"):
                _require_nonnegative_integer(getattr(self, name), name)
        if self.latency_sample_count and (
            not isinstance(self.average_latency_ms, (int, float))
            or isinstance(self.average_latency_ms, bool)
            or not math.isfinite(self.average_latency_ms)
            or self.average_latency_ms < 0
        ):
            raise MetricsError("average_latency_ms must be a finite non-negative number")
        if self.latency_sample_count and not (
            self.p50_latency_ms <= self.p95_latency_ms <= self.p99_latency_ms
        ):
            raise MetricsError("latency percentiles must be ordered")
        if self.enrichment_cache_hit_count > self.enrichment_call_count:
            raise MetricsError("enrichment cache hits must not exceed enrichment calls")
        _validate_count_pairs(
            self.approval_task_outcome_counts, "approval_task_outcome_counts",
        )
        _decimal(self.total_known_cost_usd, "total_known_cost_usd")
        _decimal(self.average_known_cost_usd, "average_known_cost_usd")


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


def _validate_count_pairs(values: Sequence[tuple[str, int]], name: str) -> None:
    keys = []
    for key, count in values:
        _require_identifier(key, f"{name} key")
        _require_nonnegative_integer(count, f"{name} count")
        keys.append(key)
    if len(keys) != len(set(keys)):
        raise MetricsError(f"{name} must not contain duplicate keys")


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
