"""API-only workflow contracts."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum

from .domain import (
    ActionProposal,
    AnalystTier,
    ArtifactRef,
    Case,
    CacheMode,
    DecisionRecord,
    EnrichmentAttempt,
    ExperimentArm,
    ExperimentRun,
    RunConfiguration,
    RunMode,
)
from .errors import WorkflowError
from .reviews import ReviewBinding
from .trace import StageSpan


class WorkflowStatus(str, Enum):
    """Names the terminal state of API-only triage."""

    TRIAGE_COMPLETE = "triage_complete"
    PENDING_REVIEW = "pending_review"
    READY_FOR_ACTION = "ready_for_action"


@dataclass(frozen=True, slots=True)
class EnrichmentStep:
    """Defines one deterministic enrichment lookup in the plan."""

    step_id: str
    provider: str
    operation: str
    target: str
    fixture_id: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("step_id", self.step_id),
            ("provider", self.provider),
            ("operation", self.operation),
            ("target", self.target),
        ):
            _require_identifier(value, name)
        if self.fixture_id is not None:
            _require_identifier(self.fixture_id, "fixture_id")


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Contains only the case and completed enrichment evidence."""

    case: Case
    evidence_by_step: Mapping[str, EnrichmentAttempt]

    def __post_init__(self) -> None:
        if not isinstance(self.case, Case):
            raise WorkflowError("case must be a Case value")
        try:
            copied = dict(self.evidence_by_step)
        except (TypeError, ValueError) as error:
            raise WorkflowError("evidence_by_step must be a mapping") from error
        for step_id, attempt in copied.items():
            _require_identifier(step_id, "evidence step ID")
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError("evidence values must be EnrichmentAttempt values")
        object.__setattr__(self, "case", deepcopy(self.case))
        object.__setattr__(self, "evidence_by_step", deepcopy(copied))


@dataclass(frozen=True, slots=True)
class ReviewStep:
    """Defines one analyst tier in an optional escalation path."""

    tier: AnalystTier
    queue_delay_ms: int
    active_handling_time_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.tier, AnalystTier):
            raise WorkflowError("tier must be an AnalystTier value")
        _require_nonnegative_integer(self.queue_delay_ms, "queue_delay_ms")
        _require_nonnegative_integer(
            self.active_handling_time_ms, "active_handling_time_ms"
        )


@dataclass(frozen=True, slots=True)
class ReviewSpec:
    """Defines an analyst review and its escalation path."""

    review_id: str
    reason: str
    permitted_responses: tuple[str, ...]
    steps: tuple[ReviewStep, ...]
    proposal_ids: tuple[str, ...] = ()
    requirement_refs: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.review_id, "review_id")
        _require_text(self.reason, "reason")
        if not self.permitted_responses:
            raise WorkflowError("permitted_responses must not be empty")
        for response in self.permitted_responses:
            _require_identifier(response, "permitted response", allow_whitespace=True)
        if len(set(self.permitted_responses)) != len(self.permitted_responses):
            raise WorkflowError("permitted_responses must not contain duplicates")
        if not self.steps:
            raise WorkflowError("review steps must not be empty")
        for step in self.steps:
            if not isinstance(step, ReviewStep):
                raise WorkflowError("steps must contain ReviewStep values")
        tier_values = [step.tier.value for step in self.steps]
        if len(set(tier_values)) != len(tier_values):
            raise WorkflowError("review steps must not repeat an analyst tier")
        if tier_values != sorted(tier_values, key=_analyst_tier_order):
            raise WorkflowError("review steps must be ordered by analyst tier")
        for proposal_id in self.proposal_ids:
            _require_identifier(proposal_id, "proposal ID")
        if len(set(self.proposal_ids)) != len(self.proposal_ids):
            raise WorkflowError("proposal_ids must not contain duplicates")
        for requirement_ref in self.requirement_refs:
            if not isinstance(requirement_ref, ArtifactRef):
                raise WorkflowError("requirement_refs must contain ArtifactRef values")
        if len(set(self.requirement_refs)) != len(self.requirement_refs):
            raise WorkflowError("requirement_refs must not contain duplicates")


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """Contains a deterministic decision, proposals, and review specifications."""

    decision: DecisionRecord
    action_proposals: tuple[ActionProposal, ...] = ()
    review_specs: tuple[ReviewSpec, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    sop_requirement_refs: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.decision, DecisionRecord):
            raise WorkflowError("decision must be a DecisionRecord value")
        for proposal in self.action_proposals:
            if not isinstance(proposal, ActionProposal):
                raise WorkflowError("action_proposals must contain ActionProposal values")
        proposal_ids = tuple(proposal.proposal_id for proposal in self.action_proposals)
        if len(set(proposal_ids)) != len(proposal_ids):
            raise WorkflowError("action proposals must have unique IDs")
        if set(proposal_ids) != set(self.decision.proposed_action_ids):
            raise WorkflowError("decision and action proposal IDs must match")
        for review in self.review_specs:
            if not isinstance(review, ReviewSpec):
                raise WorkflowError("review_specs must contain ReviewSpec values")
        review_ids = tuple(review.review_id for review in self.review_specs)
        if len(set(review_ids)) != len(review_ids):
            raise WorkflowError("review specifications must have unique IDs")
        proposal_id_set = set(proposal_ids)
        for review in self.review_specs:
            if not set(review.proposal_ids).issubset(proposal_id_set):
                raise WorkflowError("review references an unknown proposal")
        for rule_id in self.matched_rule_ids:
            _require_identifier(rule_id, "matched rule ID")
        if len(set(self.matched_rule_ids)) != len(self.matched_rule_ids):
            raise WorkflowError("matched_rule_ids must not contain duplicates")
        for requirement_ref in self.sop_requirement_refs:
            if not isinstance(requirement_ref, ArtifactRef):
                raise WorkflowError(
                    "sop_requirement_refs must contain ArtifactRef values"
                )
        if len(set(self.sop_requirement_refs)) != len(self.sop_requirement_refs):
            raise WorkflowError("sop_requirement_refs must not contain duplicates")


@dataclass(frozen=True, slots=True)
class AnalystRate:
    """Defines the loaded annual cost and workable hours for one tier."""

    tier: AnalystTier
    annual_loaded_cost_usd: Decimal | int | float | str
    annual_workable_hours: Decimal | int | float | str

    def __post_init__(self) -> None:
        if not isinstance(self.tier, AnalystTier):
            raise WorkflowError("tier must be an AnalystTier value")
        annual_cost = _decimal(self.annual_loaded_cost_usd, "annual_loaded_cost_usd")
        annual_hours = _decimal(self.annual_workable_hours, "annual_workable_hours")
        if annual_cost < 0:
            raise WorkflowError("annual_loaded_cost_usd must not be negative")
        if annual_hours <= 0:
            raise WorkflowError("annual_workable_hours must be positive")
        object.__setattr__(self, "annual_loaded_cost_usd", annual_cost)
        object.__setattr__(self, "annual_workable_hours", annual_hours)

    @property
    def hourly_rate(self) -> Decimal:
        """Return the loaded hourly rate for this tier."""
        return self.annual_loaded_cost_usd / self.annual_workable_hours


@dataclass(frozen=True, slots=True)
class AnalystCostModel:
    """Calculates analyst labor cost from explicit tier rates."""

    rates: tuple[AnalystRate, ...]
    version: str = "analyst-cost-v1"
    _rates_by_tier: Mapping[AnalystTier, AnalystRate] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        _require_identifier(self.version, "version")
        try:
            copied_rates = tuple(self.rates)
        except TypeError as error:
            raise WorkflowError("rates must be iterable") from error
        if len(copied_rates) != len(AnalystTier):
            raise WorkflowError("rates must define every analyst tier exactly once")
        rates_by_tier: dict[AnalystTier, AnalystRate] = {}
        for rate in copied_rates:
            if not isinstance(rate, AnalystRate):
                raise WorkflowError("rates must contain AnalystRate values")
            if rate.tier in rates_by_tier:
                raise WorkflowError("rates must not repeat an analyst tier")
            rates_by_tier[rate.tier] = rate
        if set(rates_by_tier) != set(AnalystTier):
            raise WorkflowError("rates must define every analyst tier exactly once")
        object.__setattr__(self, "rates", copied_rates)
        object.__setattr__(self, "_rates_by_tier", rates_by_tier)

    def cost_for(self, tier: AnalystTier, active_handling_time_ms: int) -> Decimal:
        """Return the labor cost for one review at the specified tier."""
        if not isinstance(tier, AnalystTier):
            raise WorkflowError("tier must be an AnalystTier value")
        _require_nonnegative_integer(active_handling_time_ms, "active_handling_time_ms")
        rate = self._rates_by_tier[tier]
        return rate.hourly_rate * Decimal(active_handling_time_ms) / Decimal(3_600_000)


@dataclass(frozen=True, slots=True)
class WorkflowCost:
    """Stores exact known workflow costs as decimal strings."""

    enrichment_cost_usd: str
    unknown_enrichment_charge_count: int
    analyst_cost_usd: str
    total_known_cost_usd: str

    def __post_init__(self) -> None:
        for name, value in (
            ("enrichment_cost_usd", self.enrichment_cost_usd),
            ("analyst_cost_usd", self.analyst_cost_usd),
            ("total_known_cost_usd", self.total_known_cost_usd),
        ):
            _require_text(value, name)
            _decimal(value, name)
        _require_nonnegative_integer(
            self.unknown_enrichment_charge_count,
            "unknown_enrichment_charge_count",
        )


@dataclass(frozen=True, slots=True)
class WorkflowSpec:
    """Pins the inputs and modeled timing for one API-only run."""

    run_id: str
    scenario_ref: ArtifactRef
    sop_bundle_ref: ArtifactRef
    configuration_ref: ArtifactRef
    configuration: RunConfiguration
    workflow_version: str
    policy_version: str
    started_at: str
    analyst_cost_model: AnalystCostModel
    policy_latency_ms: int = 0
    cache_latency_ms: int = 0
    cache_seed: tuple[EnrichmentAttempt, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.run_id, "run_id")
        _require_identifier(self.workflow_version, "workflow_version")
        _require_identifier(self.policy_version, "policy_version")
        _require_timestamp(self.started_at, "started_at")
        if not isinstance(self.configuration, RunConfiguration):
            raise WorkflowError("configuration must be a RunConfiguration value")
        for name, value in (
            ("scenario_ref", self.scenario_ref),
            ("sop_bundle_ref", self.sop_bundle_ref),
            ("configuration_ref", self.configuration_ref),
        ):
            if not isinstance(value, ArtifactRef):
                raise WorkflowError(f"{name} must be an ArtifactRef value")
        if self.configuration.arm is not ExperimentArm.API_ONLY:
            raise WorkflowError("WorkflowSpec requires the API_ONLY experiment arm")
        if self.configuration.mode not in {RunMode.MOCK, RunMode.REPLAY}:
            raise WorkflowError("API-only workflow supports MOCK and REPLAY modes")
        if self.configuration_ref.artifact_id != self.configuration.configuration_id:
            raise WorkflowError("configuration_ref must identify configuration")
        if not isinstance(self.analyst_cost_model, AnalystCostModel):
            raise WorkflowError("analyst_cost_model must be an AnalystCostModel value")
        _require_nonnegative_integer(self.policy_latency_ms, "policy_latency_ms")
        _require_nonnegative_integer(self.cache_latency_ms, "cache_latency_ms")
        try:
            copied_seed = tuple(self.cache_seed)
        except TypeError as error:
            raise WorkflowError("cache_seed must be iterable") from error
        for seed in copied_seed:
            if not isinstance(seed, EnrichmentAttempt):
                raise WorkflowError("cache_seed must contain EnrichmentAttempt values")
        if self.configuration.cache_mode is CacheMode.COLD and copied_seed:
            raise WorkflowError("COLD cache mode must not include cache_seed")
        if self.configuration.cache_mode is CacheMode.WARM and not copied_seed:
            raise WorkflowError("WARM cache mode requires cache_seed")
        object.__setattr__(self, "cache_seed", copied_seed)


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """Contains one completed API-only triage result."""

    experiment_run: ExperimentRun
    stage_spans: tuple[StageSpan, ...]
    review_bindings: tuple[ReviewBinding, ...]
    cost: WorkflowCost
    status: str
    workflow_version: str
    policy_version: str
    analyst_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_run, ExperimentRun):
            raise WorkflowError("experiment_run must be an ExperimentRun value")
        if self.status not in {
            WorkflowStatus.TRIAGE_COMPLETE,
            WorkflowStatus.PENDING_REVIEW,
            WorkflowStatus.READY_FOR_ACTION,
        }:
            raise WorkflowError("status is not a supported workflow status")
        for version_name, version in (
            ("workflow_version", self.workflow_version),
            ("policy_version", self.policy_version),
            ("analyst_version", self.analyst_version),
        ):
            _require_identifier(version, version_name)
        for span in self.stage_spans:
            if not isinstance(span, StageSpan):
                raise WorkflowError("stage_spans must contain StageSpan values")
        span_ids = tuple(span.stage_id for span in self.stage_spans)
        if len(set(span_ids)) != len(span_ids):
            raise WorkflowError("stage spans must have unique IDs")
        for binding in self.review_bindings:
            if not isinstance(binding, ReviewBinding):
                raise WorkflowError("review_bindings must contain ReviewBinding values")
        binding_ids = tuple(binding.request_id for binding in self.review_bindings)
        if len(set(binding_ids)) != len(binding_ids):
            raise WorkflowError("review bindings must have unique request IDs")
        if not isinstance(self.cost, WorkflowCost):
            raise WorkflowError("cost must be a WorkflowCost value")


def _analyst_tier_order(value: str) -> int:
    return {
        AnalystTier.TIER_1.value: 1,
        AnalystTier.TIER_2.value: 2,
        AnalystTier.TIER_3.value: 3,
    }[value]


def _decimal(value: Decimal | int | float | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise WorkflowError(f"{name} must be a finite decimal number")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise WorkflowError(f"{name} must be a finite decimal number") from error
    if not parsed.is_finite():
        raise WorkflowError(f"{name} must be a finite decimal number")
    return parsed


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _require_identifier(value: object, name: str, *, allow_whitespace: bool = False) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    if not allow_whitespace and any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")


def _require_timestamp(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be an ISO 8601 timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise WorkflowError(f"{name} must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise WorkflowError(f"{name} must include a timezone")


from .api_only import (
    AnalystSimulator,
    ApiOnlyPolicy,
    ScriptedAnalyst,
    ScriptedResolution,
    run_api_only,
)
