"""Deterministic API-only workflow contracts and execution."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Protocol

from .domain import (
    ActionProposal,
    AnalystTier,
    ArtifactRef,
    Case,
    CacheMode,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    ExperimentArm,
    ExperimentRun,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    RunConfiguration,
    RunMode,
    Scenario,
    SchemaError,
)
from .enrichment import EnrichmentRequest, EnrichmentService, MockEnrichmentProvider
from .scenarios import validate_scenario_ref


class WorkflowError(SchemaError):
    """Raised when a workflow specification or result is invalid."""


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


class ApiOnlyPolicy(Protocol):
    """Defines deterministic planning and evaluation for the API-only arm."""

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return the ordered precomputed enrichment plan."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Evaluate the completed evidence bundle."""


class AnalystSimulator(Protocol):
    """Defines the human-review simulation boundary."""

    def resolve(self, request: ReviewRequest) -> ReviewResolution:
        """Resolve one simulated analyst review request."""


@dataclass(frozen=True, slots=True)
class ScriptedResolution:
    """Defines the response returned for one scripted review request."""

    outcome: ReviewOutcome
    response: str

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, ReviewOutcome):
            raise WorkflowError("outcome must be a ReviewOutcome value")
        _require_text(self.response, "response")


@dataclass(slots=True)
class ScriptedAnalyst:
    """Resolves review requests from an explicit response script."""

    responses: Mapping[str, ScriptedResolution]
    version: str = "scripted-analyst-v1"

    def __post_init__(self) -> None:
        _require_identifier(self.version, "version")
        copied = dict(self.responses)
        for request_id, resolution in copied.items():
            _require_identifier(request_id, "request ID")
            if not isinstance(resolution, ScriptedResolution):
                raise WorkflowError("responses must contain ScriptedResolution values")
        object.__setattr__(self, "responses", copied)

    def resolve(self, request: ReviewRequest) -> ReviewResolution:
        """Return the scripted response at the logical review completion time."""
        if not isinstance(request, ReviewRequest):
            raise WorkflowError("request must be a ReviewRequest value")
        resolution = self.responses.get(request.request_id)
        if resolution is None:
            raise WorkflowError(f"no scripted response exists for {request.request_id}")
        resolved_at = _timestamp_at(
            request.requested_at,
            request.queue_delay_ms + request.active_handling_time_ms,
        )
        return ReviewResolution(resolution.outcome, resolution.response, resolved_at)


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
class StageSpan:
    """Records one deterministic logical stage interval."""

    stage_id: str
    kind: str
    start_offset_ms: int
    duration_ms: int
    record_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.stage_id, "stage_id")
        _require_identifier(self.kind, "kind")
        _require_nonnegative_integer(self.start_offset_ms, "start_offset_ms")
        _require_nonnegative_integer(self.duration_ms, "duration_ms")
        for record_id in self.record_ids:
            _require_identifier(record_id, "record ID")
        if len(set(self.record_ids)) != len(self.record_ids):
            raise WorkflowError("record_ids must not contain duplicates")

    @property
    def end_offset_ms(self) -> int:
        """Return the logical end offset for this stage."""
        return self.start_offset_ms + self.duration_ms


@dataclass(frozen=True, slots=True)
class ReviewBinding:
    """Associates a review request with proposals and SOP requirements."""

    request_id: str
    proposal_ids: tuple[str, ...] = ()
    requirement_refs: tuple[ArtifactRef, ...] = ()
    chain_id: str | None = None
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.request_id, "request_id")
        for proposal_id in self.proposal_ids:
            _require_identifier(proposal_id, "proposal ID")
        if len(set(self.proposal_ids)) != len(self.proposal_ids):
            raise WorkflowError("proposal_ids must not contain duplicates")
        for requirement_ref in self.requirement_refs:
            if not isinstance(requirement_ref, ArtifactRef):
                raise WorkflowError("requirement_refs must contain ArtifactRef values")
        if len(set(self.requirement_refs)) != len(self.requirement_refs):
            raise WorkflowError("requirement_refs must not contain duplicates")
        if self.chain_id is not None:
            _require_identifier(self.chain_id, "chain_id")
        if self.sequence_index is not None:
            _require_nonnegative_integer(self.sequence_index, "sequence_index")
        if (self.chain_id is None) != (self.sequence_index is None):
            raise WorkflowError("chain_id and sequence_index must be supplied together")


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


def run_api_only(
    spec: WorkflowSpec,
    scenario: Scenario,
    policy: ApiOnlyPolicy,
    analyst: AnalystSimulator,
) -> WorkflowResult:
    """Run deterministic enrichment, policy evaluation, and analyst review."""
    _validate_workflow_inputs(spec, scenario, policy, analyst)
    provider = MockEnrichmentProvider(
        scenario.enrichment_fixtures,
        fault_schedule=scenario.fault_schedule,
    )
    service = EnrichmentService(
        provider,
        cache_mode=spec.configuration.cache_mode,
        cache_seed=spec.cache_seed,
        cache_latency_ms=spec.cache_latency_ms,
        scenario_fingerprint=spec.scenario_ref.content_hash,
        provider_version=provider.provider_version,
    )

    case = deepcopy(scenario.case)
    steps = _validate_plan(policy.plan(case))
    attempts_by_step: dict[str, EnrichmentAttempt] = {}
    stage_spans: list[StageSpan] = []
    elapsed_ms = 0
    for step in steps:
        request = EnrichmentRequest(
            run_id=spec.run_id,
            call_id=f"enrichment-{step.step_id}",
            provider=step.provider,
            operation=step.operation,
            target=step.target,
            requested_at=_timestamp_at(spec.started_at, elapsed_ms),
            fixture_id=step.fixture_id,
        )
        attempt = service.lookup(request)
        attempts_by_step[step.step_id] = attempt
        stage_spans.append(
            StageSpan(
                stage_id=f"enrichment-{step.step_id}",
                kind="enrichment",
                start_offset_ms=elapsed_ms,
                duration_ms=attempt.simulated_latency_ms,
                record_ids=(attempt.attempt_id,),
            )
        )
        elapsed_ms += attempt.simulated_latency_ms

    context = PolicyContext(case, attempts_by_step)
    policy_result = policy.evaluate(context)
    _validate_policy_evidence(policy_result, case, attempts_by_step.values())
    policy_record_ids = (policy_result.decision.decision_id,) + tuple(
        proposal.proposal_id for proposal in policy_result.action_proposals
    )
    stage_spans.append(
        StageSpan(
            stage_id="policy-evaluation",
            kind="policy_evaluation",
            start_offset_ms=elapsed_ms,
            duration_ms=spec.policy_latency_ms,
            record_ids=policy_record_ids,
        )
    )
    elapsed_ms += spec.policy_latency_ms

    review_requests: list[ReviewRequest] = []
    review_bindings: list[ReviewBinding] = []
    analyst_cost = Decimal(0)
    review_terminal_outcomes: list[ReviewOutcome] = []
    for review in policy_result.review_specs:
        terminal_outcome: ReviewOutcome | None = None
        for step_index, review_step in enumerate(review.steps):
            request_id = f"{review.review_id}-{review_step.tier.value}"
            request = ReviewRequest(
                request_id=request_id,
                reason=review.reason,
                analyst_tier=review_step.tier,
                permitted_responses=review.permitted_responses,
                requested_at=_timestamp_at(spec.started_at, elapsed_ms),
                queue_delay_ms=review_step.queue_delay_ms,
                active_handling_time_ms=review_step.active_handling_time_ms,
                evidence_refs=policy_result.decision.evidence_refs,
            )
            queue_stage_id = f"{request_id}-queue"
            handling_stage_id = f"{request_id}-handling"
            stage_spans.append(
                StageSpan(
                    stage_id=queue_stage_id,
                    kind="human_queue",
                    start_offset_ms=elapsed_ms,
                    duration_ms=request.queue_delay_ms,
                    record_ids=(request.request_id,),
                )
            )
            elapsed_ms += request.queue_delay_ms
            stage_spans.append(
                StageSpan(
                    stage_id=handling_stage_id,
                    kind="human_handling",
                    start_offset_ms=elapsed_ms,
                    duration_ms=request.active_handling_time_ms,
                    record_ids=(request.request_id,),
                )
            )
            elapsed_ms += request.active_handling_time_ms
            resolution = analyst.resolve(request)
            _validate_resolution(request, resolution, spec.started_at, elapsed_ms)
            request = _with_resolution(request, resolution)
            review_requests.append(request)
            review_bindings.append(
                ReviewBinding(
                    request_id=request.request_id,
                    proposal_ids=review.proposal_ids,
                    requirement_refs=review.requirement_refs,
                    chain_id=review.review_id,
                    sequence_index=step_index,
                )
            )
            analyst_cost += spec.analyst_cost_model.cost_for(
                review_step.tier,
                review_step.active_handling_time_ms,
            )
            if resolution.outcome is not ReviewOutcome.ESCALATED:
                terminal_outcome = resolution.outcome
                break
            if step_index == len(review.steps) - 1:
                terminal_outcome = resolution.outcome
                break
        if terminal_outcome is not None:
            review_terminal_outcomes.append(terminal_outcome)

    enrichment_cost = Decimal(0)
    unknown_enrichment_charges = 0
    for attempt in service.history:
        if attempt.cost_usd is None:
            unknown_enrichment_charges += 1
        else:
            enrichment_cost += Decimal(str(attempt.cost_usd))

    proposal_ids = tuple(proposal.proposal_id for proposal in policy_result.action_proposals)
    bindings_by_proposal = {
        proposal_id
        for binding in review_bindings
        for proposal_id in binding.proposal_ids
    }
    approval_required = {
        proposal.proposal_id
        for proposal in policy_result.action_proposals
        if proposal.requires_approval
    }
    if not approval_required.issubset(bindings_by_proposal):
        raise WorkflowError("every approval-required proposal must have a review binding")
    status = _workflow_status(
        policy_result.decision,
        proposal_ids,
        approval_required,
        bindings_by_proposal,
        review_terminal_outcomes,
    )
    ended_at = _timestamp_at(spec.started_at, elapsed_ms)
    experiment_run = ExperimentRun(
        run_id=spec.run_id,
        scenario_ref=spec.scenario_ref,
        sop_bundle_ref=spec.sop_bundle_ref,
        configuration_ref=spec.configuration_ref,
        arm=spec.configuration.arm,
        mode=spec.configuration.mode,
        cache_mode=spec.configuration.cache_mode,
        seed=spec.configuration.seed,
        started_at=spec.started_at,
        decisions=(policy_result.decision,),
        enrichment_attempts=service.history,
        action_proposals=policy_result.action_proposals,
        action_attempts=(),
        review_requests=tuple(review_requests),
        ended_at=ended_at,
        terminal_outcome=status,
    )
    return WorkflowResult(
        experiment_run=experiment_run,
        stage_spans=tuple(stage_spans),
        review_bindings=tuple(review_bindings),
        cost=WorkflowCost(
            enrichment_cost_usd=_decimal_string(enrichment_cost),
            unknown_enrichment_charge_count=unknown_enrichment_charges,
            analyst_cost_usd=_decimal_string(analyst_cost),
            total_known_cost_usd=_decimal_string(enrichment_cost + analyst_cost),
        ),
        status=status,
        workflow_version=spec.workflow_version,
        policy_version=spec.policy_version,
        analyst_version=getattr(analyst, "version", "unversioned-analyst"),
    )


def _validate_workflow_inputs(
    spec: WorkflowSpec,
    scenario: Scenario,
    policy: ApiOnlyPolicy,
    analyst: AnalystSimulator,
) -> None:
    if not isinstance(spec, WorkflowSpec):
        raise WorkflowError("spec must be a WorkflowSpec value")
    if not isinstance(scenario, Scenario):
        raise WorkflowError("scenario must be a Scenario value")
    validate_scenario_ref(scenario, spec.scenario_ref)
    if scenario.sop_bundle_ref != spec.sop_bundle_ref:
        raise WorkflowError("sop_bundle_ref does not match the scenario")
    if not callable(getattr(policy, "plan", None)) or not callable(
        getattr(policy, "evaluate", None)
    ):
        raise WorkflowError("policy must implement plan and evaluate")
    if not callable(getattr(analyst, "resolve", None)):
        raise WorkflowError("analyst must implement resolve")


def _validate_plan(value: object) -> tuple[EnrichmentStep, ...]:
    if not isinstance(value, Iterable):
        raise WorkflowError("policy.plan must return an iterable")
    try:
        steps = tuple(value)
    except TypeError as error:
        raise WorkflowError("policy.plan must return an iterable") from error
    for step in steps:
        if not isinstance(step, EnrichmentStep):
            raise WorkflowError("policy.plan must return EnrichmentStep values")
    step_ids = tuple(step.step_id for step in steps)
    if len(set(step_ids)) != len(step_ids):
        raise WorkflowError("enrichment steps must have unique IDs")
    return steps


def _validate_policy_evidence(
    result: PolicyResult,
    case: Case,
    attempts: object,
) -> None:
    if not isinstance(result, PolicyResult):
        raise WorkflowError("policy.evaluate must return a PolicyResult value")
    known_ids = {case.case_id}
    known_ids.update(alert.alert_id for alert in case.alerts)
    known_ids.update(event.event_id for event in case.events)
    known_ids.update(entity.entity_id for entity in case.entities)
    known_ids.update(attempt.attempt_id for attempt in attempts)
    evidence_refs = list(result.decision.evidence_refs)
    evidence_refs.extend(
        evidence_ref
        for proposal in result.action_proposals
        for evidence_ref in proposal.evidence_refs
    )
    for evidence_ref in evidence_refs:
        if not isinstance(evidence_ref, EvidenceRef):
            raise WorkflowError("evidence references must be EvidenceRef values")
        if evidence_ref.reference_id not in known_ids:
            raise WorkflowError(
                f"evidence reference {evidence_ref.reference_id} does not exist"
            )


def _validate_resolution(
    request: ReviewRequest,
    resolution: ReviewResolution,
    started_at: str,
    elapsed_ms: int,
) -> None:
    if not isinstance(resolution, ReviewResolution):
        raise WorkflowError("analyst.resolve must return a ReviewResolution value")
    if resolution.response not in request.permitted_responses:
        raise WorkflowError(
            f"response {resolution.response!r} is not permitted for {request.request_id}"
        )
    expected = _timestamp_at(started_at, elapsed_ms)
    actual = _timestamp_at(resolution.resolved_at, 0)
    if actual != expected:
        raise WorkflowError(
            f"resolution for {request.request_id} does not match logical completion time"
        )


def _with_resolution(
    request: ReviewRequest, resolution: ReviewResolution
) -> ReviewRequest:
    return ReviewRequest(
        request_id=request.request_id,
        reason=request.reason,
        analyst_tier=request.analyst_tier,
        permitted_responses=request.permitted_responses,
        requested_at=request.requested_at,
        queue_delay_ms=request.queue_delay_ms,
        active_handling_time_ms=request.active_handling_time_ms,
        evidence_refs=request.evidence_refs,
        resolution=resolution,
    )


def _workflow_status(
    decision: DecisionRecord,
    proposal_ids: tuple[str, ...],
    approval_required: set[str],
    bindings_by_proposal: set[str],
    review_outcomes: list[ReviewOutcome],
) -> str:
    if any(outcome is ReviewOutcome.ESCALATED for outcome in review_outcomes):
        return WorkflowStatus.PENDING_REVIEW
    if any(
        outcome in {ReviewOutcome.REJECTED, ReviewOutcome.EXPIRED}
        for outcome in review_outcomes
    ):
        return WorkflowStatus.TRIAGE_COMPLETE
    if decision.escalated and not review_outcomes:
        return WorkflowStatus.PENDING_REVIEW
    if not proposal_ids:
        return WorkflowStatus.TRIAGE_COMPLETE
    if decision.abstained:
        return WorkflowStatus.TRIAGE_COMPLETE
    if approval_required and not approval_required.issubset(bindings_by_proposal):
        return WorkflowStatus.PENDING_REVIEW
    return WorkflowStatus.READY_FOR_ACTION


def _analyst_tier_order(value: str) -> int:
    return {
        AnalystTier.TIER_1.value: 1,
        AnalystTier.TIER_2.value: 2,
        AnalystTier.TIER_3.value: 3,
    }[value]


def _timestamp_at(value: str, offset_ms: int) -> str:
    _require_timestamp(value, "timestamp")
    _require_nonnegative_integer(offset_ms, "offset_ms")
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()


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
