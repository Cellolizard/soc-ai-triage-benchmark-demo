"""Define arm-neutral experiment contracts and execution."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from enum import Enum
from typing import Protocol

from .action_gates import evaluate_action_gates
from .approval_simulation import ApprovalSimulationTrace
from .decision_contracts import DecisionContract, DecisionContractError
from .decision_call_records import DecisionCallRecord, copy_decision_costs
from .domain import (
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    AnalystTier,
    ArtifactRef,
    CacheMode,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    ExperimentRun,
    Judgment,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    RunConfiguration,
    Scenario,
)
from .errors import WorkflowError
from .failures import RunFailure
from .investigation import (
    HumanTaskIntent,
    InvestigationConfig,
    InvestigationTrace,
    ResumableDecisionComponent,
)
from .models import ModelRequest, ModelResponse, ModelResponseStatus, ToolCall
from .reviews import ReviewBinding
from .scenarios import validate_scenario_ref
from .sops import ResolvedSopBundle
from .trace import StageSpan
from .typesafe import TypeSafeRequest, TypeSafeResponse


class TriageStatus(str, Enum):
    """Names the terminal state of a triage result."""

    TRIAGE_COMPLETE = "triage_complete"
    PENDING_REVIEW = "pending_review"
    READY_FOR_ACTION = "ready_for_action"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ExperimentCost:
    """Stores known experiment costs as exact decimal strings."""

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

    @property
    def unknown_enrichment_charge_count(self) -> int:
        """Return the unknown-charge count for legacy API-only callers."""
        return self.unknown_charge_count


@dataclass(frozen=True, slots=True)
class AnalystRate:
    """Define the loaded annual cost and workable hours for one tier."""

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
    """Calculate analyst labor cost from explicit tier rates."""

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
class ReviewStep:
    """Define one analyst tier in an escalation path."""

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
    """Define an analyst review and its escalation path."""

    review_id: str
    reason: str
    permitted_responses: tuple[str, ...]
    steps: tuple[ReviewStep, ...]
    proposal_ids: tuple[str, ...] = ()
    requirement_refs: tuple[ArtifactRef, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    assessment_question_id: str | None = None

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
        for evidence_ref in self.evidence_refs:
            if not isinstance(evidence_ref, EvidenceRef):
                raise WorkflowError("evidence_refs must contain EvidenceRef values")
        if len(set(self.evidence_refs)) != len(self.evidence_refs):
            raise WorkflowError("evidence_refs must not contain duplicates")
        if self.assessment_question_id is not None:
            _require_identifier(self.assessment_question_id, "assessment_question_id")


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """Contain a decision, proposed actions, and review specifications."""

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
        required_approvals = {
            proposal.proposal_id for proposal in self.action_proposals if proposal.requires_approval
        }
        reviewed_proposals = {
            proposal_id for review in self.review_specs for proposal_id in review.proposal_ids
        }
        if not required_approvals.issubset(reviewed_proposals):
            raise WorkflowError("every approval-required proposal must have a review specification")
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
class ExperimentSpec:
    """Pin the shared inputs and versions for one experiment run.

    Nonempty review_timing replaces queue and handling durations by tier without
    changing review requirements or escalation paths. An empty tuple preserves
    the durations supplied by each decision component.
    """

    run_id: str
    scenario_ref: ArtifactRef
    sop_bundle_ref: ArtifactRef
    configuration_ref: ArtifactRef
    configuration: RunConfiguration
    workflow_version: str
    policy_version: str
    started_at: str
    analyst_cost_model: AnalystCostModel
    cache_latency_ms: int = 0
    cache_seed: tuple[EnrichmentAttempt, ...] = ()
    review_timing: tuple[ReviewStep, ...] = field(default=(), kw_only=True)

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
        if self.configuration_ref.artifact_id != self.configuration.configuration_id:
            raise WorkflowError("configuration_ref must identify configuration")
        if not isinstance(self.analyst_cost_model, AnalystCostModel):
            raise WorkflowError("analyst_cost_model must be an AnalystCostModel value")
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
        try:
            timings = tuple(self.review_timing)
        except TypeError as error:
            raise WorkflowError("review_timing must be iterable") from error
        if any(not isinstance(step, ReviewStep) for step in timings):
            raise WorkflowError("review_timing must contain ReviewStep values")
        if timings and (
            len(timings) != len(AnalystTier)
            or {step.tier for step in timings} != set(AnalystTier)
        ):
            raise WorkflowError("review_timing must define every analyst tier exactly once")
        object.__setattr__(self, "review_timing", timings)


@dataclass(frozen=True, slots=True)
class ExperimentInput:
    """Provide common scenario and policy context to a decision component."""

    spec: ExperimentSpec
    scenario: Scenario
    sop_bundle: ResolvedSopBundle | None = None
    decision_contract: DecisionContract | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ExperimentSpec):
            raise WorkflowError("spec must be an ExperimentSpec value")
        if not isinstance(self.scenario, Scenario):
            raise WorkflowError("scenario must be a Scenario value")
        if self.decision_contract is not None:
            if not isinstance(self.decision_contract, DecisionContract):
                raise WorkflowError("decision_contract must be a DecisionContract value")
            object.__setattr__(self, "decision_contract", deepcopy(self.decision_contract))
        validate_scenario_ref(self.scenario, self.spec.scenario_ref)
        if self.scenario.sop_bundle_ref != self.spec.sop_bundle_ref:
            raise WorkflowError("sop_bundle_ref does not match the scenario")
        if self.sop_bundle is not None:
            if not isinstance(self.sop_bundle, ResolvedSopBundle):
                raise WorkflowError("sop_bundle must be a ResolvedSopBundle value")
            bundle = self.sop_bundle.bundle
            expected = self.spec.sop_bundle_ref
            actual = ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash)
            if actual != expected:
                raise WorkflowError("sop_bundle does not match sop_bundle_ref")


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Contain one turn's result, failure, or pending evidence request.

    MCP requests must match the latest model response and cannot be combined with
    a decision, action proposal, review, human task, or failure.
    """

    decision: DecisionRecord | None
    action_proposals: tuple[ActionProposal, ...] = ()
    review_specs: tuple[ReviewSpec, ...] = ()
    enrichment_attempts: tuple[EnrichmentAttempt, ...] = ()
    stage_spans: tuple[StageSpan, ...] = ()
    model_requests: tuple[ModelRequest, ...] = ()
    model_responses: tuple[ModelResponse, ...] = ()
    typesafe_requests: tuple[TypeSafeRequest, ...] = ()
    typesafe_responses: tuple[TypeSafeResponse, ...] = ()
    decision_calls: tuple[DecisionCallRecord, ...] = field(default=(), kw_only=True)
    cost: ExperimentCost = field(default_factory=ExperimentCost)
    completion_offset_ms: int = 0
    component_version: str = "unversioned-component"
    failure: RunFailure | None = None
    human_task: HumanTaskIntent | None = field(default=None, kw_only=True)
    mcp_tool_calls: tuple[ToolCall, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.mcp_tool_calls:
            if any(not isinstance(call, ToolCall) for call in self.mcp_tool_calls):
                raise WorkflowError("mcp_tool_calls must contain ToolCall values")
            if self.human_task is not None:
                raise WorkflowError("a decision turn cannot request two evidence sources")
            if (
                self.decision is not None or self.action_proposals or self.review_specs
                or self.failure is not None
            ):
                raise WorkflowError(
                    "pending MCP calls cannot include decisions, actions, reviews, or failures"
                )
            latest_response = self.model_responses[-1] if self.model_responses else None
            if (
                not isinstance(latest_response, ModelResponse)
                or latest_response.status is not ModelResponseStatus.REQUIRES_ACTION
                or latest_response.tool_calls != self.mcp_tool_calls
            ):
                raise WorkflowError(
                    "pending MCP calls must match the latest model response"
                )
            tool_call_ids = tuple(call.call_id for call in self.mcp_tool_calls)
            if len(set(tool_call_ids)) != len(tool_call_ids):
                raise WorkflowError("MCP tool call IDs must be unique")
        elif self.human_task is not None:
            if not isinstance(self.human_task, HumanTaskIntent):
                raise WorkflowError("human_task must be a HumanTaskIntent value")
            if (
                self.decision is not None or self.action_proposals or self.review_specs
                or self.failure is not None
            ):
                raise WorkflowError("pending evidence cannot include decisions, actions, or reviews")
        elif self.failure is not None:
            if not isinstance(self.failure, RunFailure):
                raise WorkflowError("failure must be a RunFailure value")
            if self.decision is not None or self.action_proposals or self.review_specs:
                raise WorkflowError("failed decisions must not dispatch actions or reviews")
        elif not isinstance(self.decision, DecisionRecord):
            raise WorkflowError("decision must be a DecisionRecord value")
        for proposal in self.action_proposals:
            if not isinstance(proposal, ActionProposal):
                raise WorkflowError("action_proposals must contain ActionProposal values")
        proposal_ids = tuple(proposal.proposal_id for proposal in self.action_proposals)
        if len(set(proposal_ids)) != len(proposal_ids):
            raise WorkflowError("action proposals must have unique IDs")
        if self.decision is not None and set(proposal_ids) != set(
            self.decision.proposed_action_ids
        ):
            raise WorkflowError("decision and action proposal IDs must match")
        for review in self.review_specs:
            if not isinstance(review, ReviewSpec):
                raise WorkflowError("review_specs must contain ReviewSpec values")
            if not set(review.proposal_ids).issubset(set(proposal_ids)):
                raise WorkflowError("review references an unknown proposal")
        review_ids = tuple(review.review_id for review in self.review_specs)
        if len(review_ids) != len(set(review_ids)):
            raise WorkflowError("review specifications must have unique IDs")
        if not isinstance(self.cost, ExperimentCost):
            raise WorkflowError("cost must be an ExperimentCost value")
        _require_nonnegative_integer(self.completion_offset_ms, "completion_offset_ms")
        _require_identifier(self.component_version, "component_version")
        for attempt in self.enrichment_attempts:
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError(
                    "enrichment_attempts must contain EnrichmentAttempt values"
                )
        for request in self.model_requests:
            if not isinstance(request, ModelRequest):
                raise WorkflowError("model_requests must contain ModelRequest values")
        for response in self.model_responses:
            if not isinstance(response, ModelResponse):
                raise WorkflowError("model_responses must contain ModelResponse values")
        if not isinstance(self.decision_calls, tuple) or any(
            not isinstance(call, DecisionCallRecord) for call in self.decision_calls
        ):
            raise WorkflowError("decision_calls must be a tuple of DecisionCallRecord values")
        for request in self.typesafe_requests:
            if not isinstance(request, TypeSafeRequest):
                raise WorkflowError(
                    "typesafe_requests must contain TypeSafeRequest values"
                )
        for response in self.typesafe_responses:
            if not isinstance(response, TypeSafeResponse):
                raise WorkflowError(
                    "typesafe_responses must contain TypeSafeResponse values"
                )
        for span in self.stage_spans:
            if not isinstance(span, StageSpan):
                raise WorkflowError("stage_spans must contain StageSpan values")
        stage_ids = tuple(span.stage_id for span in self.stage_spans)
        if len(stage_ids) != len(set(stage_ids)):
            raise WorkflowError("stage spans must have unique IDs")
        if self.failure is not None and self.failure.stage_id not in stage_ids:
            raise WorkflowError("failure must reference a recorded stage")
        if any(span.end_offset_ms > self.completion_offset_ms for span in self.stage_spans):
            raise WorkflowError("completion_offset_ms must include every stage span")


class DecisionComponent(Protocol):
    """Define the decision boundary for an experiment arm."""

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Return a normalized decision for the supplied experiment input."""


@dataclass(frozen=True, slots=True)
class DecisionPostprocessingResult:
    """Contain a transformed decision and its action and review records."""

    decision: DecisionRecord
    action_proposals: tuple[ActionProposal, ...]
    review_specs: tuple[ReviewSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.decision, DecisionRecord):
            raise WorkflowError("decision must be a DecisionRecord value")
        if not isinstance(self.action_proposals, tuple):
            raise WorkflowError("action_proposals must be a tuple")
        if any(not isinstance(item, ActionProposal) for item in self.action_proposals):
            raise WorkflowError("action_proposals must contain ActionProposal values")
        proposal_ids = tuple(item.proposal_id for item in self.action_proposals)
        if len(set(proposal_ids)) != len(proposal_ids):
            raise WorkflowError("action proposals must have unique IDs")
        if set(proposal_ids) != set(self.decision.proposed_action_ids):
            raise WorkflowError("decision and action proposal IDs must match")
        if not isinstance(self.review_specs, tuple):
            raise WorkflowError("review_specs must be a tuple")
        if any(not isinstance(item, ReviewSpec) for item in self.review_specs):
            raise WorkflowError("review_specs must contain ReviewSpec values")
        review_ids = tuple(item.review_id for item in self.review_specs)
        if len(set(review_ids)) != len(review_ids):
            raise WorkflowError("review specifications must have unique IDs")
        for review in self.review_specs:
            if not set(review.proposal_ids).issubset(set(proposal_ids)):
                raise WorkflowError("review references an unknown proposal")


class DecisionPostProcessor(Protocol):
    """Define a deterministic and repeatable transformation after an arm decision.

    The runner may call a postprocessor again after a human assessment changes
    the decision. Implementations should use stable proposal IDs and avoid
    external side effects so reprocessing replaces rather than duplicates output.
    """

    version: str

    def process(
        self,
        decision: DecisionRecord,
        action_proposals: tuple[ActionProposal, ...],
        review_specs: tuple[ReviewSpec, ...],
        case: Case,
        enrichment_attempts: tuple[EnrichmentAttempt, ...],
    ) -> DecisionPostprocessingResult:
        """Transform an arm result before shared validation and action gates.

        The runner can call this method again with a revised decision after an
        analyst completes an assessment.

        Args:
            decision: Decision record returned by the experiment arm.
            action_proposals: Proposals returned by the experiment arm.
            review_specs: Reviews associated with those proposals.
            case: Evidence context used for the decision.
            enrichment_attempts: Evidence acquired during the experiment.

        Returns:
            The transformed decision, proposals, and review specifications.
        """


class ReviewResolver(Protocol):
    """Define the human-review simulation boundary."""

    def resolve(self, request: ReviewRequest) -> ReviewResolution:
        """Resolve one simulated analyst review request."""


@dataclass(frozen=True, slots=True)
class ScriptedResolution:
    """Define the response returned for one scripted review request."""

    outcome: ReviewOutcome
    response: str

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, ReviewOutcome):
            raise WorkflowError("outcome must be a ReviewOutcome value")
        _require_text(self.response, "response")


@dataclass(slots=True)
class ScriptedAnalyst:
    """Resolve review requests from an explicit response script."""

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
class TriageResult:
    """Contain one completed or failed triage result."""

    experiment_run: ExperimentRun
    stage_spans: tuple[StageSpan, ...]
    review_bindings: tuple[ReviewBinding, ...]
    cost: ExperimentCost
    status: str
    workflow_version: str
    policy_version: str
    analyst_version: str
    model_requests: tuple[ModelRequest, ...] = ()
    model_responses: tuple[ModelResponse, ...] = ()
    typesafe_requests: tuple[TypeSafeRequest, ...] = ()
    typesafe_responses: tuple[TypeSafeResponse, ...] = ()
    decision_calls: tuple[DecisionCallRecord, ...] = field(default=(), kw_only=True)
    failure: RunFailure | None = None
    investigation: InvestigationTrace | None = field(default=None, kw_only=True)
    approval_simulation: ApprovalSimulationTrace | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.investigation is not None and not isinstance(
            self.investigation, InvestigationTrace
        ):
            raise WorkflowError("investigation must be an InvestigationTrace value")
        if self.approval_simulation is not None and not isinstance(
            self.approval_simulation, ApprovalSimulationTrace
        ):
            raise WorkflowError("approval_simulation must be an ApprovalSimulationTrace value")
        if not isinstance(self.experiment_run, ExperimentRun):
            raise WorkflowError("experiment_run must be an ExperimentRun value")
        if self.status not in {status.value for status in TriageStatus}:
            raise WorkflowError("status is not a supported triage status")
        if (self.status == TriageStatus.FAILED.value) != (self.failure is not None):
            raise WorkflowError("failed status requires a failure record")
        if self.failure is not None and not isinstance(self.failure, RunFailure):
            raise WorkflowError("failure must be a RunFailure value")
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
        if self.failure is not None:
            if self.failure.stage_id not in span_ids:
                raise WorkflowError("failure must reference a recorded stage")
            if self.experiment_run.terminal_outcome != TriageStatus.FAILED.value:
                raise WorkflowError("failed triage requires a failed experiment run")
        for binding in self.review_bindings:
            if not isinstance(binding, ReviewBinding):
                raise WorkflowError("review_bindings must contain ReviewBinding values")
        binding_ids = tuple(binding.request_id for binding in self.review_bindings)
        if len(set(binding_ids)) != len(binding_ids):
            raise WorkflowError("review bindings must have unique request IDs")
        for request in self.model_requests:
            if not isinstance(request, ModelRequest):
                raise WorkflowError("model_requests must contain ModelRequest values")
        for response in self.model_responses:
            if not isinstance(response, ModelResponse):
                raise WorkflowError("model_responses must contain ModelResponse values")
        if not isinstance(self.decision_calls, tuple) or any(
            not isinstance(call, DecisionCallRecord) for call in self.decision_calls
        ):
            raise WorkflowError("decision_calls must be a tuple of DecisionCallRecord values")
        for request in self.typesafe_requests:
            if not isinstance(request, TypeSafeRequest):
                raise WorkflowError(
                    "typesafe_requests must contain TypeSafeRequest values"
                )
        for response in self.typesafe_responses:
            if not isinstance(response, TypeSafeResponse):
                raise WorkflowError(
                    "typesafe_responses must contain TypeSafeResponse values"
                )
        if not isinstance(self.cost, ExperimentCost):
            raise WorkflowError("cost must be an ExperimentCost value")


@dataclass(slots=True)
class ExperimentRunner:
    """Run decisions, optional evidence acquisition, and shared human review."""

    decision_postprocessors: tuple[DecisionPostProcessor, ...] = ()

    def __post_init__(self) -> None:
        try:
            postprocessors = tuple(self.decision_postprocessors)
        except TypeError as error:
            raise WorkflowError("decision_postprocessors must be iterable") from error
        for item in postprocessors:
            version = getattr(item, "version", None)
            if not isinstance(version, str) or not version.strip():
                raise WorkflowError("each decision postprocessor must declare a version")
            if not callable(getattr(item, "process", None)):
                raise WorkflowError("each decision postprocessor must implement process")
        self.decision_postprocessors = postprocessors

    def run(
        self,
        experiment_input: ExperimentInput,
        component: DecisionComponent | ResumableDecisionComponent,
        analyst: ReviewResolver,
        *,
        investigation: InvestigationConfig | None = None,
    ) -> TriageResult:
        """Run one decision component through the common triage lifecycle."""
        if not isinstance(experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        if not callable(getattr(analyst, "resolve", None)):
            raise WorkflowError("analyst must implement resolve")
        declared_postprocessors = experiment_input.spec.configuration.settings.get(
            "decision_postprocessors", (),
        )
        expected_postprocessors = tuple(
            item.version for item in self.decision_postprocessors
        )
        if not isinstance(declared_postprocessors, (tuple, list)) or tuple(
            declared_postprocessors
        ) != expected_postprocessors:
            raise WorkflowError(
                "configuration decision_postprocessors must match the configured postprocessors"
            )
        investigation_trace = None
        decision_case = experiment_input.scenario.case
        if investigation is not None:
            from .investigation_runner import run_investigation

            decision_result, decision_case, investigation_trace = run_investigation(
                experiment_input, component, investigation,
            )
        else:
            if not callable(getattr(component, "decide", None)):
                raise WorkflowError("component must implement decide")
            decision_result = component.decide(experiment_input)
        if not isinstance(decision_result, DecisionResult):
            raise WorkflowError("component.decide must return a DecisionResult value")
        if decision_result.human_task is not None:
            raise WorkflowError("human tasks require a configured resumable investigation")
        if decision_result.decision is not None and decision_result.failure is None:
            decision_result = _process_decision_postprocessors(
                decision_result,
                self.decision_postprocessors,
                decision_case,
                stage_prefix="decision-postprocess",
            )
        contract = experiment_input.decision_contract
        if contract is not None and decision_result.failure is None:
            span = StageSpan(
                "decision-contract-validation", "decision_validation",
                decision_result.completion_offset_ms, 0,
            )
            decision_result = replace(
                decision_result, stage_spans=decision_result.stage_spans + (span,)
            )
            try:
                contract.validate(
                    decision_result.decision, decision_case,
                    decision_result.enrichment_attempts, decision_result.action_proposals,
                )
            except DecisionContractError as error:
                decision_result = replace(
                    decision_result, decision=None, action_proposals=(), review_specs=(),
                    failure=RunFailure(span.stage_id, "invalid_decision", type(error).__name__),
                )

        action_gate_decisions: tuple[ActionGateDecision, ...] = ()
        if decision_result.decision is not None and decision_result.failure is None:
            if decision_result.action_proposals:
                evaluated_at = _timestamp_at(
                    experiment_input.spec.started_at,
                    decision_result.completion_offset_ms,
                )
                action_gate_decisions = evaluate_action_gates(
                    decision_result.action_proposals,
                    decision_result.decision,
                    decision_case,
                    decision_result.enrichment_attempts,
                    experiment_input.sop_bundle,
                    evaluated_at,
                )
            if action_gate_decisions:
                blocked_ids = {
                    gate.proposal.proposal_id
                    for gate in action_gate_decisions
                    if gate.outcome is ActionGateOutcome.BLOCKED
                }
                remaining_proposals = tuple(
                    proposal for proposal in decision_result.action_proposals
                    if proposal.proposal_id not in blocked_ids
                )
                remaining_reviews = []
                for review in decision_result.review_specs:
                    proposal_ids = tuple(
                        proposal_id for proposal_id in review.proposal_ids
                        if proposal_id not in blocked_ids
                    )
                    if review.proposal_ids and not proposal_ids:
                        continue
                    remaining_reviews.append(replace(review, proposal_ids=proposal_ids))
                decision = replace(
                    decision_result.decision,
                    proposed_action_ids=tuple(
                        proposal.proposal_id for proposal in remaining_proposals
                    ),
                    escalated=decision_result.decision.escalated or bool(blocked_ids),
                )
                decision_result = replace(
                    decision_result,
                    decision=decision,
                    action_proposals=remaining_proposals,
                    review_specs=tuple(remaining_reviews),
                    stage_spans=decision_result.stage_spans + (StageSpan(
                        "shared-action-gate-dispatch",
                        "action_gate",
                        decision_result.completion_offset_ms,
                        0,
                        tuple(gate.gate_id for gate in action_gate_decisions),
                    ),),
                )

        already_gated_proposal_ids = {
            item.proposal.proposal_id for item in action_gate_decisions
        }
        blocked_before_review = {
            item.proposal.proposal_id for item in action_gate_decisions
            if item.outcome is ActionGateOutcome.BLOCKED
        }
        review_requests: list[ReviewRequest] = []
        review_bindings: list[ReviewBinding] = []
        stage_spans = list(decision_result.stage_spans)
        analyst_cost = Decimal(0)
        review_terminal_outcomes: list[ReviewOutcome] = []
        completed_assessments: list[tuple[ReviewRequest, ReviewResolution]] = []
        elapsed_ms = decision_result.completion_offset_ms
        review_timing = {step.tier: step for step in experiment_input.spec.review_timing}
        for review in decision_result.review_specs:
            terminal_outcome: ReviewOutcome | None = None
            for step_index, review_step in enumerate(review.steps):
                review_step = review_timing.get(review_step.tier, review_step)
                request_id = f"{review.review_id}-{review_step.tier.value}"
                request = ReviewRequest(
                    request_id=request_id,
                    reason=review.reason,
                    analyst_tier=review_step.tier,
                    permitted_responses=review.permitted_responses,
                    requested_at=_timestamp_at(
                        experiment_input.spec.started_at,
                        elapsed_ms,
                    ),
                    queue_delay_ms=review_step.queue_delay_ms,
                    active_handling_time_ms=review_step.active_handling_time_ms,
                    evidence_refs=(
                        review.evidence_refs or decision_result.decision.evidence_refs
                    ),
                    assessment_question_id=review.assessment_question_id,
                )
                stage_spans.append(
                    StageSpan(
                        stage_id=f"{request_id}-queue",
                        kind="human_queue",
                        start_offset_ms=elapsed_ms,
                        duration_ms=request.queue_delay_ms,
                        record_ids=(request.request_id,),
                    )
                )
                elapsed_ms += request.queue_delay_ms
                stage_spans.append(
                    StageSpan(
                        stage_id=f"{request_id}-handling",
                        kind="human_handling",
                        start_offset_ms=elapsed_ms,
                        duration_ms=request.active_handling_time_ms,
                        record_ids=(request.request_id,),
                    )
                )
                elapsed_ms += request.active_handling_time_ms
                resolution = analyst.resolve(request)
                _validate_resolution(
                    request,
                    resolution,
                    experiment_input.spec.started_at,
                    elapsed_ms,
                )
                request = _with_resolution(request, resolution)
                review_requests.append(request)
                if request.assessment_question_id is not None:
                    if resolution.outcome is not ReviewOutcome.ESCALATED:
                        if resolution.outcome is not ReviewOutcome.COMPLETED:
                            raise WorkflowError(
                                "assessment reviews must record a completed finding, not approval"
                            )
                        completed_assessments.append((request, resolution))
                review_bindings.append(
                    ReviewBinding(
                        request_id=request.request_id,
                        proposal_ids=review.proposal_ids,
                        requirement_refs=review.requirement_refs,
                        chain_id=review.review_id,
                        sequence_index=step_index,
                    )
                )
                with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
                    analyst_cost += experiment_input.spec.analyst_cost_model.cost_for(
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

        if completed_assessments:
            if contract is None:
                raise WorkflowError(
                    "human assessment responses require a decision contract"
                )
            decision = _apply_human_assessments(
                decision_result.decision,
                tuple(completed_assessments),
                contract,
                getattr(analyst, "version", "unversioned-analyst"),
            )
            contract.validate(
                decision, decision_case, decision_result.enrichment_attempts,
                decision_result.action_proposals,
            )
            previous_span_count = len(decision_result.stage_spans)
            decision_result = replace(
                decision_result,
                decision=decision,
                completion_offset_ms=elapsed_ms,
            )
            decision_result = _process_decision_postprocessors(
                decision_result,
                self.decision_postprocessors,
                decision_case,
                stage_prefix="decision-post-review",
            )
            stage_spans.extend(decision_result.stage_spans[previous_span_count:])
            contract.validate(
                decision_result.decision, decision_case,
                decision_result.enrichment_attempts,
                decision_result.action_proposals,
            )
            if blocked_before_review:
                decision_result = replace(
                    decision_result,
                    action_proposals=tuple(
                        item for item in decision_result.action_proposals
                        if item.proposal_id not in blocked_before_review
                    ),
                    decision=replace(
                        decision_result.decision,
                        proposed_action_ids=tuple(
                            item.proposal_id for item in decision_result.action_proposals
                            if item.proposal_id not in blocked_before_review
                        ),
                    ),
                )
            newly_proposed = tuple(
                proposal for proposal in decision_result.action_proposals
                if proposal.proposal_id not in already_gated_proposal_ids
            )
            if newly_proposed:
                new_gate_decisions = evaluate_action_gates(
                    newly_proposed,
                    decision_result.decision,
                    decision_case,
                    decision_result.enrichment_attempts,
                    experiment_input.sop_bundle,
                    _timestamp_at(experiment_input.spec.started_at, elapsed_ms),
                )
                action_gate_decisions += new_gate_decisions
                if new_gate_decisions:
                    blocked_ids = {
                        item.proposal.proposal_id for item in new_gate_decisions
                        if item.outcome is ActionGateOutcome.BLOCKED
                    }
                    if blocked_ids:
                        decision_result = replace(
                            decision_result,
                            action_proposals=tuple(
                                item for item in decision_result.action_proposals
                                if item.proposal_id not in blocked_ids
                            ),
                            decision=replace(
                                decision_result.decision,
                                proposed_action_ids=tuple(
                                    item.proposal_id
                                    for item in decision_result.action_proposals
                                    if item.proposal_id not in blocked_ids
                                ),
                                escalated=True,
                            ),
                        )
                    stage_spans.append(StageSpan(
                        "decision-post-review-action-gate-dispatch",
                        "action_gate",
                        elapsed_ms,
                        0,
                        tuple(item.gate_id for item in new_gate_decisions),
                    ))

        proposal_ids = tuple(
            proposal.proposal_id for proposal in decision_result.action_proposals
        )
        bindings_by_proposal = {
            proposal_id
            for binding in review_bindings
            for proposal_id in binding.proposal_ids
        }
        requests_by_id = {request.request_id: request for request in review_requests}
        approved_bindings_by_proposal = {
            proposal_id
            for binding in review_bindings
            if requests_by_id[binding.request_id].resolution is not None
            and requests_by_id[binding.request_id].resolution.outcome is ReviewOutcome.APPROVED
            for proposal_id in binding.proposal_ids
        }
        approval_required = {
            proposal.proposal_id
            for proposal in decision_result.action_proposals
            if proposal.requires_approval
        }
        if not approval_required.issubset(bindings_by_proposal):
            raise WorkflowError("every approval-required proposal must have a review binding")
        status = TriageStatus.FAILED.value if decision_result.failure else _triage_status(
            decision_result.decision,
            proposal_ids,
            approval_required,
            approved_bindings_by_proposal,
            review_terminal_outcomes,
            gate_blocked=any(
                item.outcome is ActionGateOutcome.BLOCKED for item in action_gate_decisions
            ),
        )
        ended_at = _timestamp_at(experiment_input.spec.started_at, elapsed_ms)
        experiment_run = ExperimentRun(
            run_id=experiment_input.spec.run_id,
            scenario_ref=experiment_input.spec.scenario_ref,
            sop_bundle_ref=experiment_input.spec.sop_bundle_ref,
            configuration_ref=experiment_input.spec.configuration_ref,
            arm=experiment_input.spec.configuration.arm,
            mode=experiment_input.spec.configuration.mode,
            cache_mode=experiment_input.spec.configuration.cache_mode,
            seed=experiment_input.spec.configuration.seed,
            started_at=experiment_input.spec.started_at,
            decisions=(decision_result.decision,) if decision_result.decision is not None else (),
            enrichment_attempts=decision_result.enrichment_attempts,
            action_proposals=decision_result.action_proposals,
            review_requests=tuple(review_requests),
            ended_at=ended_at,
            terminal_outcome=status,
            action_gate_decisions=action_gate_decisions,
        )
        with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
            cost = replace(
                decision_result.cost,
                analyst_cost_usd=_decimal_string(
                    Decimal(decision_result.cost.analyst_cost_usd) + analyst_cost
                ),
            )
        return TriageResult(
            experiment_run=experiment_run,
            stage_spans=tuple(stage_spans),
            review_bindings=tuple(review_bindings),
            model_requests=decision_result.model_requests,
            model_responses=decision_result.model_responses,
            typesafe_requests=decision_result.typesafe_requests,
            typesafe_responses=decision_result.typesafe_responses,
            decision_calls=decision_result.decision_calls,
            cost=cost,
            status=status,
            workflow_version=experiment_input.spec.workflow_version,
            policy_version=experiment_input.spec.policy_version,
            analyst_version=getattr(analyst, "version", "unversioned-analyst"),
            failure=decision_result.failure,
            investigation=investigation_trace,
        )


def _process_decision_postprocessors(
    result: DecisionResult,
    postprocessors: tuple[DecisionPostProcessor, ...],
    case: Case,
    *,
    stage_prefix: str,
) -> DecisionResult:
    """Apply configured postprocessors and record their decision stages."""
    for index, postprocessor in enumerate(postprocessors, start=1):
        transformed = postprocessor.process(
            result.decision,
            result.action_proposals,
            result.review_specs,
            case,
            result.enrichment_attempts,
        )
        if not isinstance(transformed, DecisionPostprocessingResult):
            raise WorkflowError(
                "decision postprocessors must return DecisionPostprocessingResult"
            )
        processor_version = postprocessor.version
        _require_identifier(processor_version, "decision postprocessor version")
        result = replace(
            result,
            decision=transformed.decision,
            action_proposals=transformed.action_proposals,
            review_specs=transformed.review_specs,
            stage_spans=result.stage_spans + (StageSpan(
                f"{stage_prefix}-{index}-{processor_version}",
                "decision_postprocessing",
                result.completion_offset_ms,
                0,
                (
                    transformed.decision.decision_id,
                    *(item.proposal_id for item in transformed.action_proposals),
                ),
            ),),
        )
    return result


def _apply_human_assessments(
    decision: DecisionRecord,
    assessments: tuple[tuple[ReviewRequest, ReviewResolution], ...],
    contract: DecisionContract,
    analyst_version: str,
) -> DecisionRecord:
    """Replace reviewed questions with cited, time-stamped analyst judgments."""
    judgments_by_question = {item.question_id: item for item in decision.judgments}
    question_by_id = {item.question_id: item for item in contract.questions}
    assessed_questions = set()
    for request, resolution in assessments:
        question_id = request.assessment_question_id
        if question_id is None or question_id in assessed_questions:
            raise WorkflowError("an assessment question must be resolved at most once")
        question = question_by_id.get(question_id)
        if question is None or resolution.response not in question.choices:
            raise WorkflowError("assessment response is not permitted by its decision contract")
        assessed_questions.add(question_id)
        judgments_by_question[question_id] = Judgment(
            judgment_id=f"{request.request_id}-assessment",
            question_id=question_id,
            value=resolution.response,
            component=f"human-review:{analyst_version}",
            created_at=resolution.resolved_at,
            evidence_refs=request.evidence_refs,
        )

    judgments = tuple(
        judgments_by_question[item.question_id] for item in contract.questions
    )
    questions = {item.question_id: item for item in contract.questions}
    unresolved = any(
        item.value in {questions[item.question_id].uncertain_value, "suspected"}
        or any(finding.value == "unknown" for finding in item.event_findings)
        for item in judgments
    )
    evidence_refs = tuple(dict.fromkeys((
        *decision.evidence_refs,
        *(reference for item in judgments for reference in item.evidence_refs),
    )))
    return replace(
        decision,
        created_at=assessments[-1][1].resolved_at,
        judgments=judgments,
        evidence_refs=evidence_refs,
        abstained=unresolved,
        escalated=unresolved,
    )


def _triage_status(
    decision: DecisionRecord,
    proposal_ids: tuple[str, ...],
    approval_required: set[str],
    approved_bindings_by_proposal: set[str],
    review_outcomes: list[ReviewOutcome],
    *,
    gate_blocked: bool = False,
) -> str:
    if gate_blocked:
        return TriageStatus.PENDING_REVIEW.value
    if any(
        outcome in {ReviewOutcome.ESCALATED, ReviewOutcome.EXPIRED}
        for outcome in review_outcomes
    ):
        return TriageStatus.PENDING_REVIEW.value
    if any(outcome is ReviewOutcome.REJECTED for outcome in review_outcomes):
        return TriageStatus.TRIAGE_COMPLETE.value
    if decision.escalated and (
        not review_outcomes or ReviewOutcome.COMPLETED in review_outcomes
    ):
        return TriageStatus.PENDING_REVIEW.value
    if not proposal_ids or decision.abstained:
        return TriageStatus.TRIAGE_COMPLETE.value
    if approval_required and not approval_required.issubset(
        approved_bindings_by_proposal
    ):
        return TriageStatus.PENDING_REVIEW.value
    return TriageStatus.READY_FOR_ACTION.value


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
        assessment_question_id=request.assessment_question_id,
        resolution=resolution,
    )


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
    if parsed < 0:
        raise WorkflowError(f"{name} must not be negative")
    return parsed


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _analyst_tier_order(value: str) -> int:
    return {
        AnalystTier.TIER_1.value: 1,
        AnalystTier.TIER_2.value: 2,
        AnalystTier.TIER_3.value: 3,
    }[value]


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
