"""Execute the deterministic API-only experiment arm."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Protocol

from .domain import (
    ActionProposal,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    ExperimentRun,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    Scenario,
)
from .enrichment import EnrichmentRequest, EnrichmentService, MockEnrichmentProvider
from .errors import WorkflowError
from .reviews import ReviewBinding
from .scenarios import validate_scenario_ref
from .trace import StageSpan
from .workflow import (
    EnrichmentStep,
    PolicyContext,
    PolicyResult,
    WorkflowCost,
    WorkflowResult,
    WorkflowSpec,
    WorkflowStatus,
)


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

def _timestamp_at(value: str, offset_ms: int) -> str:
    _require_timestamp(value, "timestamp")
    _require_nonnegative_integer(offset_ms, "offset_ms")
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()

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
