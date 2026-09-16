"""Execute the deterministic API-only experiment arm."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from decimal import Decimal
from typing import Protocol

from .domain import (
    Case,
    EnrichmentAttempt,
    EvidenceRef,
    ReviewRequest,
    Scenario,
)
from .enrichment import EnrichmentRequest, EnrichmentService, MockEnrichmentProvider
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    PolicyResult,
    ReviewResolver,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
)
from .trace import StageSpan
from .workflow import EnrichmentStep, PolicyContext, WorkflowSpec


class ApiOnlyPolicy(Protocol):
    """Define deterministic planning and evaluation for the API-only arm."""

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return the ordered precomputed enrichment plan."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Evaluate the completed evidence bundle."""


AnalystSimulator = ReviewResolver


class ApiOnlyDecisionComponent:
    """Adapt deterministic enrichment and policy evaluation to the shared runner."""

    def __init__(self, policy: ApiOnlyPolicy) -> None:
        self.policy = policy

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Return the API-only decision before human review is simulated."""
        spec = experiment_input.spec
        if not isinstance(spec, WorkflowSpec):
            raise WorkflowError("API-only component requires a WorkflowSpec value")
        _validate_policy(self.policy)
        provider = MockEnrichmentProvider(
            experiment_input.scenario.enrichment_fixtures,
            fault_schedule=experiment_input.scenario.fault_schedule,
        )
        service = EnrichmentService(
            provider,
            cache_mode=spec.configuration.cache_mode,
            cache_seed=spec.cache_seed,
            cache_latency_ms=spec.cache_latency_ms,
            scenario_fingerprint=spec.scenario_ref.content_hash,
            provider_version=provider.provider_version,
        )

        case = deepcopy(experiment_input.scenario.case)
        steps = _validate_plan(self.policy.plan(case))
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
        policy_result = self.policy.evaluate(context)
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

        enrichment_cost = sum(
            (
                Decimal(str(attempt.cost_usd))
                for attempt in service.history
                if attempt.cost_usd is not None
            ),
            Decimal(0),
        )
        unknown_enrichment_charges = sum(
            1 for attempt in service.history if attempt.cost_usd is None
        )
        return DecisionResult(
            decision=policy_result.decision,
            action_proposals=policy_result.action_proposals,
            review_specs=policy_result.review_specs,
            enrichment_attempts=service.history,
            stage_spans=tuple(stage_spans),
            cost=ExperimentCost(
                enrichment_cost_usd=_decimal_string(enrichment_cost),
                unknown_charge_count=unknown_enrichment_charges,
            ),
            completion_offset_ms=elapsed_ms,
            component_version=spec.policy_version,
        )


def run_api_only(
    spec: WorkflowSpec,
    scenario: Scenario,
    policy: ApiOnlyPolicy,
    analyst: AnalystSimulator,
) -> TriageResult:
    """Run deterministic enrichment, policy evaluation, and analyst review."""
    _validate_workflow_inputs(spec, scenario, policy, analyst)
    return ExperimentRunner().run(
        ExperimentInput(spec=spec, scenario=scenario),
        ApiOnlyDecisionComponent(policy),
        analyst,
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
    _validate_policy(policy)
    if not callable(getattr(analyst, "resolve", None)):
        raise WorkflowError("analyst must implement resolve")


def _validate_policy(policy: ApiOnlyPolicy) -> None:
    if not callable(getattr(policy, "plan", None)) or not callable(
        getattr(policy, "evaluate", None)
    ):
        raise WorkflowError("policy must implement plan and evaluate")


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


def _timestamp_at(value: str, offset_ms: int) -> str:
    from datetime import datetime, timedelta, timezone

    if not isinstance(value, str) or not value.strip():
        raise WorkflowError("timestamp must be an ISO 8601 timestamp")
    if not isinstance(offset_ms, int) or isinstance(offset_ms, bool) or offset_ms < 0:
        raise WorkflowError("offset_ms must be a non-negative integer")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise WorkflowError("timestamp must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise WorkflowError("timestamp must include a timezone")
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()


def _decimal_string(value: object) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"
