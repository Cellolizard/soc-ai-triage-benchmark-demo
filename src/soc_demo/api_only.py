"""Execute the deterministic API-only experiment arm."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import Protocol

from .domain import (
    Case,
    EvidenceRef,
    Scenario,
)
from .enrichment_plan import EnrichmentStep, run_precomputed_enrichment
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    PolicyResult,
    ReviewResolver,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
)
from .trace import StageSpan
from .workflow import PolicyContext, WorkflowSpec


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
        case = deepcopy(experiment_input.scenario.case)
        steps = _validate_plan(self.policy.plan(case))
        enrichment = run_precomputed_enrichment(experiment_input, steps)
        stage_spans = list(enrichment.stage_spans)
        elapsed_ms = enrichment.completion_offset_ms

        context = PolicyContext(case, enrichment.evidence_by_step)
        policy_result = self.policy.evaluate(context)
        _validate_policy_evidence(policy_result, case, enrichment.attempts)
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

        return DecisionResult(
            decision=policy_result.decision,
            action_proposals=policy_result.action_proposals,
            review_specs=policy_result.review_specs,
            enrichment_attempts=enrichment.attempts,
            stage_spans=tuple(stage_spans),
            cost=enrichment.cost,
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
