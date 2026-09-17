"""Execute the deterministic API-only experiment arm."""

from __future__ import annotations

from copy import deepcopy
from typing import Protocol

from .api_contracts import (
    PolicyContext,
    WorkflowSpec,
    validate_policy_evidence,
)
from .domain import (
    Case,
    Scenario,
)
from .enrichment_plan import (
    EnrichmentStep,
    InvestigationLayer,
    run_precomputed_enrichment,
    validate_enrichment_plan,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    PolicyResult,
    ReviewResolver,
    TriageResult,
    _timestamp_at,
)
from .trace import StageSpan


class ApiOnlyPolicy(Protocol):
    """Define deterministic planning and evaluation for the API-only arm."""

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return the ordered precomputed enrichment plan."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Evaluate the completed evidence bundle."""


AnalystSimulator = ReviewResolver


class ApiOnlyDecisionComponent:
    """Adapt deterministic enrichment and policy evaluation to the shared runner."""

    def __init__(
        self,
        policy: ApiOnlyPolicy,
        *,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
    ) -> None:
        self.policy = policy
        self.investigation_layers = validate_investigation_layers(investigation_layers)

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Return the API-only decision before human review is simulated."""
        spec = experiment_input.spec
        if not isinstance(spec, WorkflowSpec):
            raise WorkflowError("API-only component requires a WorkflowSpec value")
        _validate_policy(self.policy)
        case = deepcopy(experiment_input.scenario.case)
        steps = validate_enrichment_plan(self.policy.plan(case), source="policy.plan")
        enrichment = run_precomputed_enrichment(
            experiment_input, steps, investigation_layers=self.investigation_layers
        )
        stage_spans = list(enrichment.stage_spans)
        elapsed_ms = enrichment.completion_offset_ms

        context = PolicyContext(
            case, enrichment.evidence_by_step,
            logical_time=_timestamp_at(spec.started_at, elapsed_ms),
        )
        policy_result = self.policy.evaluate(context)
        validate_policy_evidence(policy_result, case, enrichment.attempts)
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
    *,
    investigation_layers: tuple[InvestigationLayer, ...] = (),
) -> TriageResult:
    """Run deterministic enrichment, policy evaluation, and analyst review."""
    _validate_workflow_inputs(spec, scenario, policy, analyst)
    return ExperimentRunner().run(
        ExperimentInput(spec=spec, scenario=scenario),
        ApiOnlyDecisionComponent(policy, investigation_layers=investigation_layers),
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
