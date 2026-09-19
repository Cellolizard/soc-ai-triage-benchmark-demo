"""Evaluate enriched LLM proposals with TypeSafe before analyst review."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Protocol

from .api_contracts import validate_policy_evidence
from .api_llm import ApiLlmDecisionComponent
from .domain import ExperimentArm, SchemaError, TypeSafePlacement, to_dict
from .enrichment_plan import EnrichmentPlanner, InvestigationLayer
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    PolicyResult,
    ReviewResolver,
    TriageResult,
)
from .failures import RunFailure
from .llm_decision import LlmCostModel, decimal_string, timestamp_at
from .models import ModelClient
from .trace import StageSpan
from .typesafe import TypeSafeClient, TypeSafeRequest, TypeSafeResponse
from .typesafe_decision import (
    TypeSafeCostModel,
    TypeSafeDecisionStage,
    TypeSafeQuestionPlanner,
    typesafe_sop_context,
)


@dataclass(frozen=True, slots=True)
class TypeSafeValidationContext:
    """Contain an LLM proposal and the TypeSafe evaluation used to review it."""

    candidate: PolicyResult
    request: TypeSafeRequest
    response: TypeSafeResponse
    evaluated_at: str

    def __post_init__(self) -> None:
        for name, value, expected_type in (
            ("candidate", self.candidate, PolicyResult),
            ("request", self.request, TypeSafeRequest),
            ("response", self.response, TypeSafeResponse),
        ):
            if not isinstance(value, expected_type):
                raise WorkflowError(f"{name} must be a {expected_type.__name__} value")
            object.__setattr__(self, name, deepcopy(value))
        timestamp_at(self.evaluated_at, 0)


class TypeSafeValidationPolicy(Protocol):
    """Map TypeSafe evaluation results to a final decision and review requirements."""

    def evaluate(self, context: TypeSafeValidationContext) -> PolicyResult:
        """Return the decision that proceeds to the shared review runner."""


class ApiLlmTypeSafeDecisionComponent:
    """Compose an enriched LLM proposal with one TypeSafe evaluation stage."""

    def __init__(
        self,
        llm_component: ApiLlmDecisionComponent,
        typesafe_stage: TypeSafeDecisionStage,
        policy: TypeSafeValidationPolicy,
    ) -> None:
        if not isinstance(llm_component, ApiLlmDecisionComponent):
            raise WorkflowError("llm_component must be an ApiLlmDecisionComponent value")
        if not isinstance(typesafe_stage, TypeSafeDecisionStage):
            raise WorkflowError("typesafe_stage must be a TypeSafeDecisionStage value")
        if not callable(getattr(policy, "evaluate", None)):
            raise WorkflowError("policy must implement evaluate")
        self.llm_component = llm_component
        self.typesafe_stage = typesafe_stage
        self.policy = policy
        self.version = f"api-llm-typesafe:{llm_component.version}:{typesafe_stage.version}"

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Evaluate the LLM proposal and return the policy-selected result."""
        placement = _validate_input(experiment_input)
        proposed = self.llm_component.propose(experiment_input)
        if proposed.failure is not None:
            return replace(proposed, component_version=self.version)
        candidate = PolicyResult(
            decision=proposed.decision,
            action_proposals=proposed.action_proposals,
            review_specs=proposed.review_specs,
        )
        state = deepcopy(dict(proposed.model_requests[0].input))
        if experiment_input.sop_bundle is not None:
            state["sop"] = typesafe_sop_context(experiment_input.sop_bundle)
        state["candidate"] = to_dict(candidate)
        evaluation = self.typesafe_stage.evaluate(
            experiment_input,
            state,
            call_id=f"typesafe-{placement.value.replace('_', '-')}",
            start_offset_ms=proposed.completion_offset_ms,
        )
        stage_spans = proposed.stage_spans + (evaluation.stage_span,)
        failure = evaluation.failure
        final = None
        if failure is None:
            try:
                final = self.policy.evaluate(
                    TypeSafeValidationContext(
                        candidate=candidate,
                        request=evaluation.request,
                        response=evaluation.response,
                        evaluated_at=timestamp_at(
                            experiment_input.spec.started_at,
                            evaluation.completion_offset_ms,
                        ),
                    )
                )
                validate_policy_evidence(
                    final, experiment_input.scenario.case, proposed.enrichment_attempts
                )
            except SchemaError as error:
                final = None
                failure = RunFailure(
                    "typesafe-policy-evaluation", "policy_error", type(error).__name__
                )
            record_ids = (
                (final.decision.decision_id,) + tuple(
                    proposal.proposal_id for proposal in final.action_proposals
                ) if final else ()
            )
            stage_spans += (
                StageSpan(
                    stage_id="typesafe-policy-evaluation",
                    kind="policy_evaluation",
                    start_offset_ms=evaluation.completion_offset_ms,
                    duration_ms=0,
                    record_ids=record_ids,
                ),
            )
        return replace(
            proposed,
            decision=final.decision if final else None,
            action_proposals=final.action_proposals if final else (),
            review_specs=final.review_specs if final else (),
            stage_spans=stage_spans,
            typesafe_requests=(evaluation.request,),
            typesafe_responses=(evaluation.response,) if evaluation.response else (),
            cost=replace(
                proposed.cost,
                typesafe_cost_usd=decimal_string(
                    Decimal(proposed.cost.typesafe_cost_usd) + Decimal(evaluation.cost_usd)
                ),
                unknown_charge_count=(
                    proposed.cost.unknown_charge_count + int(evaluation.unknown_charge)
                ),
            ),
            completion_offset_ms=evaluation.completion_offset_ms,
            component_version=self.version,
            failure=failure,
        )


def run_api_llm_typesafe(
    experiment_input: ExperimentInput,
    model_client: ModelClient,
    typesafe_client: TypeSafeClient,
    enrichment_planner: EnrichmentPlanner,
    question_planner: TypeSafeQuestionPlanner,
    policy: TypeSafeValidationPolicy,
    analyst: ReviewResolver,
    llm_cost_model: LlmCostModel | None = None,
    typesafe_cost_model: TypeSafeCostModel | None = None,
    *,
    investigation_layers: tuple[InvestigationLayer, ...] = (),
) -> TriageResult:
    """Run API enrichment, an LLM proposal, TypeSafe evaluation, and analyst review."""
    return ExperimentRunner().run(
        experiment_input,
        ApiLlmTypeSafeDecisionComponent(
            ApiLlmDecisionComponent(
                model_client, enrichment_planner, llm_cost_model,
                investigation_layers=investigation_layers,
            ),
            TypeSafeDecisionStage(typesafe_client, question_planner, typesafe_cost_model),
            policy,
        ),
        analyst,
    )


def _validate_input(experiment_input: ExperimentInput) -> TypeSafePlacement:
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    configuration = experiment_input.spec.configuration
    if configuration.arm is not ExperimentArm.API_LLM_TYPESAFE:
        raise WorkflowError("API+LLM+TypeSafe requires the API_LLM_TYPESAFE experiment arm")
    if configuration.typesafe_placements not in {
        (TypeSafePlacement.VALIDATION,),
        (TypeSafePlacement.SOP_CHECK,),
    }:
        raise WorkflowError("API+LLM+TypeSafe requires one VALIDATION or SOP_CHECK placement")
    placement = configuration.typesafe_placements[0]
    if placement is TypeSafePlacement.SOP_CHECK and experiment_input.sop_bundle is None:
        raise WorkflowError("SOP_CHECK requires a resolved SOP bundle")
    return placement
