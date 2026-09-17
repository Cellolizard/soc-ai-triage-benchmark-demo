"""Execute the API-enrichment-plus-TypeSafe experiment arm."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from .api_contracts import validate_policy_evidence
from .domain import (
    Case,
    EnrichmentAttempt,
    ExperimentArm,
    SchemaError,
    TypeSafePlacement,
    to_dict,
)
from .enrichment_plan import (
    EnrichmentPlanner,
    InvestigationLayer,
    run_precomputed_enrichment,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    PolicyResult,
    ReviewResolver,
    TriageResult,
)
from .failures import RunFailure
from .trace import StageSpan
from .typesafe import TypeSafeClient, TypeSafeResponse
from .typesafe_decision import (
    TypeSafeCostModel,
    TypeSafeDecisionStage,
    TypeSafeQuestionPlanner,
)


class TypeSafeDecisionError(WorkflowError):
    """Raised when the API+TypeSafe arm cannot complete safely."""


@dataclass(frozen=True, slots=True)
class TypeSafePolicyContext:
    """Contain the case, enrichment evidence, and TypeSafe response."""

    case: Case
    evidence_by_step: Mapping[str, EnrichmentAttempt]
    response: TypeSafeResponse

    def __post_init__(self) -> None:
        if not isinstance(self.case, Case):
            raise TypeSafeDecisionError("case must be a Case value")
        try:
            copied_evidence = dict(self.evidence_by_step)
        except (TypeError, ValueError) as error:
            raise TypeSafeDecisionError("evidence_by_step must be a mapping") from error
        for step_id, attempt in copied_evidence.items():
            if not isinstance(step_id, str) or not step_id.strip():
                raise TypeSafeDecisionError(
                    "evidence step IDs must be non-empty strings"
                )
            if not isinstance(attempt, EnrichmentAttempt):
                raise TypeSafeDecisionError(
                    "evidence values must be EnrichmentAttempt values"
                )
        if not isinstance(self.response, TypeSafeResponse):
            raise TypeSafeDecisionError("response must be a TypeSafeResponse value")
        object.__setattr__(self, "case", deepcopy(self.case))
        object.__setattr__(self, "evidence_by_step", deepcopy(copied_evidence))
        object.__setattr__(self, "response", deepcopy(self.response))


class TypeSafeDecisionPolicy(Protocol):
    """Define deterministic composition of TypeSafe answers into a decision."""

    def evaluate(self, context: TypeSafePolicyContext) -> PolicyResult:
        """Return a normalized policy result."""


class ApiTypeSafeDecisionComponent:
    """Provide structured API enrichment to a TypeSafe primary decision."""

    def __init__(
        self,
        client: TypeSafeClient,
        enrichment_planner: EnrichmentPlanner,
        question_planner: TypeSafeQuestionPlanner,
        policy: TypeSafeDecisionPolicy,
        cost_model: TypeSafeCostModel | None = None,
        *,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
    ) -> None:
        if not callable(getattr(client, "evaluate", None)):
            raise TypeSafeDecisionError("client must implement evaluate")
        if not callable(getattr(enrichment_planner, "plan", None)):
            raise TypeSafeDecisionError("enrichment_planner must implement plan")
        if not callable(getattr(question_planner, "plan", None)):
            raise TypeSafeDecisionError("question_planner must implement plan")
        if not callable(getattr(policy, "evaluate", None)):
            raise TypeSafeDecisionError("policy must implement evaluate")
        self.enrichment_planner = enrichment_planner
        self.investigation_layers = validate_investigation_layers(investigation_layers)
        self.policy = policy
        self.stage = TypeSafeDecisionStage(client, question_planner, cost_model)
        self.version = self.stage.version

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Run enrichment, one TypeSafe evaluation, and policy composition."""
        _validate_input(experiment_input)
        case = deepcopy(experiment_input.scenario.case)
        enrichment = run_precomputed_enrichment(
            experiment_input,
            self.enrichment_planner.plan(case),
            investigation_layers=self.investigation_layers,
        )
        state = _state_for_typesafe(experiment_input, case, enrichment.evidence_by_step)
        typesafe_stage = self.stage.evaluate(
            experiment_input,
            state,
            call_id="typesafe-primary-decision",
            start_offset_ms=enrichment.completion_offset_ms,
        )
        stage_spans = list(enrichment.stage_spans)
        stage_spans.append(typesafe_stage.stage_span)
        failure = typesafe_stage.failure
        policy_result = None
        if failure is None:
            try:
                policy_result = self.policy.evaluate(
                    TypeSafePolicyContext(
                        case, enrichment.evidence_by_step, typesafe_stage.response
                    )
                )
                validate_policy_evidence(policy_result, case, enrichment.attempts)
            except SchemaError as error:
                policy_result = None
                failure = RunFailure(
                    "typesafe-policy-evaluation", "policy_error", type(error).__name__
                )
            policy_record_ids = (
                (policy_result.decision.decision_id,) + tuple(
                    proposal.proposal_id for proposal in policy_result.action_proposals
                ) if policy_result else ()
            )
            stage_spans.append(
                StageSpan(
                    stage_id="typesafe-policy-evaluation",
                    kind="policy_evaluation",
                    start_offset_ms=typesafe_stage.completion_offset_ms,
                    duration_ms=0,
                    record_ids=policy_record_ids,
                )
            )
        return DecisionResult(
            decision=policy_result.decision if policy_result else None,
            action_proposals=policy_result.action_proposals if policy_result else (),
            review_specs=policy_result.review_specs if policy_result else (),
            enrichment_attempts=enrichment.attempts,
            stage_spans=tuple(stage_spans),
            typesafe_requests=(typesafe_stage.request,),
            typesafe_responses=(typesafe_stage.response,) if typesafe_stage.response else (),
            cost=ExperimentCost(
                enrichment_cost_usd=enrichment.cost.enrichment_cost_usd,
                typesafe_cost_usd=typesafe_stage.cost_usd,
                unknown_charge_count=(
                    enrichment.cost.unknown_charge_count
                    + int(typesafe_stage.unknown_charge)
                ),
            ),
            completion_offset_ms=typesafe_stage.completion_offset_ms,
            component_version=self.version,
            failure=failure,
        )


def run_api_typesafe(
    experiment_input: ExperimentInput,
    client: TypeSafeClient,
    enrichment_planner: EnrichmentPlanner,
    question_planner: TypeSafeQuestionPlanner,
    policy: TypeSafeDecisionPolicy,
    analyst: ReviewResolver,
    cost_model: TypeSafeCostModel | None = None,
    *,
    investigation_layers: tuple[InvestigationLayer, ...] = (),
) -> TriageResult:
    """Run the API+TypeSafe arm through the shared experiment runner."""
    return ExperimentRunner().run(
        experiment_input,
        ApiTypeSafeDecisionComponent(
            client,
            enrichment_planner,
            question_planner,
            policy,
            cost_model,
            investigation_layers=investigation_layers,
        ),
        analyst,
    )


def _state_for_typesafe(
    experiment_input: ExperimentInput,
    case: Case,
    evidence_by_step: Mapping[str, EnrichmentAttempt],
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "case": to_dict(case),
        "enrichment": {
            step_id: to_dict(attempt)
            for step_id, attempt in evidence_by_step.items()
        },
    }
    if experiment_input.sop_bundle is not None:
        state["sop"] = to_dict(experiment_input.sop_bundle)
    if experiment_input.decision_contract is not None:
        state["decision_contract"] = experiment_input.decision_contract.as_input()
    return state


def _validate_input(experiment_input: ExperimentInput) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise TypeSafeDecisionError("experiment_input must be an ExperimentInput value")
    configuration = experiment_input.spec.configuration
    if configuration.arm is not ExperimentArm.API_TYPESAFE:
        raise TypeSafeDecisionError(
            "API+TypeSafe component requires the API_TYPESAFE experiment arm"
        )
    if configuration.typesafe_placements != (TypeSafePlacement.PRIMARY_DECISION,):
        raise TypeSafeDecisionError(
            "API+TypeSafe currently supports only the PRIMARY_DECISION placement"
        )
