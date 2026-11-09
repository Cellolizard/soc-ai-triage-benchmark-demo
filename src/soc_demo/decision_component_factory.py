"""Build shared architecture arms from a family-specific assessment policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

from .arm_capabilities import GOOGLE_DECISION_ARMS, LLM_ARMS
from .decision_model_stage import DecisionModelStage
from .api_contracts import PolicyContext
from .api_llm import ApiLlmDecisionComponent
from .api_only import ApiOnlyDecisionComponent
from .decision_contracts import DecisionContract
from .decision_routing import DecisionExecutor, TaskRoutingPlan
from .domain import (
    Case,
    DecisionRecord,
    ExperimentArm,
    RunConfiguration,
    RunMode,
    TypeSafePlacement,
)
from .enrichment_plan import EnrichmentStep, InvestigationLayer, validate_investigation_layers
from .errors import WorkflowError
from .experiment import ExperimentInput, PolicyResult
from .live_providers import LiveProviderClients
from .llm_decision import LlmCostModel
from .llm_only_investigation import LlmOnlyInvestigationComponent
from .models import ModelClient
from .routed_decision import RoutedDecisionComponent
from .typesafe import TypeSafeClient
from .typesafe_decision import ContractQuestionPlanner, TypeSafeCostModel, TypeSafeDecisionStage


class AssessmentPolicy(Protocol):
    """Define family-specific enrichment and decision finalization."""

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return deterministic enrichment steps for a case."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Evaluate questions assigned to API automation."""

    def finalize_routed(
        self, decision: DecisionRecord, context: PolicyContext,
    ) -> PolicyResult:
        """Validate a complete decision and build shared review requirements."""


PolicyFactory = Callable[[tuple[str, ...] | None], AssessmentPolicy]


def build_decision_component(
    experiment_input: ExperimentInput,
    *,
    decision_contract: DecisionContract,
    policy_factory: PolicyFactory,
    investigation_layers: tuple[InvestigationLayer, ...],
    model_client_for: Callable[[ExperimentInput], ModelClient],
    typesafe_client_for: Callable[[ExperimentInput], TypeSafeClient],
    llm_cost_model: LlmCostModel,
    typesafe_cost_model: TypeSafeCostModel,
    live_provider_clients: LiveProviderClients | None = None,
) -> ApiOnlyDecisionComponent | LlmOnlyInvestigationComponent | RoutedDecisionComponent:
    """Build an execution arm from its shared contract and family policy.

    Args:
        experiment_input: Scenario, SOP context, and arm configuration to execute.
        decision_contract: Contract shared by the input and all execution arms.
        policy_factory: Creates the family policy for all or selected questions.
        investigation_layers: Family-specific investigation planners.
        model_client_for: Creates an LLM client for the input.
        typesafe_client_for: Creates a TypeSafe client for the input.
        llm_cost_model: Token pricing for the selected LLM.
        typesafe_cost_model: Token pricing for TypeSafe.
        live_provider_clients: Optional budgeted clients for live runs.

    Returns:
        The configured deterministic, LLM-only, or task-routed component.

    Raises:
        WorkflowError: If the contract, arm, providers, or controls are incompatible.
    """
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if not isinstance(decision_contract, DecisionContract):
        raise WorkflowError("decision_contract must be a DecisionContract value")
    if experiment_input.decision_contract != decision_contract:
        raise WorkflowError("experiment input must use the supplied decision contract")
    if experiment_input.sop_bundle is None:
        raise WorkflowError("decision component requires a resolved SOP bundle")
    if not callable(policy_factory):
        raise WorkflowError("policy_factory must be callable")
    if not callable(model_client_for) or not callable(typesafe_client_for):
        raise WorkflowError("provider client factories must be callable")
    if not isinstance(llm_cost_model, LlmCostModel):
        raise WorkflowError("llm_cost_model must be a LlmCostModel value")
    if not isinstance(typesafe_cost_model, TypeSafeCostModel):
        raise WorkflowError("typesafe_cost_model must be a TypeSafeCostModel value")
    if live_provider_clients is not None and not isinstance(
        live_provider_clients, LiveProviderClients
    ):
        raise WorkflowError("live_provider_clients must be a LiveProviderClients value")

    configuration = experiment_input.spec.configuration
    _require_typesafe_placement(configuration)
    arm = configuration.arm
    live_mode = configuration.mode is RunMode.LIVE
    live_clients = live_provider_clients if live_mode else None
    if live_mode and live_clients is None and arm is not ExperimentArm.API_ONLY:
        raise WorkflowError("live provider clients are required for this arm")
    if live_clients is not None and not live_clients.supports((arm,)):
        raise WorkflowError("live provider clients do not support the selected arm")

    model_factory = live_clients.model_for if live_clients else model_client_for
    typesafe_factory = live_clients.typesafe_for if live_clients else typesafe_client_for
    active_llm_cost = live_clients.llm_cost_model if live_clients else llm_cost_model
    active_typesafe_cost = (
        live_clients.typesafe_cost_model if live_clients else typesafe_cost_model
    )
    layers = validate_investigation_layers(investigation_layers)

    if arm is ExperimentArm.API_ONLY:
        return ApiOnlyDecisionComponent(
            policy_factory(None), investigation_layers=layers,
        )
    if arm is ExperimentArm.LLM_ONLY:
        policy = policy_factory(None)
        return LlmOnlyInvestigationComponent(
            model_factory(experiment_input),
            configuration.llm_model,
            configuration.mode,
            active_llm_cost,
            decision_finalizer=policy.finalize_routed,
        )

    routing_value = configuration.settings.get("decision_routing")
    if not isinstance(routing_value, Mapping):
        raise WorkflowError("API-backed model arms require a versioned decision_routing plan")
    routing = TaskRoutingPlan.from_mapping(routing_value)
    routing.validate_contract(decision_contract)
    configured_executors = [DecisionExecutor.API_AUTOMATION]
    if arm in LLM_ARMS:
        configured_executors.append(DecisionExecutor.LLM)
    if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
        configured_executors.append(DecisionExecutor.TYPESAFE)
    if arm in GOOGLE_DECISION_ARMS:
        configured_executors.append(DecisionExecutor.DECISION_MODEL)
    routing.validate_executor_coverage(tuple(configured_executors))

    api_questions = routing.question_ids_for(
        DecisionExecutor.API_AUTOMATION, include_comparisons=True,
    )
    api_policy = policy_factory(api_questions)
    enrichment_planner = api_policy
    llm_component = None
    if arm in LLM_ARMS:
        llm_component = ApiLlmDecisionComponent(
            model_factory(experiment_input), enrichment_planner, active_llm_cost,
            investigation_layers=layers,
        )
    typesafe_stage = None
    if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
        typesafe_contract = decision_contract.select_questions(
            routing.question_ids_for(
                DecisionExecutor.TYPESAFE, include_comparisons=True,
            )
        )
        typesafe_stage = TypeSafeDecisionStage(
            typesafe_factory(experiment_input),
            ContractQuestionPlanner(typesafe_contract),
            active_typesafe_cost,
        )
    decision_stage = None
    if arm in GOOGLE_DECISION_ARMS:
        if configuration.settings.get("decision_placements") != ["routing"]:
            raise WorkflowError("decision model arms require routing placement")
        selected_contract = decision_contract.select_questions(
            routing.question_ids_for(DecisionExecutor.DECISION_MODEL, include_comparisons=True),
        )
        decision_stage = DecisionModelStage(
            live_clients.decision_for(experiment_input), selected_contract,
            live_clients.decision_cost_model,
        )
    return RoutedDecisionComponent(
        arm=arm,
        enrichment_planner=enrichment_planner,
        investigation_layers=layers,
        routing_plan=routing,
        api_policy=api_policy,
        policy_latency_ms=_policy_latency(configuration),
        llm_component=llm_component,
        typesafe_stage=typesafe_stage,
        decision_stage=decision_stage,
    )


def _policy_latency(configuration: RunConfiguration) -> int:
    value = configuration.settings.get("policy_latency_ms", 0)
    if type(value) is not int or value < 0:
        raise WorkflowError("policy_latency_ms must be a non-negative integer")
    return value


def _require_typesafe_placement(configuration: RunConfiguration) -> None:
    if (
        configuration.arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}
        and configuration.typesafe_placements != (TypeSafePlacement.ROUTING,)
    ):
        raise WorkflowError("TypeSafe arms require ROUTING")
