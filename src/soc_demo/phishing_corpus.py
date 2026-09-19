"""Compose phishing corpus runs from the shared enrichment and decision stages."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from .api_llm import ApiLlmDecisionComponent
from .api_llm_typesafe import ApiLlmTypeSafeDecisionComponent
from .api_only import ApiOnlyDecisionComponent
from .api_typesafe import ApiTypeSafeDecisionComponent
from .corpus_configuration import CorpusRunFactory
from .default_enrichment import DefaultEnrichmentPlanner
from .domain import (
    AnalystTier,
    ExperimentArm,
    RunConfiguration,
    RunMode,
    ScenarioFamily,
    TypeSafePlacement,
)
from .enrichment_plan import InvestigationLayer
from .errors import WorkflowError
from .experiment import ExperimentInput, ExperimentRunner, ReviewStep
from .investigation import InvestigationConfig
from .live_providers import LiveProviderClients
from .llm_decision import LlmCostModel
from .llm_only_investigation import LlmOnlyInvestigationComponent
from .lookup_catalog import mcp_tools
from .models import ModelClient
from .phishing_assessment import PhishingAssessmentPolicy
from .phishing_decision import phishing_decision_contract
from .phishing_investigation import PhishingInvestigationPlanner
from .phishing_response import PhishingResponsePlanner
from .phishing_sop_check import PhishingSopCheckPolicy, PhishingSopCheckQuestions
from .phishing_typesafe import PhishingTypeSafeAssessmentPolicy
from .scenario_corpus import ScenarioCorpusEntry
from .scenario_execution import CorpusExperimentRunner, CorpusRun
from .sops import SopBundleCatalog
from .typesafe import TypeSafeClient
from .typesafe_decision import ContractQuestionPlanner, TypeSafeCostModel, TypeSafeDecisionStage


@dataclass(frozen=True, slots=True)
class PhishingCorpusAssembly:
    """Wire shared phishing workflows and architecture arms."""

    catalog: SopBundleCatalog
    model_client_for: Callable[[ExperimentInput], ModelClient]
    typesafe_client_for: Callable[[ExperimentInput], TypeSafeClient]
    review_step: ReviewStep
    payment_max_age_ms: int
    max_mcp_tool_calls: int
    llm_cost_model: LlmCostModel
    typesafe_cost_model: TypeSafeCostModel
    investigation_planning_ms: int = 0
    live_provider_clients: LiveProviderClients | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.catalog, SopBundleCatalog):
            raise WorkflowError("catalog must be a SopBundleCatalog value")
        if not callable(self.model_client_for) or not callable(self.typesafe_client_for):
            raise WorkflowError("provider client factories must be callable")
        if (
            not isinstance(self.review_step, ReviewStep)
            or self.review_step.tier is not AnalystTier.TIER_2
        ):
            raise WorkflowError("phishing assessment requires a Tier 2 review step")
        for name in ("payment_max_age_ms", "investigation_planning_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise WorkflowError(f"{name} must be a non-negative integer")
        if type(self.max_mcp_tool_calls) is not int or self.max_mcp_tool_calls < 1:
            raise WorkflowError("max_mcp_tool_calls must be a positive integer")
        if not isinstance(self.llm_cost_model, LlmCostModel):
            raise WorkflowError("llm_cost_model must be a LlmCostModel value")
        if not isinstance(self.typesafe_cost_model, TypeSafeCostModel):
            raise WorkflowError("typesafe_cost_model must be a TypeSafeCostModel value")
        if self.live_provider_clients is not None and not isinstance(
            self.live_provider_clients, LiveProviderClients
        ):
            raise WorkflowError("live_provider_clients must be a LiveProviderClients value")

    def run(
        self,
        entries: Iterable[ScenarioCorpusEntry],
        factories: Mapping[ExperimentArm, CorpusRunFactory],
    ) -> tuple[CorpusRun, ...]:
        """Run selected phishing cases with their configured provider clients."""
        selected = tuple(entries)
        if not selected or any(entry.scenario.family is not ScenarioFamily.PHISHING
                               for entry in selected):
            raise WorkflowError("phishing corpus runs require phishing entries")
        if not isinstance(factories, Mapping) or not factories:
            raise WorkflowError("phishing corpus runs require at least one arm factory")
        if any(not isinstance(arm, ExperimentArm) for arm in factories):
            raise WorkflowError("factory keys must be ExperimentArm values")
        if any(not isinstance(factory, CorpusRunFactory)
               or factory.configuration.arm is not arm for arm, factory in factories.items()):
            raise WorkflowError("corpus factory arm does not match its key")
        for factory in factories.values():
            _require_typesafe_placement(factory.configuration)
        selected_arms = tuple(arm for arm in ExperimentArm if arm in factories)
        if (
            self.live_provider_clients is not None
            and any(factory.configuration.mode is RunMode.LIVE
                    for factory in factories.values())
            and not self.live_provider_clients.supports(selected_arms)
        ):
            raise WorkflowError("live provider clients do not support the selected arms")

        def shared_controls(factory: CorpusRunFactory) -> tuple[object, ...]:
            postprocessors = factory.configuration.settings.get("decision_postprocessors", ())
            return (
                factory.run_group, factory.trial_index, factory.configuration.seed,
                factory.configuration.mode, factory.configuration.cache_mode,
                factory.cache_seeds, factory.workflow_version,
                factory.review_timing, factory.analyst_cost_model,
                factory.analyst_version, factory.analyst_responses,
                tuple(postprocessors) if isinstance(postprocessors, (list, tuple))
                else postprocessors,
            )

        reference_factory = factories[selected_arms[0]]
        if any(shared_controls(factory) != shared_controls(reference_factory)
               for factory in factories.values()):
            raise WorkflowError("phishing arms require shared trial controls")
        configured_postprocessors = reference_factory.configuration.settings.get(
            "decision_postprocessors", (),
        )
        if not isinstance(configured_postprocessors, (list, tuple)):
            raise WorkflowError("decision_postprocessors must be a sequence")
        supported_postprocessors = {
            (), (PhishingResponsePlanner.version,),
        }
        if tuple(configured_postprocessors) not in supported_postprocessors:
            raise WorkflowError("phishing corpus contains an unsupported decision postprocessor")
        response_planner = PhishingResponsePlanner()
        runner = CorpusExperimentRunner(
            experiment_runner=ExperimentRunner(
                decision_postprocessors=(
                    (response_planner,)
                    if configured_postprocessors else ()
                ),
            ),
            sop_catalog=self.catalog,
        )
        return tuple(
            run
            for arm in selected_arms
            for run in runner.run(
                selected, factories[arm], self.component_for,
                CorpusRunFactory.analyst_for,
                investigation_factory=self.investigation_for,
            )
        )

    def component_for(self, experiment_input: ExperimentInput):
        """Build the decision component for one contract-bound phishing run."""
        if experiment_input.scenario.family is not ScenarioFamily.PHISHING:
            raise WorkflowError("phishing assembly requires a phishing scenario")
        if experiment_input.decision_contract != phishing_decision_contract():
            raise WorkflowError("phishing assembly requires the shared decision contract")
        if experiment_input.sop_bundle is None:
            raise WorkflowError("phishing assembly requires a resolved SOP bundle")
        _require_typesafe_placement(experiment_input.spec.configuration)
        arm = experiment_input.spec.configuration.arm
        live_mode = experiment_input.spec.configuration.mode is RunMode.LIVE
        live_clients = self.live_provider_clients if live_mode else None
        if live_mode and live_clients is None and arm is not ExperimentArm.API_ONLY:
            raise WorkflowError("live provider clients are required for this arm")
        model_client_for = (
            live_clients.model_for if live_mode and live_clients is not None
            else self.model_client_for
        )
        typesafe_client_for = (
            live_clients.typesafe_for if live_mode and live_clients is not None
            else self.typesafe_client_for
        )
        llm_cost_model = (
            live_clients.llm_cost_model if live_mode and live_clients is not None
            else self.llm_cost_model
        )
        typesafe_cost_model = (
            live_clients.typesafe_cost_model if live_mode and live_clients is not None
            else self.typesafe_cost_model
        )
        layers = (InvestigationLayer(
            "phishing", PhishingInvestigationPlanner(), self.investigation_planning_ms,
        ),)
        if arm is ExperimentArm.API_ONLY:
            return ApiOnlyDecisionComponent(
                PhishingAssessmentPolicy(
                    experiment_input.sop_bundle, review_step=self.review_step,
                    payment_max_age_ms=self.payment_max_age_ms,
                ),
                investigation_layers=layers,
            )
        if arm is ExperimentArm.LLM_ONLY:
            return LlmOnlyInvestigationComponent(
                model_client_for(experiment_input),
                experiment_input.spec.configuration.llm_model,
                experiment_input.spec.configuration.mode,
                llm_cost_model,
            )
        planner = DefaultEnrichmentPlanner()
        if arm is ExperimentArm.API_TYPESAFE:
            return ApiTypeSafeDecisionComponent(
                typesafe_client_for(experiment_input), planner,
                ContractQuestionPlanner(experiment_input.decision_contract),
                PhishingTypeSafeAssessmentPolicy(
                    experiment_input.sop_bundle, review_step=self.review_step,
                ),
                typesafe_cost_model, investigation_layers=layers,
            )
        llm = ApiLlmDecisionComponent(
            model_client_for(experiment_input), planner, llm_cost_model,
            investigation_layers=layers,
        )
        if arm is ExperimentArm.API_LLM:
            return llm
        if arm is ExperimentArm.API_LLM_TYPESAFE:
            return ApiLlmTypeSafeDecisionComponent(
                llm,
                TypeSafeDecisionStage(
                    typesafe_client_for(experiment_input), PhishingSopCheckQuestions(),
                    typesafe_cost_model,
                ),
                PhishingSopCheckPolicy(experiment_input.sop_bundle, self.review_step),
            )
        raise WorkflowError("unsupported experiment arm")

    def investigation_for(self, experiment_input: ExperimentInput) -> InvestigationConfig | None:
        """Expose the shared read-only MCP catalog only to the LLM-only arm."""
        if experiment_input.spec.configuration.arm is not ExperimentArm.LLM_ONLY:
            return None
        return InvestigationConfig(
            configuration_id="phishing-llm-mcp-v1", version="1",
            max_human_tasks=0, max_task_timeout_ms=0, scripts=(),
            max_mcp_tool_calls=self.max_mcp_tool_calls,
            mcp_tool_definitions=mcp_tools(),
        )


def _require_typesafe_placement(configuration: RunConfiguration) -> None:
    if (configuration.arm is ExperimentArm.API_TYPESAFE
            and configuration.typesafe_placements != (TypeSafePlacement.PRIMARY_DECISION,)):
        raise WorkflowError("phishing API+TypeSafe requires PRIMARY_DECISION")
    if (configuration.arm is ExperimentArm.API_LLM_TYPESAFE
            and configuration.typesafe_placements != (TypeSafePlacement.SOP_CHECK,)):
        raise WorkflowError("phishing API+LLM+TypeSafe requires SOP_CHECK")
