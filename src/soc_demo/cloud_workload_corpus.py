"""Compose cloud workload cases across the shared SOC execution arms."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

from .cloud_workload_assessment import CloudWorkloadAssessmentPolicy
from .cloud_workload_decision import cloud_workload_decision_contract
from .cloud_workload_response import (
    CLOUD_WORKLOAD_RESPONSE_VERSION,
    CloudWorkloadResponsePlanner,
)
from .corpus_configuration import CorpusRunFactory
from .decision_component_factory import build_decision_component
from .domain import (
    AnalystTier,
    ExperimentArm,
    RunConfiguration,
    RunMode,
    ScenarioFamily,
    TypeSafePlacement,
)
from .errors import WorkflowError
from .experiment import ExperimentInput, ExperimentRunner, ReviewStep
from .investigation import InvestigationConfig
from .live_providers import LiveProviderClients
from .llm_decision import LlmCostModel
from .lookup_catalog import mcp_tools
from .models import ModelClient
from .scenario_corpus import ScenarioCorpusEntry
from .scenario_execution import CorpusExperimentRunner, CorpusRun
from .sops import SopBundleCatalog
from .typesafe import TypeSafeClient
from .typesafe_decision import TypeSafeCostModel


@dataclass(frozen=True, slots=True)
class CloudWorkloadCorpusAssembly:
    """Wire cloud assessment, response proposals, enrichment, and review."""

    catalog: SopBundleCatalog
    model_client_for: Callable[[ExperimentInput], ModelClient]
    typesafe_client_for: Callable[[ExperimentInput], TypeSafeClient]
    review_step: ReviewStep
    max_mcp_tool_calls: int
    llm_cost_model: LlmCostModel
    typesafe_cost_model: TypeSafeCostModel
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
            raise WorkflowError("cloud workload cases require a Tier 2 review step")
        if type(self.max_mcp_tool_calls) is not int or self.max_mcp_tool_calls < 1:
            raise WorkflowError("max_mcp_tool_calls must be a positive integer")
        if not isinstance(self.llm_cost_model, LlmCostModel):
            raise WorkflowError("llm_cost_model must be an LlmCostModel value")
        if not isinstance(self.typesafe_cost_model, TypeSafeCostModel):
            raise WorkflowError("typesafe_cost_model must be a TypeSafeCostModel value")
        if self.live_provider_clients is not None and not isinstance(
            self.live_provider_clients, LiveProviderClients
        ):
            raise WorkflowError("live_provider_clients must be a LiveProviderClients value")

    def with_live_provider_clients(
        self, clients: LiveProviderClients,
    ) -> CloudWorkloadCorpusAssembly:
        """Return an assembly configured with the supplied live clients."""
        if not isinstance(clients, LiveProviderClients):
            raise WorkflowError("clients must be a LiveProviderClients value")
        return replace(self, live_provider_clients=clients)

    def run(
        self,
        entries: Iterable[ScenarioCorpusEntry],
        factories: Mapping[ExperimentArm, CorpusRunFactory],
    ) -> tuple[CorpusRun, ...]:
        """Run cloud workload cases through the selected arm factories."""
        selected = tuple(entries)
        if not selected or any(
            item.scenario.family is not ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD
            for item in selected
        ):
            raise WorkflowError("cloud workload runs require cloud workload entries")
        if not isinstance(factories, Mapping) or not factories:
            raise WorkflowError("cloud workload runs require at least one arm factory")
        if any(not isinstance(arm, ExperimentArm) for arm in factories):
            raise WorkflowError("factory keys must be ExperimentArm values")
        if any(
            not isinstance(factory, CorpusRunFactory)
            or factory.configuration.arm is not arm
            for arm, factory in factories.items()
        ):
            raise WorkflowError("corpus factory arm does not match its key")
        for factory in factories.values():
            _require_typesafe_placement(factory.configuration)
            if factory.configuration.settings.get("decision_postprocessors") != [
                CLOUD_WORKLOAD_RESPONSE_VERSION
            ]:
                raise WorkflowError("cloud workload runs require the shared response planner")

        arms = tuple(arm for arm in ExperimentArm if arm in factories)
        if (
            self.live_provider_clients is not None
            and any(factory.configuration.mode is RunMode.LIVE for factory in factories.values())
            and not self.live_provider_clients.supports(arms)
        ):
            raise WorkflowError("live provider clients do not support the selected arms")
        reference = factories[arms[0]]
        if any(_shared_controls(factory) != _shared_controls(reference)
               for factory in factories.values()):
            raise WorkflowError("cloud workload arms require shared trial controls")

        runner = CorpusExperimentRunner(
            experiment_runner=ExperimentRunner(
                decision_postprocessors=(CloudWorkloadResponsePlanner(),),
            ),
            sop_catalog=self.catalog,
        )
        runs = []
        for arm in arms:
            for entry in selected:
                factory = factories[arm]
                runs.extend(runner.run(
                    (entry,),
                    factory,
                    self.component_for,
                    CorpusRunFactory.analyst_for,
                    investigation_factory=self.investigation_for,
                ))
        return tuple(runs)

    def component_for(self, experiment_input: ExperimentInput):
        """Build one decision component with the shared cloud procedure."""
        contract = cloud_workload_decision_contract()
        if experiment_input.scenario.family is not ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD:
            raise WorkflowError("cloud workload assembly requires a cloud workload case")
        if experiment_input.decision_contract != contract:
            raise WorkflowError("cloud workload assembly requires its shared contract")
        return build_decision_component(
            experiment_input,
            decision_contract=contract,
            policy_factory=lambda question_ids: CloudWorkloadAssessmentPolicy(
                experiment_input.sop_bundle,
                review_step=self.review_step,
                question_ids=question_ids,
            ),
            investigation_layers=(),
            model_client_for=self.model_client_for,
            typesafe_client_for=self.typesafe_client_for,
            llm_cost_model=self.llm_cost_model,
            typesafe_cost_model=self.typesafe_cost_model,
            live_provider_clients=self.live_provider_clients,
        )

    def investigation_for(
        self, experiment_input: ExperimentInput,
    ) -> InvestigationConfig | None:
        """Expose read-only lookup tools to the LLM-only arm."""
        if experiment_input.spec.configuration.arm is not ExperimentArm.LLM_ONLY:
            return None
        return InvestigationConfig(
            configuration_id="cloud-workload-llm-mcp-v1",
            version="1",
            max_human_tasks=0,
            max_task_timeout_ms=0,
            scripts=(),
            max_mcp_tool_calls=self.max_mcp_tool_calls,
            mcp_tool_definitions=mcp_tools(),
        )


def _shared_controls(factory: CorpusRunFactory) -> tuple[object, ...]:
    settings = factory.configuration.settings.get("decision_postprocessors", ())
    return (
        factory.run_group,
        factory.trial_index,
        factory.configuration.seed,
        factory.configuration.mode,
        factory.configuration.cache_mode,
        factory.cache_seeds,
        factory.workflow_version,
        factory.review_timing,
        factory.analyst_cost_model,
        factory.analyst_version,
        factory.analyst_responses,
        tuple(settings) if isinstance(settings, (list, tuple)) else settings,
    )


def _require_typesafe_placement(configuration: RunConfiguration) -> None:
    if configuration.arm in {
        ExperimentArm.API_TYPESAFE,
        ExperimentArm.API_LLM_TYPESAFE,
    } and configuration.typesafe_placements != (TypeSafePlacement.ROUTING,):
        raise WorkflowError("cloud workload TypeSafe arms require ROUTING")
