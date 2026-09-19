"""Compose phishing corpus runs from the shared enrichment and decision stages."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace

from .action_gates.approval_release import A3ReleaseActionPolicy, evaluate_a3_release
from .actions import (
    ActionExecutionService,
    ActionExecutionSpec,
    execution_input_from_triage,
)
from .api_llm import ApiLlmDecisionComponent
from .api_only import ApiOnlyDecisionComponent
from .approval_simulation import ApprovalSimulationPlan, record_pending_approval_simulation
from .corpus_configuration import CorpusRunFactory
from .default_enrichment import DefaultEnrichmentPlanner
from .decision_routing import DecisionExecutor, TaskRoutingPlan
from .domain import (
    AnalystTier,
    ActionGateOutcome,
    ExperimentArm,
    RunConfiguration,
    RunMode,
    ScenarioFamily,
    TypeSafePlacement,
    to_json,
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
from .routed_decision import RoutedDecisionComponent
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
    approval_simulations: Mapping[str, ApprovalSimulationPlan] = field(default_factory=dict)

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
        if not isinstance(self.approval_simulations, Mapping):
            raise WorkflowError("approval_simulations must map scenario IDs to plans")
        approval_simulations = dict(self.approval_simulations)
        if any(
            not isinstance(scenario_id, str) or not scenario_id.strip()
            or not isinstance(plan, ApprovalSimulationPlan)
            for scenario_id, plan in approval_simulations.items()
        ):
            raise WorkflowError("approval_simulations must map scenario IDs to plans")
        object.__setattr__(self, "approval_simulations", approval_simulations)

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
            if "approval_simulation_plan_ref" in factory.configuration.settings:
                raise WorkflowError("approval_simulation_plan_ref is reserved")
        selected_arms = tuple(arm for arm in ExperimentArm if arm in factories)
        configured_factories = dict(factories)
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

        reference_factory = configured_factories[selected_arms[0]]
        if any(shared_controls(factory) != shared_controls(reference_factory)
               for factory in configured_factories.values()):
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
        runs = []
        for arm in selected_arms:
            for entry in selected:
                factory = configured_factories[arm]
                plan = self.approval_simulations.get(entry.scenario.scenario_id)
                if plan is not None:
                    settings = dict(factory.configuration.settings)
                    plan_ref = hashlib.sha256(to_json(plan).encode("utf-8")).hexdigest()
                    factory = replace(
                        factory,
                        configuration=replace(
                            factory.configuration,
                            settings={
                                **settings,
                                "approval_simulation_plan_ref": plan_ref,
                            },
                        ),
                    )
                runs.extend(runner.run(
                    (entry,), factory, self.component_for,
                    CorpusRunFactory.analyst_for,
                    investigation_factory=self.investigation_for,
                ))
        recorded_runs = []
        for run in runs:
            plan = self.approval_simulations.get(run.entry.scenario.scenario_id)
            has_pending_a3_route = any(
                gate.approval_request is not None
                and gate.approval_request.authority_class == "A3"
                for gate in run.triage_result.experiment_run.action_gate_decisions
            )
            recorded_runs.append(
                _record_a3_approval_and_release(run, plan)
                if plan is not None and has_pending_a3_route else run
            )
        return tuple(recorded_runs)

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
            policy = PhishingAssessmentPolicy(
                experiment_input.sop_bundle,
                review_step=self.review_step,
                payment_max_age_ms=self.payment_max_age_ms,
            )
            return LlmOnlyInvestigationComponent(
                model_client_for(experiment_input),
                experiment_input.spec.configuration.llm_model,
                experiment_input.spec.configuration.mode,
                llm_cost_model,
                decision_finalizer=policy.finalize_routed,
            )
        planner = DefaultEnrichmentPlanner()
        routing_value = experiment_input.spec.configuration.settings.get("decision_routing")
        if not isinstance(routing_value, Mapping):
            raise WorkflowError("API-backed model arms require a versioned decision_routing plan")
        routing = TaskRoutingPlan.from_mapping(routing_value)
        contract = experiment_input.decision_contract
        if contract is None:
            raise WorkflowError("routed decision requires a shared decision contract")
        routing.validate_contract(contract)
        configured_executors = [DecisionExecutor.API_AUTOMATION]
        if arm in {ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}:
            configured_executors.append(DecisionExecutor.LLM)
        if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
            configured_executors.append(DecisionExecutor.TYPESAFE)
        routing.validate_executor_coverage(tuple(configured_executors))
        api_questions = routing.question_ids_for(
            DecisionExecutor.API_AUTOMATION, include_comparisons=True,
        )
        api_policy = PhishingAssessmentPolicy(
            experiment_input.sop_bundle,
            review_step=self.review_step,
            payment_max_age_ms=self.payment_max_age_ms,
            question_ids=api_questions,
        )
        llm = None
        if arm in {ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}:
            llm = ApiLlmDecisionComponent(
                model_client_for(experiment_input), planner, llm_cost_model,
                investigation_layers=layers,
            )
        typesafe_stage = None
        if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
            typesafe_contract = contract.select_questions(
                routing.question_ids_for(
                    DecisionExecutor.TYPESAFE, include_comparisons=True,
                )
            )
            typesafe_stage = TypeSafeDecisionStage(
                typesafe_client_for(experiment_input),
                ContractQuestionPlanner(typesafe_contract),
                typesafe_cost_model,
            )
        return RoutedDecisionComponent(
            arm=arm,
            enrichment_planner=planner,
            investigation_layers=layers,
            routing_plan=routing,
            api_policy=api_policy,
            policy_latency_ms=_configured_policy_latency(experiment_input),
            llm_component=llm,
            typesafe_stage=typesafe_stage,
        )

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


def _record_a3_approval_and_release(
    run: CorpusRun,
    plan: ApprovalSimulationPlan,
) -> CorpusRun:
    triage = record_pending_approval_simulation(run.triage_result, plan)
    gate, = (
        item for item in triage.experiment_run.action_gate_decisions
        if item.gate_id == triage.approval_simulation.gate_id
    )
    simulation = triage.approval_simulation
    release = evaluate_a3_release(
        triage.experiment_run.run_id,
        gate,
        plan.policy,
        plan.owner_bindings,
        simulation.result.approval_records,
        simulation.as_of,
        plan.action_script,
    )
    triage = replace(
        triage,
        approval_simulation=replace(simulation, release_decision=release),
    )
    if release.outcome is not ActionGateOutcome.ALLOWED:
        return replace(run, triage_result=triage)

    action_run = replace(
        triage.experiment_run,
        action_proposals=triage.experiment_run.action_proposals + (gate.proposal,),
        action_release_decisions=(release,),
    )
    action_input = replace(
        execution_input_from_triage(
            triage,
            approval_records=simulation.result.approval_records,
        ),
        experiment_run=action_run,
    )
    script = plan.action_script
    action_result = ActionExecutionService().execute(
        ActionExecutionSpec(
            execution_id=f"{triage.experiment_run.run_id}-a3-action",
            policy_version="a3-release-policy-v1",
            simulator_version=script.version,
            action_policy=A3ReleaseActionPolicy(),
            simulator=script,
            proposal_ids=(gate.proposal.proposal_id,),
            timeout_ms=script.timeout_ms,
            role_approval_policy=plan.policy,
        ),
        action_input,
    )
    return replace(run, triage_result=triage, action_result=action_result)


def _require_typesafe_placement(configuration: RunConfiguration) -> None:
    if (configuration.arm in {
            ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE,
    }
            and configuration.typesafe_placements != (TypeSafePlacement.ROUTING,)):
        raise WorkflowError("phishing TypeSafe arms require ROUTING")


def _configured_policy_latency(experiment_input: ExperimentInput) -> int:
    value = experiment_input.spec.configuration.settings.get("policy_latency_ms", 0)
    if type(value) is not int or value < 0:
        raise WorkflowError("policy_latency_ms must be a non-negative integer")
    return value
