"""Route structured decision questions to automation and model providers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Protocol

from .arm_capabilities import GOOGLE_DECISION_ARMS, LLM_ARMS
from .decision_model_stage import DecisionModelStage, judgments_from_decision_response
from .api_contracts import PolicyContext, validate_policy_evidence
from .api_llm import ApiLlmDecisionComponent
from .decision_routing import DecisionExecutor, TaskRoutingPlan, merge_routed_judgments
from .domain import DecisionRecord, ExperimentArm, SchemaError, to_dict
from .enrichment_plan import (
    EnrichmentPlanner, InvestigationLayer, run_precomputed_enrichment,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import DecisionResult, ExperimentInput, PolicyResult
from .failures import RunFailure
from .llm_decision import timestamp_at
from .trace import StageSpan
from .typesafe_decision import (
    TypeSafeDecisionStage,
    judgments_from_typesafe_response,
    model_sop_context,
)


class RoutedAssessmentPolicy(Protocol):
    """Assess deterministic tasks and finalize the merged contract decision."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Return findings for questions assigned to API automation."""

    def finalize_routed(
        self, decision: DecisionRecord, context: PolicyContext,
    ) -> PolicyResult:
        """Validate the full decision and build shared reviews."""


class RoutedDecisionComponent:
    """Run one shared enrichment pass and merge assigned decision judgments."""

    def __init__(
        self,
        *,
        arm: ExperimentArm,
        enrichment_planner: EnrichmentPlanner,
        routing_plan: TaskRoutingPlan,
        api_policy: RoutedAssessmentPolicy,
        policy_latency_ms: int,
        llm_component: ApiLlmDecisionComponent | None = None,
        typesafe_stage: TypeSafeDecisionStage | None = None,
        decision_stage: DecisionModelStage | None = None,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
        llm_call_id: str = "routed-llm-assessment",
        typesafe_call_id: str = "routed-typesafe-assessment",
    ) -> None:
        if arm not in {
            ExperimentArm.API_LLM,
            ExperimentArm.API_TYPESAFE,
            ExperimentArm.API_LLM_TYPESAFE,
            *GOOGLE_DECISION_ARMS,
        }:
            raise WorkflowError("routed decisions require an API-backed model arm")
        if not callable(getattr(enrichment_planner, "plan", None)):
            raise WorkflowError("enrichment_planner must implement plan")
        if not isinstance(routing_plan, TaskRoutingPlan):
            raise WorkflowError("routing_plan must be a TaskRoutingPlan value")
        if (llm_component is not None
                and not isinstance(llm_component, ApiLlmDecisionComponent)):
            raise WorkflowError("llm_component must be an ApiLlmDecisionComponent value")
        if (typesafe_stage is not None
                and not isinstance(typesafe_stage, TypeSafeDecisionStage)):
            raise WorkflowError("typesafe_stage must be a TypeSafeDecisionStage value")
        if decision_stage is not None and not isinstance(decision_stage, DecisionModelStage):
            raise WorkflowError("decision_stage must be a DecisionModelStage value")
        if decision_stage is not None and typesafe_stage is not None:
            raise WorkflowError("an arm must bind exactly one decision service")
        if llm_component is None and typesafe_stage is None and decision_stage is None:
            raise WorkflowError("routed decisions require at least one model executor")
        if not callable(getattr(api_policy, "evaluate", None)) or not callable(
            getattr(api_policy, "finalize_routed", None)
        ):
            raise WorkflowError("api_policy must implement evaluate and finalize_routed")
        if type(policy_latency_ms) is not int or policy_latency_ms < 0:
            raise WorkflowError("policy_latency_ms must be a non-negative integer")
        for name, value, executor in (
            ("llm_call_id", llm_call_id, llm_component),
            ("typesafe_call_id", typesafe_call_id, typesafe_stage),
        ):
            if executor is not None and (
                not isinstance(value, str) or not value.strip() or any(c.isspace() for c in value)
            ):
                raise WorkflowError(f"{name} must be a non-empty identifier")
        self.arm = arm
        self.enrichment_planner = enrichment_planner
        self.investigation_layers = validate_investigation_layers(investigation_layers)
        self.routing_plan = routing_plan
        self.api_policy = api_policy
        self.policy_latency_ms = policy_latency_ms
        self.llm_component = llm_component
        self.typesafe_stage = typesafe_stage
        self.decision_stage = decision_stage
        self.llm_call_id = llm_call_id
        self.typesafe_call_id = typesafe_call_id
        self.version = f"routed-decision:{routing_plan.version}"

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Collect shared evidence, run assigned tasks, and merge primary findings."""
        contract = _validate_input(experiment_input, self.arm, self.routing_plan)
        case = experiment_input.scenario.case
        enrichment = run_precomputed_enrichment(
            experiment_input,
            self.enrichment_planner.plan(case),
            investigation_layers=self.investigation_layers,
        )
        api_result, api_span, api_completion = self._evaluate_api(
            experiment_input, enrichment,
        )
        llm_future = None
        assessment_stage = self.decision_stage or self.typesafe_stage
        assessment_executor = (
            DecisionExecutor.DECISION_MODEL if self.decision_stage else DecisionExecutor.TYPESAFE
        )
        assessment_call_id = (
            "routed-decision-assessment" if self.decision_stage else self.typesafe_call_id
        )
        assessment_future = None
        executor_count = int(self.llm_component is not None) + int(
            assessment_stage is not None
        )
        with ThreadPoolExecutor(max_workers=executor_count) as executor:
            if self.llm_component is not None:
                llm_questions = self.routing_plan.question_ids_for(
                    DecisionExecutor.LLM, include_comparisons=True,
                )
                llm_future = executor.submit(
                    self.llm_component.propose_from_enrichment,
                    experiment_input,
                    enrichment,
                    decision_contract=contract.select_questions(llm_questions),
                    call_id=self.llm_call_id,
                    system_instruction=(
                        f"{self.llm_component.system_instruction}\n\n"
                        "Answer only the assigned decision questions. Return empty action_proposals "
                        "and reviews arrays; shared workflow policy creates reviews and response "
                        "proposals after the primary findings are merged."
                    ),
                )
            if assessment_stage is not None:
                assessment_questions = self.routing_plan.question_ids_for(
                    assessment_executor, include_comparisons=True,
                )
                assessment_contract = contract.select_questions(assessment_questions)
                state = _assessment_state(experiment_input, enrichment, assessment_contract)
                assessment_future = executor.submit(
                    assessment_stage.evaluate,
                    experiment_input,
                    state,
                    assessment_call_id,
                    enrichment.completion_offset_ms,
                )
            llm_result = llm_future.result() if llm_future is not None else None
            assessment_result = (
                assessment_future.result() if assessment_future is not None else None
            )

        stage_spans = list(enrichment.stage_spans)
        stage_spans.extend((api_span,))
        if llm_result is not None:
            stage_spans.extend(llm_result.stage_spans[len(enrichment.stage_spans):])
        if assessment_result is not None:
            stage_spans.append(assessment_result.stage_span)
        completion_offset = max(
            api_completion,
            llm_result.completion_offset_ms if llm_result is not None else 0,
            assessment_result.completion_offset_ms if assessment_result is not None else 0,
        )
        composition_span = StageSpan(
            "routed-decision-composition", "policy_evaluation", completion_offset, 0,
        )
        stage_spans.append(composition_span)
        failures = tuple(
            (name, result.failure)
            for name, result in (("llm", llm_result), (assessment_executor.value, assessment_result))
            if result is not None and result.failure is not None
        )
        failure = _combined_failure(failures, composition_span.stage_id)
        if failure is None and llm_result is not None and (
            llm_result.decision is None or llm_result.action_proposals or llm_result.review_specs
        ):
            llm_span = next(
                span for span in reversed(stage_spans)
                if span.kind == "llm_call"
            )
            failure = RunFailure(
                llm_span.stage_id, "assessment_output_contains_actions", "OutputContractError",
            )
        if failure is None and assessment_result is not None and assessment_result.response is None:
            failure = RunFailure(
                composition_span.stage_id, "missing_executor_output", "OutputContractError",
            )

        final_result = None
        if failure is None:
            outputs = {DecisionExecutor.API_AUTOMATION: api_result.decision.judgments}
            if llm_result is not None and llm_result.decision is not None:
                outputs[DecisionExecutor.LLM] = llm_result.decision.judgments
            if assessment_result is not None and assessment_result.response is not None:
                assessment_contract = contract.select_questions(
                    self.routing_plan.question_ids_for(
                        assessment_executor, include_comparisons=True,
                    )
                )
                converter = (
                    judgments_from_decision_response if self.decision_stage
                    else judgments_from_typesafe_response
                )
                outputs[assessment_executor] = converter(assessment_contract, assessment_result.response)
            try:
                merged = merge_routed_judgments(
                    contract,
                    self.routing_plan,
                    outputs,
                    decision_id=f"decision-{experiment_input.spec.run_id}",
                    created_at=timestamp_at(experiment_input.spec.started_at, completion_offset),
                )
            except SchemaError as error:
                failure = RunFailure(
                    composition_span.stage_id, "decision_composition_error", type(error).__name__,
                )
            if failure is None:
                try:
                    final_context = PolicyContext(
                        case,
                        enrichment.evidence_by_step,
                        logical_time=timestamp_at(
                            experiment_input.spec.started_at, completion_offset,
                        ),
                    )
                    final_result = self.api_policy.finalize_routed(merged, final_context)
                    validate_policy_evidence(final_result, case, enrichment.attempts)
                except SchemaError as error:
                    failure = RunFailure(
                        composition_span.stage_id, "policy_error", type(error).__name__,
                    )

        llm_cost = llm_result.cost if llm_result is not None else None
        assessment_cost = assessment_result
        llm_unknown_charges = max(
            0,
            llm_cost.unknown_charge_count - enrichment.cost.unknown_charge_count,
        ) if llm_cost is not None else 0
        decision_unknown_charges = int(
            assessment_cost is not None and assessment_cost.unknown_charge
        )
        return DecisionResult(
            decision=final_result.decision if final_result else None,
            action_proposals=final_result.action_proposals if final_result else (),
            review_specs=final_result.review_specs if final_result else (),
            enrichment_attempts=enrichment.attempts,
            stage_spans=tuple(stage_spans),
            model_requests=llm_result.model_requests if llm_result is not None else (),
            model_responses=llm_result.model_responses if llm_result is not None else (),
            decision_calls=(assessment_result,)
            if self.decision_stage is not None and assessment_result is not None else (),
            typesafe_requests=(assessment_result.request,)
            if self.typesafe_stage is not None and assessment_result is not None else (),
            typesafe_responses=(assessment_result.response,)
            if self.typesafe_stage is not None and assessment_result is not None
            and assessment_result.response is not None else (),
            cost=replace(
                enrichment.cost,
                llm_cost_usd=llm_cost.llm_cost_usd if llm_cost is not None else "0",
                typesafe_cost_usd=(
                    assessment_cost.cost_usd
                    if self.typesafe_stage is not None and assessment_cost is not None else "0"
                ),
                decision_model_costs={
                    assessment_result.request.service.value: assessment_result.cost_usd,
                } if self.decision_stage is not None and assessment_result is not None else {},
                unknown_charge_count=(
                    enrichment.cost.unknown_charge_count
                    + llm_unknown_charges
                    + decision_unknown_charges
                ),
            ),
            completion_offset_ms=completion_offset,
            component_version=self.version,
            failure=failure,
        )

    def _evaluate_api(self, experiment_input, enrichment):
        api_questions = self.routing_plan.question_ids_for(
            DecisionExecutor.API_AUTOMATION, include_comparisons=True,
        )
        start = enrichment.completion_offset_ms
        completion = start + self.policy_latency_ms
        context = PolicyContext(
            experiment_input.scenario.case,
            enrichment.evidence_by_step,
            logical_time=timestamp_at(experiment_input.spec.started_at, completion),
        )
        result = self.api_policy.evaluate(context)
        validate_policy_evidence(
            result, experiment_input.scenario.case, enrichment.attempts,
        )
        if tuple(item.question_id for item in result.decision.judgments) != api_questions:
            raise WorkflowError("API automation must answer exactly its routed questions")
        span = StageSpan(
            "routed-api-assessment", "policy_evaluation", start,
            self.policy_latency_ms, record_ids=(result.decision.decision_id,),
        )
        return result, span, completion


def _validate_input(
    experiment_input: ExperimentInput,
    arm: ExperimentArm,
    routing_plan: TaskRoutingPlan,
):
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm is not arm:
        raise WorkflowError("routed decision component does not match the configured arm")
    contract = experiment_input.decision_contract
    if contract is None:
        raise WorkflowError("routed decision requires a shared decision contract")
    routing_plan.validate_contract(contract)
    expected = [DecisionExecutor.API_AUTOMATION]
    if arm in LLM_ARMS:
        expected.append(DecisionExecutor.LLM)
    if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
        expected.append(DecisionExecutor.TYPESAFE)
    if arm in GOOGLE_DECISION_ARMS:
        expected.append(DecisionExecutor.DECISION_MODEL)
    routing_plan.validate_executor_coverage(tuple(expected))
    return contract


def _assessment_state(experiment_input, enrichment, contract):
    state = {
        "case": to_dict(experiment_input.scenario.case),
        "enrichment": {
            item.attempt_id: to_dict(item) for item in enrichment.attempts
        },
        "decision_contract": contract.as_input(),
    }
    configuration = experiment_input.spec.configuration
    if configuration.arm in GOOGLE_DECISION_ARMS or configuration.settings.get(
        "live_provider", {}
    ).get("decision_context") == "stable-evidence-v1":
        state["enrichment"] = {
            f"evidence-{index}": {**to_dict(item), "attempt_id": f"evidence-{index}"}
            for index, item in enumerate(enrichment.attempts)
        }
    if experiment_input.sop_bundle is not None:
        state["sop"] = model_sop_context(experiment_input.sop_bundle)
    return state


def _combined_failure(failures, stage_id):
    if not failures:
        return None
    if len(failures) == 1:
        return failures[0][1]
    return RunFailure(
        stage_id,
        "+".join(f"{name}:{item.code}" for name, item in failures),
        "+".join(item.exception_type for _, item in failures),
        all(item.duration_known for _, item in failures),
    )
