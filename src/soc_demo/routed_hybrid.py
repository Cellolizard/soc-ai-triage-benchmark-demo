"""Run task-routed model assessments over one shared enrichment result."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Protocol

from .api_contracts import PolicyContext, validate_policy_evidence
from .api_llm import ApiLlmDecisionComponent
from .decision_routing import DecisionExecutor, TaskRoutingPlan, merge_routed_judgments
from .domain import DecisionRecord, ExperimentArm, SchemaError, to_dict
from .errors import WorkflowError
from .experiment import DecisionResult, ExperimentInput, PolicyResult
from .failures import RunFailure
from .llm_decision import timestamp_at
from .trace import StageSpan
from .typesafe_decision import (
    TypeSafeDecisionStage,
    judgments_from_typesafe_response,
    typesafe_sop_context,
)


class RoutedAssessmentPolicy(Protocol):
    """Assess deterministic tasks and finalize the merged contract decision."""

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Return findings for the API automation assignment."""

    def finalize_routed(
        self, decision: DecisionRecord, context: PolicyContext,
    ) -> PolicyResult:
        """Validate the full decision and build shared reviews."""


class RoutedHybridDecisionComponent:
    """Route shared contract questions to API automation, LLM, and TypeSafe."""

    def __init__(
        self,
        *,
        llm_component: ApiLlmDecisionComponent,
        typesafe_stage: TypeSafeDecisionStage,
        routing_plan: TaskRoutingPlan,
        api_policy: RoutedAssessmentPolicy,
        policy_latency_ms: int,
    ) -> None:
        if not isinstance(llm_component, ApiLlmDecisionComponent):
            raise WorkflowError("llm_component must be an ApiLlmDecisionComponent value")
        if not isinstance(typesafe_stage, TypeSafeDecisionStage):
            raise WorkflowError("typesafe_stage must be a TypeSafeDecisionStage value")
        if not isinstance(routing_plan, TaskRoutingPlan):
            raise WorkflowError("routing_plan must be a TaskRoutingPlan value")
        if not callable(getattr(api_policy, "evaluate", None)) or not callable(
            getattr(api_policy, "finalize_routed", None)
        ):
            raise WorkflowError("api_policy must implement evaluate and finalize_routed")
        if type(policy_latency_ms) is not int or policy_latency_ms < 0:
            raise WorkflowError("policy_latency_ms must be a non-negative integer")
        self.llm_component = llm_component
        self.typesafe_stage = typesafe_stage
        self.routing_plan = routing_plan
        self.api_policy = api_policy
        self.policy_latency_ms = policy_latency_ms
        self.version = f"routed-hybrid:{routing_plan.version}"

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Collect shared evidence, run assigned tasks, and merge primary findings."""
        _validate_input(experiment_input, self.routing_plan)
        enrichment = self.llm_component.collect_enrichment(experiment_input)
        contract = experiment_input.decision_contract
        if contract is None:
            raise WorkflowError("routed hybrid requires a decision contract")

        api_start = enrichment.completion_offset_ms
        api_completion = api_start + self.policy_latency_ms
        api_context = PolicyContext(
            experiment_input.scenario.case,
            enrichment.evidence_by_step,
            logical_time=timestamp_at(experiment_input.spec.started_at, api_completion),
        )
        api_result = self.api_policy.evaluate(api_context)
        validate_policy_evidence(
            api_result,
            experiment_input.scenario.case,
            enrichment.attempts,
        )
        api_expected = self.routing_plan.question_ids_for(DecisionExecutor.API_AUTOMATION)
        if tuple(item.question_id for item in api_result.decision.judgments) != api_expected:
            raise WorkflowError("API automation must answer exactly its routed questions")

        llm_questions = self.routing_plan.question_ids_for(
            DecisionExecutor.LLM, include_comparisons=True,
        )
        typesafe_questions = self.routing_plan.question_ids_for(
            DecisionExecutor.TYPESAFE, include_comparisons=True,
        )
        shared_offset = enrichment.completion_offset_ms
        llm_contract = contract.select_questions(llm_questions)
        typesafe_contract = contract.select_questions(typesafe_questions)
        typesafe_state = {
            "case": to_dict(experiment_input.scenario.case),
            "enrichment": {
                item.attempt_id: to_dict(item) for item in enrichment.attempts
            },
            "decision_contract": typesafe_contract.as_input(),
        }
        if experiment_input.sop_bundle is not None:
            typesafe_state["sop"] = typesafe_sop_context(experiment_input.sop_bundle)

        routed_instruction = (
            f"{self.llm_component.system_instruction}\n\n"
            "For this routed assessment, answer only the assigned questions in the supplied "
            "decision contract. Action proposals and reviews must be empty arrays because the "
            "shared workflow evaluates merged findings before creating response proposals or "
            "analyst reviews."
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            llm_future = executor.submit(
                self.llm_component.propose_from_enrichment,
                experiment_input,
                enrichment,
                decision_contract=llm_contract,
                call_id="routed-llm-assessment",
                system_instruction=routed_instruction,
            )
            typesafe_future = executor.submit(
                self.typesafe_stage.evaluate,
                experiment_input,
                typesafe_state,
                "routed-typesafe-assessment",
                shared_offset,
            )
            llm_result = llm_future.result()
            typesafe_result = typesafe_future.result()

        llm_spans = llm_result.stage_spans[len(enrichment.stage_spans):]
        stage_spans = (
            *enrichment.stage_spans,
            StageSpan(
                stage_id="routed-api-assessment",
                kind="policy_evaluation",
                start_offset_ms=api_start,
                duration_ms=self.policy_latency_ms,
                record_ids=(api_result.decision.decision_id,),
            ),
            *llm_spans,
            typesafe_result.stage_span,
        )
        final_result = None
        completion_offset = max(
            api_completion,
            llm_result.completion_offset_ms,
            typesafe_result.completion_offset_ms,
        )
        composition_span = StageSpan(
            "routed-decision-composition",
            "policy_evaluation",
            completion_offset,
            0,
        )
        stage_spans = (*stage_spans, composition_span)
        executor_failures = tuple(
            (executor_name, failure)
            for executor_name, failure in (
                ("llm", llm_result.failure),
                ("typesafe", typesafe_result.failure),
            )
            if failure is not None
        )
        if len(executor_failures) == 1:
            failure = executor_failures[0][1]
        elif executor_failures:
            failure = RunFailure(
                composition_span.stage_id,
                "+".join(
                    f"{executor_name}:{item.code}"
                    for executor_name, item in executor_failures
                ),
                "+".join(item.exception_type for _, item in executor_failures),
                all(item.duration_known for _, item in executor_failures),
            )
        else:
            failure = None
        if failure is None and (
            llm_result.decision is None or typesafe_result.response is None
        ):
            failure = RunFailure(
                composition_span.stage_id, "missing_executor_output", "OutputContractError",
            )
        if failure is None and (
            llm_result.action_proposals or llm_result.review_specs
        ):
            llm_span, = llm_spans
            failure = RunFailure(
                llm_span.stage_id, "assessment_output_contains_actions", "OutputContractError",
            )
        if failure is None and llm_result.decision is not None and (
            typesafe_result.response is not None
        ):
            outputs = {
                DecisionExecutor.API_AUTOMATION: api_result.decision.judgments,
                DecisionExecutor.LLM: llm_result.decision.judgments,
                DecisionExecutor.TYPESAFE: judgments_from_typesafe_response(
                    typesafe_contract, typesafe_result.response,
                ),
            }
            merged = merge_routed_judgments(
                contract,
                self.routing_plan,
                outputs,
                decision_id=f"decision-{experiment_input.spec.run_id}",
                created_at=timestamp_at(experiment_input.spec.started_at, completion_offset),
            )
            final_context = PolicyContext(
                experiment_input.scenario.case,
                enrichment.evidence_by_step,
                logical_time=timestamp_at(
                    experiment_input.spec.started_at, completion_offset,
                ),
            )
            try:
                final_result = self.api_policy.finalize_routed(merged, final_context)
                validate_policy_evidence(
                    final_result, experiment_input.scenario.case, enrichment.attempts,
                )
            except SchemaError as error:
                failure = RunFailure(
                    composition_span.stage_id, "decision_composition_error", type(error).__name__,
                )

        return DecisionResult(
            decision=final_result.decision if final_result else None,
            action_proposals=final_result.action_proposals if final_result else (),
            review_specs=final_result.review_specs if final_result else (),
            enrichment_attempts=enrichment.attempts,
            stage_spans=stage_spans,
            model_requests=llm_result.model_requests,
            model_responses=llm_result.model_responses,
            typesafe_requests=(typesafe_result.request,),
            typesafe_responses=(typesafe_result.response,)
            if typesafe_result.response else (),
            cost=replace(
                enrichment.cost,
                llm_cost_usd=llm_result.cost.llm_cost_usd,
                typesafe_cost_usd=typesafe_result.cost_usd,
                unknown_charge_count=(
                    llm_result.cost.unknown_charge_count
                    + int(typesafe_result.unknown_charge)
                ),
            ),
            completion_offset_ms=completion_offset,
            component_version=self.version,
            failure=failure,
        )


def _validate_input(
    experiment_input: ExperimentInput,
    routing_plan: TaskRoutingPlan,
) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm is not ExperimentArm.API_LLM_TYPESAFE:
        raise WorkflowError("routed hybrid requires the API_LLM_TYPESAFE experiment arm")
    contract = experiment_input.decision_contract
    if contract is None:
        raise WorkflowError("routed hybrid requires a decision contract")
    routing_plan.validate_contract(contract)
    routing_plan.validate_executor_coverage(tuple(DecisionExecutor))

