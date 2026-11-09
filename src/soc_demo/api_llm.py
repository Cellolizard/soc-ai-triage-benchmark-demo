"""Execute the API-enrichment-plus-LLM experiment arm."""

from __future__ import annotations

from copy import deepcopy

from .domain import ExperimentArm, SchemaError, to_dict
from .decision_contracts import DecisionContract
from .enrichment_plan import (
    EnrichmentPlanner,
    InvestigationLayer,
    PrecomputedEnrichmentResult,
    run_precomputed_enrichment,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    ReviewResolver,
    TriageResult,
)
from .failures import RunFailure
from .llm_decision import (
    LlmCostModel,
    LlmDecisionError,
    decision_response_schema,
    parse_decision,
    timestamp_at,
    validate_model_response,
)
from .models import ModelClient, ModelRequest, ModelResponseStatus
from .provider_calls import record_provider_call
from .typesafe_decision import model_sop_context


ApiEnrichmentPlanner = EnrichmentPlanner


class ApiLlmDecisionComponent:
    """Provide structured API enrichment to a model without model-directed tools."""

    def __init__(
        self,
        model_client: ModelClient,
        enrichment_planner: ApiEnrichmentPlanner,
        cost_model: LlmCostModel | None = None,
        system_instruction: str = (
            "Evaluate the alert and case using the supplied structured enrichment. "
            "Cite enrichment with its exact attempt_id. Do not request tools. "
            "Return the required structured decision."
        ),
        *,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
    ) -> None:
        if not callable(getattr(model_client, "generate", None)):
            raise LlmDecisionError("model_client must implement generate")
        if not callable(getattr(enrichment_planner, "plan", None)):
            raise LlmDecisionError("enrichment_planner must implement plan")
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise LlmDecisionError("system_instruction must be a non-empty string")
        self.model_client = model_client
        self.enrichment_planner = enrichment_planner
        self.investigation_layers = validate_investigation_layers(investigation_layers)
        self.cost_model = cost_model or LlmCostModel()
        self.system_instruction = system_instruction
        self.version = _require_identifier(
            getattr(model_client, "version", "unversioned-model-client"),
            "model client version",
        )

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Run precomputed enrichment and one structured model decision."""
        _validate_input(experiment_input)
        if experiment_input.spec.configuration.arm is not ExperimentArm.API_LLM:
            raise LlmDecisionError("API+LLM component requires the API_LLM experiment arm")
        return self.propose(experiment_input)

    def propose(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Generate a proposal for an API+LLM arm before validation or review."""
        enrichment = self.collect_enrichment(experiment_input)
        return self.propose_from_enrichment(experiment_input, enrichment)

    def collect_enrichment(
        self,
        experiment_input: ExperimentInput,
    ) -> PrecomputedEnrichmentResult:
        """Run the shared deterministic enrichment plan once for a case."""
        _validate_input(experiment_input)
        case = deepcopy(experiment_input.scenario.case)
        return run_precomputed_enrichment(
            experiment_input,
            self.enrichment_planner.plan(case),
            investigation_layers=self.investigation_layers,
        )

    def propose_from_enrichment(
        self,
        experiment_input: ExperimentInput,
        enrichment: PrecomputedEnrichmentResult,
        *,
        decision_contract: DecisionContract | None = None,
        call_id: str = "api-llm-decision",
        system_instruction: str | None = None,
    ) -> DecisionResult:
        """Assess assigned questions from already collected case evidence."""
        _validate_input(experiment_input)
        if not isinstance(enrichment, PrecomputedEnrichmentResult):
            raise LlmDecisionError("enrichment must be a PrecomputedEnrichmentResult value")
        if decision_contract is not None and not isinstance(decision_contract, DecisionContract):
            raise LlmDecisionError("decision_contract must be a DecisionContract value")
        full_contract = experiment_input.decision_contract
        if decision_contract is None:
            decision_contract = full_contract
        elif full_contract is None or decision_contract != full_contract.select_questions(
            tuple(item.question_id for item in decision_contract.questions)
        ):
            raise LlmDecisionError("decision_contract must be a projection of the shared contract")
        if system_instruction is not None and (
            not isinstance(system_instruction, str) or not system_instruction.strip()
        ):
            raise LlmDecisionError("system_instruction must be a non-empty string")
        model_reference = experiment_input.spec.configuration.llm_model
        if model_reference is None:
            raise LlmDecisionError("API+LLM configuration requires llm_model")
        if not isinstance(call_id, str) or not call_id.strip():
            raise LlmDecisionError("call_id must be a non-empty string")
        case = deepcopy(experiment_input.scenario.case)
        state = {
            "case": to_dict(case),
            "enrichment": {
                attempt.attempt_id: to_dict(attempt)
                for attempt in enrichment.attempts
            },
        }
        if experiment_input.sop_bundle is not None:
            state["sop"] = model_sop_context(experiment_input.sop_bundle)
        if decision_contract is not None:
            state["decision_contract"] = decision_contract.as_input()
        request = ModelRequest(
            run_id=experiment_input.spec.run_id,
            call_id=call_id,
            provider=model_reference.provider,
            model=model_reference.model,
            input=state,
            requested_at=timestamp_at(
                experiment_input.spec.started_at,
                enrichment.completion_offset_ms,
            ),
            system_instruction=system_instruction or self.system_instruction,
            response_schema=decision_response_schema(decision_contract),
            tools=(),
        )
        call = record_provider_call(
            request,
            self.model_client.generate,
            lambda response: self.cost_model.cost_for(response.usage),
            lambda response: validate_model_response(response, request),
            experiment_input.spec.configuration.mode,
            enrichment.completion_offset_ms,
        )
        response = call.response
        failure = call.failure
        decision = None
        if failure is None:
            try:
                if response.status is not ModelResponseStatus.COMPLETED:
                    raise LlmDecisionError("API+LLM requires one completed model response")
                if response.tool_calls:
                    raise LlmDecisionError("API+LLM must not request MCP tools")
                if response.normalized_output is None:
                    raise LlmDecisionError("completed API+LLM response requires structured output")
                decision = parse_decision(
                    response.normalized_output,
                    experiment_input.spec.run_id,
                    response,
                    case,
                    enrichment.attempts,
                    contract=decision_contract,
                )
            except SchemaError as error:
                failure = RunFailure(
                    call.stage_span.stage_id, "invalid_decision", type(error).__name__
                )
        return DecisionResult(
            decision=decision.decision if decision else None,
            action_proposals=decision.action_proposals if decision else (),
            review_specs=decision.review_specs if decision else (),
            enrichment_attempts=enrichment.attempts,
            stage_spans=enrichment.stage_spans + (call.stage_span,),
            model_requests=(request,),
            model_responses=(response,) if response else (),
            cost=ExperimentCost(
                enrichment_cost_usd=enrichment.cost.enrichment_cost_usd,
                llm_cost_usd=call.cost_usd,
                unknown_charge_count=(
                    enrichment.cost.unknown_charge_count + int(call.unknown_charge)
                ),
            ),
            completion_offset_ms=call.completion_offset_ms,
            component_version=self.version,
            failure=failure,
        )


def run_api_llm(
    experiment_input: ExperimentInput,
    model_client: ModelClient,
    enrichment_planner: ApiEnrichmentPlanner,
    analyst: ReviewResolver,
    cost_model: LlmCostModel | None = None,
    *,
    investigation_layers: tuple[InvestigationLayer, ...] = (),
) -> TriageResult:
    """Run the API+LLM arm through the shared experiment runner."""
    return ExperimentRunner().run(
        experiment_input,
        ApiLlmDecisionComponent(
            model_client, enrichment_planner, cost_model,
            investigation_layers=investigation_layers,
        ),
        analyst,
    )


def _validate_input(experiment_input: ExperimentInput) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm not in {
        ExperimentArm.API_LLM,
        ExperimentArm.API_LLM_TYPESAFE,
        ExperimentArm.API_LLM_GEMINI_DECISION,
    }:
        raise LlmDecisionError(
            "LLM proposal requires an API-backed LLM arm"
        )


def _require_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmDecisionError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise LlmDecisionError(f"{name} must not contain whitespace")
    return value
