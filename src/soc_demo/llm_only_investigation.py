"""Run LLM-only triage as bounded investigation turns with mock MCP tools."""

from __future__ import annotations

from copy import deepcopy
from typing import Callable

from .api_contracts import PolicyContext
from .domain import DecisionRecord, ExperimentArm, ModelReference, RunMode, SchemaError, to_dict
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
from .investigation import InvestigationConfig, InvestigationContext
from .llm_decision import (
    LlmCostModel,
    LlmDecisionError,
    decision_response_schema,
    decimal_string,
    parse_decision,
    timestamp_at,
    validate_model_response,
    validate_tool_round,
)
from .models import ModelClient, ModelRequest, ModelResponseStatus
from .provider_calls import record_provider_call
from .typesafe_decision import model_sop_context


DEFAULT_MAX_TOOL_ROUNDS = 3


class LlmOnlyInvestigationComponent:
    """Request model-directed evidence and decide from each released context.

    Args:
        model_client: Provider adapter that returns normalized model responses.
        model_reference: Provider and model selected for this experiment.
        mode: Run mode used to account for provider failures.
        cost_model: Optional token pricing for the configured model.
        max_tool_rounds: Maximum number of model turns that request tools.
        system_instruction: Instruction sent with every model request.
    """

    def __init__(
        self,
        model_client: ModelClient,
        model_reference: ModelReference,
        mode: RunMode,
        cost_model: LlmCostModel | None = None,
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        system_instruction: str = (
            "Investigate the alert and case using only the available tools. "
            "Return the required structured assessment after investigation. "
            "Do not return action proposals or analyst reviews."
        ),
        decision_finalizer: Callable[[DecisionRecord, PolicyContext], PolicyResult] | None = None,
    ) -> None:
        if not callable(getattr(model_client, "generate", None)):
            raise LlmDecisionError("model_client must implement generate")
        if not isinstance(model_reference, ModelReference):
            raise LlmDecisionError("model_reference must be a ModelReference value")
        if not isinstance(mode, RunMode):
            raise LlmDecisionError("mode must be a RunMode value")
        if not isinstance(max_tool_rounds, int) or isinstance(max_tool_rounds, bool):
            raise LlmDecisionError("max_tool_rounds must be a positive integer")
        if max_tool_rounds < 1:
            raise LlmDecisionError("max_tool_rounds must be a positive integer")
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise LlmDecisionError("system_instruction must be a non-empty string")
        if decision_finalizer is not None and not callable(decision_finalizer):
            raise LlmDecisionError("decision_finalizer must be callable")
        self.model_client = model_client
        self.model_reference = model_reference
        self.mode = mode
        self.cost_model = cost_model or LlmCostModel()
        self.max_tool_rounds = max_tool_rounds
        self.system_instruction = system_instruction
        self.decision_finalizer = decision_finalizer
        self.version = _identifier(
            getattr(model_client, "version", "unversioned-model-client"),
            "model client version",
        )
        self._next_turn = 0
        self._last_completion_ms = 0
        self._run_id = None
        self._started_at = None
        self._case_id = None
        self._sop_bundle = None
        self._decision_contract = None
        self._tool_definitions = None
        self._pending_calls = ()
        self._completed_call_ids = ()
        self._response_id = None
        self._model_call_id = None
        self._seen_call_ids: set[str] = set()
        self._finished = False

    def advance(self, context: InvestigationContext) -> DecisionResult:
        """Return one model turn and any MCP calls it requested.

        Args:
            context: The case, prior evidence, and tools available to this turn.

        Returns:
            The model's decision or its pending MCP tool calls.
        """
        self._validate_context(context)
        round_number = self._next_turn
        call_id = (
            "llm-decision" if round_number == 0
            else f"llm-decision-round-{round_number}"
        )
        base_input = {"case": to_dict(context.case)}
        if context.sop_bundle is not None:
            base_input["sop"] = model_sop_context(context.sop_bundle)
        if context.decision_contract is not None:
            base_input["decision_contract"] = context.decision_contract.as_input()
        model_input = deepcopy(base_input)
        model_input["tool_results"] = [
            result.as_model_input() for result in context.mcp_tool_results
        ]
        if context.previous_model_call_id is not None:
            model_input["previous_call_id"] = context.previous_model_call_id
        request = ModelRequest(
            run_id=context.run_id,
            call_id=call_id,
            provider=self.model_reference.provider,
            model=self.model_reference.model,
            input=model_input,
            requested_at=timestamp_at(context.started_at, context.offset_ms),
            system_instruction=self.system_instruction,
            response_schema=decision_response_schema(context.decision_contract),
            tools=tuple(item.to_model_definition() for item in context.mcp_tool_definitions),
        )
        call = record_provider_call(
            request,
            self.model_client.generate,
            lambda response: self.cost_model.cost_for(response.usage),
            lambda response: validate_model_response(response, request),
            self.mode,
            context.offset_ms,
        )
        self._next_turn += 1
        self._last_completion_ms = call.completion_offset_ms
        response = call.response
        responses = (response,) if response is not None else ()
        common = {
            "model_requests": (request,),
            "model_responses": responses,
            "stage_spans": (call.stage_span,),
            "cost": ExperimentCost(
                llm_cost_usd=call.cost_usd,
                unknown_charge_count=int(call.unknown_charge),
            ),
            "completion_offset_ms": call.completion_offset_ms,
            "component_version": self.version,
        }
        if call.failure is not None:
            self._finished = True
            return DecisionResult(decision=None, failure=call.failure, **common)
        try:
            validate_tool_round(
                response, round_number, self.max_tool_rounds, self._seen_call_ids,
            )
        except SchemaError as error:
            self._finished = True
            failure = RunFailure(
                call.stage_span.stage_id, "invalid_decision", type(error).__name__,
            )
            return DecisionResult(decision=None, failure=failure, **common)

        if response.status is ModelResponseStatus.REQUIRES_ACTION:
            self._seen_call_ids.update(item.call_id for item in response.tool_calls)
            self._pending_calls = response.tool_calls
            self._response_id = response.response_id
            self._model_call_id = response.call_id
            return DecisionResult(
                decision=None, mcp_tool_calls=response.tool_calls, **common,
            )

        try:
            parsed = parse_decision(
                response.normalized_output,
                context.run_id,
                response,
                context.case,
                context.enrichment_attempts,
                contract=context.decision_contract,
            )
        except SchemaError as error:
            self._finished = True
            failure = RunFailure(
                call.stage_span.stage_id, "invalid_decision", type(error).__name__,
            )
            return DecisionResult(decision=None, failure=failure, **common)
        if parsed.action_proposals or parsed.review_specs:
            self._finished = True
            failure = RunFailure(
                call.stage_span.stage_id,
                "assessment_output_contains_actions",
                "OutputContractError",
            )
            return DecisionResult(decision=None, failure=failure, **common)
        if self.decision_finalizer is not None:
            try:
                evidence_by_step = {
                    f"mcp-evidence-{index}": attempt
                    for index, attempt in enumerate(context.enrichment_attempts)
                }
                finalized = self.decision_finalizer(
                    parsed.decision,
                    PolicyContext(
                        context.case,
                        evidence_by_step,
                        logical_time=parsed.decision.created_at,
                    ),
                )
            except SchemaError as error:
                self._finished = True
                failure = RunFailure(
                    call.stage_span.stage_id,
                    "decision_finalization_error",
                    type(error).__name__,
                )
                return DecisionResult(decision=None, failure=failure, **common)
            self._finished = True
            return DecisionResult(
                decision=finalized.decision,
                action_proposals=finalized.action_proposals,
                review_specs=finalized.review_specs,
                **common,
            )
        self._finished = True
        return DecisionResult(
            decision=parsed.decision,
            action_proposals=parsed.action_proposals,
            review_specs=parsed.review_specs,
            **common,
        )

    def _validate_context(self, context: InvestigationContext) -> None:
        if not isinstance(context, InvestigationContext):
            raise WorkflowError("context must be an InvestigationContext value")
        if self._finished or context.turn_index != self._next_turn:
            raise WorkflowError("LLM investigation requires the next unused turn")
        if not context.mcp_tool_definitions:
            raise WorkflowError("LLM investigation requires configured MCP tools")
        if self._run_id is None:
            self._run_id = context.run_id
            self._started_at = context.started_at
            self._case_id = context.case.case_id
            self._sop_bundle = deepcopy(context.sop_bundle)
            self._decision_contract = deepcopy(context.decision_contract)
            self._tool_definitions = deepcopy(context.mcp_tool_definitions)
        elif (
            context.run_id != self._run_id
            or context.started_at != self._started_at
            or context.case.case_id != self._case_id
            or context.sop_bundle != self._sop_bundle
            or context.decision_contract != self._decision_contract
            or context.mcp_tool_definitions != self._tool_definitions
        ):
            raise WorkflowError("investigation context does not match the bound run")
        if context.offset_ms < self._last_completion_ms or context.logical_time != timestamp_at(
            context.started_at, context.offset_ms,
        ):
            raise WorkflowError("investigation clock does not match the run timeline")
        completed_ids = tuple(result.tool_call_id for result in context.mcp_tool_results)
        expected_ids = self._completed_call_ids + tuple(
            call.call_id for call in self._pending_calls
        )
        if completed_ids != expected_ids:
            raise WorkflowError("resumed MCP results do not match the issued calls")
        if context.previous_model_response_id != self._response_id:
            raise WorkflowError("resumed model response does not match the issued MCP calls")
        if context.previous_model_call_id != self._model_call_id:
            raise WorkflowError("resumed model call does not match the issued MCP calls")
        if tuple(result.enrichment_attempt for result in context.mcp_tool_results) != (
            context.enrichment_attempts
        ):
            raise WorkflowError("resumed enrichment differs from completed MCP results")
        self._completed_call_ids = completed_ids
        self._pending_calls = ()


def run_llm_only_investigation(
    experiment_input: ExperimentInput,
    model_client: ModelClient,
    analyst: ReviewResolver,
    investigation: InvestigationConfig,
    cost_model: LlmCostModel | None = None,
) -> TriageResult:
    """Run LLM-only triage through the shared investigation lifecycle.

    Args:
        experiment_input: Experiment configuration and synthetic case data.
        model_client: Provider adapter used for model requests.
        analyst: Resolver for any post-decision reviews.
        investigation: Pinned evidence acquisition limits and tool definitions.
        cost_model: Optional token pricing for the configured model.

    Returns:
        The terminal triage result with model, MCP, timing, and cost records.

    Raises:
        LlmDecisionError: The experiment arm or model configuration is invalid.
        WorkflowError: The experiment or investigation configuration is invalid.
    """
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm is not ExperimentArm.LLM_ONLY:
        raise LlmDecisionError("LLM investigation requires the LLM_ONLY experiment arm")
    model_reference = experiment_input.spec.configuration.llm_model
    if model_reference is None:
        raise LlmDecisionError("LLM-only configuration requires llm_model")
    if not isinstance(investigation, InvestigationConfig):
        raise WorkflowError("investigation must be an InvestigationConfig value")
    if not investigation.mcp_tool_definitions:
        raise LlmDecisionError("LLM investigation requires configured MCP tools")
    component = LlmOnlyInvestigationComponent(
        model_client, model_reference, experiment_input.spec.configuration.mode, cost_model,
    )
    return ExperimentRunner().run(
        experiment_input, component, analyst, investigation=investigation,
    )


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmDecisionError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise LlmDecisionError(f"{name} must not contain whitespace")
    return value
