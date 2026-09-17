"""Execute the mocked LLM-only experiment arm."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal

from .domain import ExperimentArm, SchemaError, to_dict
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
    LLM_DECISION_RESPONSE_SCHEMA,
    LlmCostModel,
    LlmDecisionError,
    decision_response_schema,
    decimal_string,
    parse_decision,
    timestamp_at,
    validate_model_response,
)
from .mcp import McpToolDefinition, McpToolResult, MockMcpServer
from .models import ModelClient, ModelRequest, ModelResponse, ModelResponseStatus
from .provider_calls import record_provider_call
from .trace import StageSpan


LLM_ONLY_RESPONSE_SCHEMA = LLM_DECISION_RESPONSE_SCHEMA
LlmOnlyError = LlmDecisionError


class LlmOnlyDecisionComponent:
    """Use a model and mocked MCP tools to produce a normalized decision."""

    def __init__(
        self,
        model_client: ModelClient,
        tool_definitions: tuple[McpToolDefinition, ...],
        cost_model: LlmCostModel | None = None,
        max_tool_rounds: int = 3,
        system_instruction: str = (
            "Investigate the alert and case using only the available tools. "
            "Return the required structured decision after investigation."
        ),
    ) -> None:
        if not callable(getattr(model_client, "generate", None)):
            raise LlmDecisionError("model_client must implement generate")
        if not tool_definitions:
            raise LlmDecisionError("tool_definitions must not be empty")
        names = tuple(definition.name for definition in tool_definitions)
        if len(names) != len(set(names)):
            raise LlmDecisionError("tool_definitions must have unique names")
        if not isinstance(max_tool_rounds, int) or isinstance(max_tool_rounds, bool):
            raise LlmDecisionError("max_tool_rounds must be a positive integer")
        if max_tool_rounds < 1:
            raise LlmDecisionError("max_tool_rounds must be a positive integer")
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise LlmDecisionError("system_instruction must be a non-empty string")
        self.model_client = model_client
        self.tool_definitions = tuple(tool_definitions)
        self.cost_model = cost_model or LlmCostModel()
        self.max_tool_rounds = max_tool_rounds
        self.system_instruction = system_instruction
        self.version = _require_identifier(
            getattr(model_client, "version", "unversioned-model-client"),
            "model client version",
        )

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Run model-directed enrichment and return the final normalized decision."""
        _validate_input(experiment_input)
        configuration = experiment_input.spec.configuration
        model_reference = configuration.llm_model
        if model_reference is None:
            raise LlmDecisionError("LLM-only configuration requires llm_model")
        server = MockMcpServer(
            definitions=self.tool_definitions,
            enrichment_fixtures=experiment_input.scenario.enrichment_fixtures,
            fault_schedule=experiment_input.scenario.fault_schedule,
            cache_mode=configuration.cache_mode,
            cache_seed=experiment_input.spec.cache_seed,
            cache_latency_ms=experiment_input.spec.cache_latency_ms,
            scenario_fingerprint=experiment_input.spec.scenario_ref.content_hash,
        )
        base_input = {"case": to_dict(experiment_input.scenario.case)}
        if experiment_input.sop_bundle is not None:
            base_input["sop"] = to_dict(experiment_input.sop_bundle)
        if experiment_input.decision_contract is not None:
            base_input["decision_contract"] = experiment_input.decision_contract.as_input()
        tool_results: list[McpToolResult] = []
        model_requests: list[ModelRequest] = []
        model_responses: list[ModelResponse] = []
        stage_spans: list[StageSpan] = []
        elapsed_ms = 0
        model_cost = Decimal(0)
        unknown_model_charges = 0
        response: ModelResponse | None = None
        tool_call_ids: set[str] = set()
        failure = None
        decision = None

        for round_number in range(self.max_tool_rounds + 1):
            call_id = (
                "llm-decision"
                if round_number == 0
                else f"llm-decision-round-{round_number}"
            )
            request = ModelRequest(
                run_id=experiment_input.spec.run_id,
                call_id=call_id,
                provider=model_reference.provider,
                model=model_reference.model,
                input=_model_input(base_input, tool_results, response),
                requested_at=timestamp_at(experiment_input.spec.started_at, elapsed_ms),
                system_instruction=self.system_instruction,
                response_schema=decision_response_schema(experiment_input.decision_contract),
                tools=server.model_tools(),
            )
            call = record_provider_call(
                request,
                self.model_client.generate,
                lambda response: self.cost_model.cost_for(response.usage),
                lambda response: validate_model_response(response, request),
                configuration.mode,
                elapsed_ms,
            )
            response = call.response
            model_requests.append(request)
            if response is not None:
                model_responses.append(response)
            stage_spans.append(call.stage_span)
            elapsed_ms = call.completion_offset_ms
            model_cost += Decimal(call.cost_usd)
            unknown_model_charges += int(call.unknown_charge)
            failure = call.failure
            if failure is not None:
                break
            try:
                _validate_round(response, round_number, self.max_tool_rounds, tool_call_ids)
            except SchemaError as error:
                failure = RunFailure(
                    call.stage_span.stage_id, "invalid_decision", type(error).__name__
                )
                break
            if response.status is ModelResponseStatus.COMPLETED:
                break
            tool_call_ids.update(tool_call.call_id for tool_call in response.tool_calls)
            for tool_call in response.tool_calls:
                try:
                    result = server.call(
                        experiment_input.spec.run_id,
                        tool_call,
                        timestamp_at(experiment_input.spec.started_at, elapsed_ms),
                    )
                except SchemaError as error:
                    span = StageSpan(f"mcp-{tool_call.call_id}", "mcp_tool", elapsed_ms, 0)
                    stage_spans.append(span)
                    failure = RunFailure(span.stage_id, "tool_error", type(error).__name__)
                    break
                tool_results.append(result)
                stage_spans.append(
                    StageSpan(
                        stage_id=f"mcp-{tool_call.call_id}",
                        kind="mcp_tool",
                        start_offset_ms=elapsed_ms,
                        duration_ms=result.enrichment_attempt.simulated_latency_ms,
                        record_ids=(result.enrichment_attempt.attempt_id,),
                    )
                )
                elapsed_ms += result.enrichment_attempt.simulated_latency_ms
            if failure is not None:
                break

        if failure is None:
            try:
                decision = parse_decision(
                    response.normalized_output,
                    experiment_input.spec.run_id,
                    response,
                    experiment_input.scenario,
                    tuple(server.history),
                    contract=experiment_input.decision_contract,
                )
            except SchemaError as error:
                failure = RunFailure(
                    stage_spans[-1].stage_id, "invalid_decision", type(error).__name__
                )
        enrichment_cost = sum(
            (
                Decimal(str(attempt.cost_usd))
                for attempt in server.history
                if attempt.cost_usd is not None
            ),
            Decimal(0),
        )
        unknown_enrichment_charges = sum(
            1 for attempt in server.history if attempt.cost_usd is None
        )
        return DecisionResult(
            decision=decision.decision if decision else None,
            action_proposals=decision.action_proposals if decision else (),
            review_specs=decision.review_specs if decision else (),
            enrichment_attempts=tuple(server.history),
            stage_spans=tuple(stage_spans),
            model_requests=tuple(model_requests),
            model_responses=tuple(model_responses),
            cost=ExperimentCost(
                enrichment_cost_usd=decimal_string(enrichment_cost),
                llm_cost_usd=decimal_string(model_cost),
                unknown_charge_count=unknown_enrichment_charges + unknown_model_charges,
            ),
            completion_offset_ms=elapsed_ms,
            component_version=self.version,
            failure=failure,
        )


def run_llm_only(
    experiment_input: ExperimentInput,
    model_client: ModelClient,
    tool_definitions: tuple[McpToolDefinition, ...],
    analyst: ReviewResolver,
    cost_model: LlmCostModel | None = None,
) -> TriageResult:
    """Run the mocked LLM-only arm through the shared experiment runner."""
    return ExperimentRunner().run(
        experiment_input,
        LlmOnlyDecisionComponent(model_client, tool_definitions, cost_model),
        analyst,
    )


def _model_input(
    base_input: dict[str, object],
    tool_results: list[McpToolResult],
    previous_response: ModelResponse | None,
) -> dict[str, object]:
    value = deepcopy(base_input)
    if previous_response is not None:
        value["previous_response_id"] = previous_response.response_id
    value["tool_results"] = [result.as_model_input() for result in tool_results]
    return value


def _validate_round(
    response: ModelResponse,
    round_number: int,
    max_tool_rounds: int,
    previous_tool_ids: set[str],
) -> None:
    if response.status is ModelResponseStatus.COMPLETED:
        if response.tool_calls:
            raise LlmDecisionError("completed model response must not contain tool calls")
        if response.normalized_output is None:
            raise LlmDecisionError("completed model response must contain structured output")
    elif response.status is not ModelResponseStatus.REQUIRES_ACTION:
        raise LlmDecisionError(
            f"model response ended with unsupported status {response.status.value}"
        )
    elif not response.tool_calls:
        raise LlmDecisionError("model response requires action but contains no tool calls")
    elif round_number == max_tool_rounds:
        raise LlmDecisionError("model exceeded max_tool_rounds")
    tool_ids = tuple(tool.call_id for tool in response.tool_calls)
    if len(tool_ids) != len(set(tool_ids)) or previous_tool_ids.intersection(tool_ids):
        raise LlmDecisionError("model reused a tool call ID")


def _validate_input(experiment_input: ExperimentInput) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm is not ExperimentArm.LLM_ONLY:
        raise LlmDecisionError(
            "LLM-only component requires the LLM_ONLY experiment arm"
        )


def _require_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmDecisionError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise LlmDecisionError(f"{name} must not contain whitespace")
    return value
