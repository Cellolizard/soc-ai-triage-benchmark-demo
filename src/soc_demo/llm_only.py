"""Execute the mocked LLM-only experiment arm."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .domain import (
    ActionProposal,
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    DecisionRecord,
    EvidenceRef,
    ExperimentArm,
    Judgment,
    ReviewOutcome,
    Scenario,
    to_dict,
)
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    ReviewSpec,
    ReviewResolver,
    ReviewStep,
    TriageResult,
)
from .mcp import McpToolDefinition, McpToolResult, MockMcpServer
from .models import (
    ModelClient,
    ModelRequest,
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from .trace import StageSpan


LLM_ONLY_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "judgments": {"type": "array"},
        "action_proposals": {"type": "array"},
        "reviews": {"type": "array"},
        "abstained": {"type": "boolean"},
        "escalated": {"type": "boolean"},
    },
    "required": [
        "judgments",
        "action_proposals",
        "reviews",
        "abstained",
        "escalated",
    ],
    "additionalProperties": False,
}


class LlmOnlyError(WorkflowError):
    """Raised when the mocked LLM-only arm cannot complete safely."""


@dataclass(frozen=True, slots=True)
class LlmCostModel:
    """Calculate model cost from provider-reported input and output tokens."""

    input_cost_per_1k_usd: Decimal | int | float | str = 0
    output_cost_per_1k_usd: Decimal | int | float | str = 0

    def __post_init__(self) -> None:
        _decimal(self.input_cost_per_1k_usd, "input_cost_per_1k_usd")
        _decimal(self.output_cost_per_1k_usd, "output_cost_per_1k_usd")

    def cost_for(self, usage: ModelUsage) -> tuple[Decimal, bool]:
        """Return the known cost and whether token usage was incomplete."""
        if not isinstance(usage, ModelUsage):
            raise LlmOnlyError("usage must be a ModelUsage value")
        if usage.input_tokens is None or usage.output_tokens is None:
            return Decimal(0), True
        cost = (
            Decimal(usage.input_tokens)
            * _decimal(self.input_cost_per_1k_usd, "input_cost_per_1k_usd")
            / Decimal(1000)
        ) + (
            Decimal(usage.output_tokens)
            * _decimal(self.output_cost_per_1k_usd, "output_cost_per_1k_usd")
            / Decimal(1000)
        )
        return cost, False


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
            raise LlmOnlyError("model_client must implement generate")
        if not tool_definitions:
            raise LlmOnlyError("tool_definitions must not be empty")
        names = tuple(definition.name for definition in tool_definitions)
        if len(names) != len(set(names)):
            raise LlmOnlyError("tool_definitions must have unique names")
        if not isinstance(max_tool_rounds, int) or isinstance(max_tool_rounds, bool):
            raise LlmOnlyError("max_tool_rounds must be a positive integer")
        if max_tool_rounds < 1:
            raise LlmOnlyError("max_tool_rounds must be a positive integer")
        if not isinstance(system_instruction, str) or not system_instruction.strip():
            raise LlmOnlyError("system_instruction must be a non-empty string")
        self.model_client = model_client
        self.tool_definitions = tuple(tool_definitions)
        self.cost_model = cost_model or LlmCostModel()
        self.max_tool_rounds = max_tool_rounds
        self.system_instruction = system_instruction
        self.version = _require_identifier_value(
            getattr(model_client, "version", "unversioned-model-client"),
            "model client version",
        )

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        """Run model-directed enrichment and return the final normalized decision."""
        _validate_input(experiment_input)
        configuration = experiment_input.spec.configuration
        model_reference = configuration.llm_model
        if model_reference is None:
            raise LlmOnlyError("LLM-only configuration requires llm_model")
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
        tool_results: list[McpToolResult] = []
        model_requests: list[ModelRequest] = []
        model_responses: list[ModelResponse] = []
        stage_spans: list[StageSpan] = []
        elapsed_ms = 0
        model_cost = Decimal(0)
        unknown_model_charges = 0
        response: ModelResponse | None = None

        for round_number in range(self.max_tool_rounds + 1):
            call_id = "llm-decision" if round_number == 0 else f"llm-decision-round-{round_number}"
            request_input = _model_input(base_input, tool_results, response)
            request = ModelRequest(
                run_id=experiment_input.spec.run_id,
                call_id=call_id,
                provider=model_reference.provider,
                model=model_reference.model,
                input=request_input,
                requested_at=_timestamp_at(experiment_input.spec.started_at, elapsed_ms),
                system_instruction=self.system_instruction,
                response_schema=LLM_ONLY_RESPONSE_SCHEMA,
                tools=server.model_tools(),
            )
            response = self.model_client.generate(request)
            _validate_response(response, request)
            model_requests.append(request)
            model_responses.append(response)
            stage_spans.append(
                StageSpan(
                    stage_id=f"model-{response.response_id}",
                    kind="llm_call",
                    start_offset_ms=elapsed_ms,
                    duration_ms=response.simulated_latency_ms,
                    record_ids=(response.response_id,),
                )
            )
            elapsed_ms += response.simulated_latency_ms
            response_cost, unknown = self.cost_model.cost_for(response.usage)
            model_cost += response_cost
            unknown_model_charges += int(unknown)

            if response.status is ModelResponseStatus.COMPLETED:
                if response.tool_calls:
                    raise LlmOnlyError("completed model response must not contain tool calls")
                if response.normalized_output is None:
                    raise LlmOnlyError("completed model response must contain structured output")
                break
            if response.status is not ModelResponseStatus.REQUIRES_ACTION:
                raise LlmOnlyError(
                    f"model response ended with unsupported status {response.status.value}"
                )
            if not response.tool_calls:
                raise LlmOnlyError("model response requires action but contains no tool calls")
            if round_number == self.max_tool_rounds:
                raise LlmOnlyError("model exceeded max_tool_rounds")
            for tool_call in response.tool_calls:
                result = server.call(
                    experiment_input.spec.run_id,
                    tool_call,
                    _timestamp_at(experiment_input.spec.started_at, elapsed_ms),
                )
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
        else:
            raise LlmOnlyError("model did not produce a completed response")

        if response is None or response.normalized_output is None:
            raise LlmOnlyError("model did not produce a completed structured response")
        decision = _parse_decision(
            response.normalized_output,
            experiment_input.spec.run_id,
            response,
            experiment_input.scenario,
            tuple(server.history),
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
            decision=decision.decision,
            action_proposals=decision.action_proposals,
            review_specs=decision.review_specs,
            enrichment_attempts=tuple(server.history),
            stage_spans=tuple(stage_spans),
            model_requests=tuple(model_requests),
            model_responses=tuple(model_responses),
            cost=ExperimentCost(
                enrichment_cost_usd=_decimal_string(enrichment_cost),
                llm_cost_usd=_decimal_string(model_cost),
                unknown_charge_count=unknown_enrichment_charges + unknown_model_charges,
            ),
            completion_offset_ms=elapsed_ms,
            component_version=str(self.version),
        )


@dataclass(frozen=True, slots=True)
class _ParsedDecision:
    """Contain parser output before it enters the shared decision contract."""

    decision: DecisionRecord
    action_proposals: tuple[ActionProposal, ...]
    review_specs: tuple[ReviewSpec, ...]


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


def _parse_decision(
    normalized_output: NormalizedJsonOutput,
    run_id: str,
    response: ModelResponse,
    scenario: Scenario,
    enrichment_attempts: tuple[Any, ...],
) -> _ParsedDecision:
    value = normalized_output.value
    decision_id = f"decision-{run_id}"
    created_at = response.received_at
    judgments = _parse_judgments(value.get("judgments"), decision_id, created_at)
    evidence_refs = _parse_evidence_refs(value.get("evidence_refs", ()), "evidence_refs")
    proposals = _parse_proposals(
        value.get("action_proposals"),
        response,
        created_at,
    )
    reviews = _parse_reviews(value.get("reviews"))
    decision = DecisionRecord(
        decision_id=decision_id,
        component=f"{response.provider}:{response.model}",
        created_at=created_at,
        judgments=judgments,
        proposed_action_ids=tuple(proposal.proposal_id for proposal in proposals),
        evidence_refs=evidence_refs,
        abstained=_require_bool(value.get("abstained"), "abstained"),
        escalated=_require_bool(value.get("escalated"), "escalated"),
    )
    _validate_decision_evidence(
        scenario,
        decision,
        proposals,
        enrichment_attempts,
    )
    proposal_ids = {proposal.proposal_id for proposal in proposals}
    for review in reviews:
        if not set(review.proposal_ids).issubset(proposal_ids):
            raise LlmOnlyError("review references an unknown proposal")
    return _ParsedDecision(decision, proposals, reviews)


def _parse_judgments(
    value: Any,
    decision_id: str,
    created_at: str,
) -> tuple[Judgment, ...]:
    entries = _require_sequence(value, "judgments")
    judgments = []
    for index, entry in enumerate(entries):
        item = _require_mapping(entry, f"judgments[{index}]")
        judgments.append(
            Judgment(
                judgment_id=_require_text_value(
                    item.get("judgment_id", f"{decision_id}-judgment-{index}"),
                    "judgment_id",
                ),
                question_id=_require_text_value(item.get("question_id"), "question_id"),
                value=_require_text_value(item.get("value"), "value"),
                component=_require_text_value(
                    item.get("component", "llm"), "component"
                ),
                created_at=_require_text_value(item.get("created_at", created_at), "created_at"),
                confidence=_optional_float(item.get("confidence"), "confidence"),
                probabilities=_optional_mapping(item.get("probabilities", {})),
                evidence_refs=_parse_evidence_refs(
                    item.get("evidence_refs", ()),
                    f"judgments[{index}].evidence_refs",
                ),
            )
        )
    return tuple(judgments)


def _parse_proposals(
    value: Any,
    response: ModelResponse,
    created_at: str,
) -> tuple[ActionProposal, ...]:
    entries = _require_sequence(value, "action_proposals")
    proposals = []
    for index, entry in enumerate(entries):
        item = _require_mapping(entry, f"action_proposals[{index}]")
        risk_value = _require_text_value(item.get("risk"), "risk")
        try:
            risk = ActionRisk(risk_value)
        except ValueError as error:
            raise LlmOnlyError(f"action_proposals[{index}].risk is unsupported") from error
        proposals.append(
            ActionProposal(
                proposal_id=_require_text_value(item.get("proposal_id"), "proposal_id"),
                action_name=_require_text_value(item.get("action_name"), "action_name"),
                target=_require_text_value(item.get("target"), "target"),
                risk=risk,
                requires_approval=_require_bool(
                    item.get("requires_approval"), "requires_approval"
                ),
                proposed_by=_require_text_value(
                    item.get("proposed_by", f"{response.provider}:{response.model}"),
                    "proposed_by",
                ),
                created_at=created_at,
                evidence_refs=_parse_evidence_refs(
                    item.get("evidence_refs", ()),
                    f"action_proposals[{index}].evidence_refs",
                ),
            )
        )
    return tuple(proposals)


def _parse_reviews(value: Any) -> tuple[ReviewSpec, ...]:
    entries = _require_sequence(value, "reviews")
    reviews = []
    for index, entry in enumerate(entries):
        item = _require_mapping(entry, f"reviews[{index}]")
        step_entries = _require_sequence(item.get("steps"), f"reviews[{index}].steps")
        steps = []
        for step_index, step_entry in enumerate(step_entries):
            step = _require_mapping(
                step_entry,
                f"reviews[{index}].steps[{step_index}]",
            )
            tier_value = _require_text_value(step.get("tier"), "tier")
            try:
                tier = AnalystTier(tier_value)
            except ValueError as error:
                raise LlmOnlyError("review step tier is unsupported") from error
            steps.append(
                ReviewStep(
                    tier=tier,
                    queue_delay_ms=_require_nonnegative_int(
                        step.get("queue_delay_ms"), "queue_delay_ms"
                    ),
                    active_handling_time_ms=_require_nonnegative_int(
                        step.get("active_handling_time_ms"), "active_handling_time_ms"
                    ),
                )
            )
        reviews.append(
            ReviewSpec(
                review_id=_require_text_value(item.get("review_id"), "review_id"),
                reason=_require_text_value(item.get("reason"), "reason"),
                permitted_responses=tuple(
                    _require_text_value(response, "permitted response")
                    for response in _require_sequence(
                        item.get("permitted_responses"),
                        "permitted_responses",
                    )
                ),
                steps=tuple(steps),
                proposal_ids=tuple(
                    _require_text_value(proposal_id, "proposal_id")
                    for proposal_id in _require_sequence(
                        item.get("proposal_ids", ()),
                        "proposal_ids",
                    )
                ),
                requirement_refs=_parse_artifact_refs(
                    item.get("requirement_refs", ()),
                    f"reviews[{index}].requirement_refs",
                ),
            )
        )
    return tuple(reviews)


def _parse_evidence_refs(value: Any, name: str) -> tuple[EvidenceRef, ...]:
    entries = _require_sequence(value, name)
    refs = []
    for index, entry in enumerate(entries):
        item = _require_mapping(entry, f"{name}[{index}]")
        refs.append(
            EvidenceRef(
                source_type=_require_text_value(item.get("source_type"), "source_type"),
                reference_id=_require_text_value(item.get("reference_id"), "reference_id"),
            )
        )
    return tuple(refs)


def _parse_artifact_refs(value: Any, name: str) -> tuple[ArtifactRef, ...]:
    entries = _require_sequence(value, name)
    refs = []
    for index, entry in enumerate(entries):
        item = _require_mapping(entry, f"{name}[{index}]")
        refs.append(
            ArtifactRef(
                artifact_id=_require_text_value(item.get("artifact_id"), "artifact_id"),
                version=_require_text_value(item.get("version"), "version"),
                content_hash=_require_text_value(item.get("content_hash"), "content_hash"),
            )
        )
    return tuple(refs)


def _validate_decision_evidence(
    scenario: Scenario,
    decision: DecisionRecord,
    proposals: tuple[ActionProposal, ...],
    enrichment_attempts: tuple[Any, ...],
) -> None:
    known_ids = {scenario.case.case_id}
    known_ids.update(alert.alert_id for alert in scenario.case.alerts)
    known_ids.update(event.event_id for event in scenario.case.events)
    known_ids.update(entity.entity_id for entity in scenario.case.entities)
    known_ids.update(attempt.attempt_id for attempt in enrichment_attempts)
    refs = list(decision.evidence_refs)
    refs.extend(
        evidence_ref
        for judgment in decision.judgments
        for evidence_ref in judgment.evidence_refs
    )
    refs.extend(
        evidence_ref
        for proposal in proposals
        for evidence_ref in proposal.evidence_refs
    )
    for evidence_ref in refs:
        if evidence_ref.reference_id not in known_ids:
            raise LlmOnlyError(
                f"evidence reference {evidence_ref.reference_id} does not exist"
            )


def _model_input(
    base_input: Mapping[str, Any],
    tool_results: Sequence[McpToolResult],
    previous_response: ModelResponse | None,
) -> dict[str, Any]:
    value = deepcopy(dict(base_input))
    if previous_response is not None:
        value["previous_response_id"] = previous_response.response_id
    value["tool_results"] = [result.as_model_input() for result in tool_results]
    return value


def _validate_response(response: ModelResponse, request: ModelRequest) -> None:
    if not isinstance(response, ModelResponse):
        raise LlmOnlyError("model_client.generate must return a ModelResponse value")
    if response.call_id != request.call_id:
        raise LlmOnlyError("model response call_id does not match the request")
    if response.provider != request.provider or response.model != request.model:
        raise LlmOnlyError("model response provider or model does not match the request")


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LlmOnlyError(f"{name} must be an object")
    return value


def _require_sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise LlmOnlyError(f"{name} must be an array")
    return value


def _require_text_value(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmOnlyError(f"{name} must be a non-empty string")
    return value


def _require_identifier_value(value: Any, name: str) -> str:
    text = _require_text_value(value, name)
    if any(character.isspace() for character in text):
        raise LlmOnlyError(f"{name} must not contain whitespace")
    return text


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise LlmOnlyError(f"{name} must be a boolean")
    return value


def _require_nonnegative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise LlmOnlyError(f"{name} must be a non-negative integer")
    return value


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise LlmOnlyError(f"{name} must be a number")
    return float(value)


def _optional_mapping(value: Any) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise LlmOnlyError("probabilities must be an object")
    result = {}
    for key, probability in value.items():
        if not isinstance(key, str):
            raise LlmOnlyError("probability labels must be strings")
        if not isinstance(probability, (int, float)) or isinstance(probability, bool):
            raise LlmOnlyError("probabilities must contain numbers")
        result[key] = float(probability)
    return result


def _validate_input(experiment_input: ExperimentInput) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise LlmOnlyError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm is not ExperimentArm.LLM_ONLY:
        raise LlmOnlyError("LLM-only component requires the LLM_ONLY experiment arm")


def _timestamp_at(value: str, offset_ms: int) -> str:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise LlmOnlyError("started_at must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise LlmOnlyError("started_at must include a timezone")
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()


def _decimal(value: Decimal | int | float | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise LlmOnlyError(f"{name} must be a finite non-negative decimal number")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise LlmOnlyError(f"{name} must be a finite non-negative decimal number") from error
    if not parsed.is_finite() or parsed < 0:
        raise LlmOnlyError(f"{name} must be a finite non-negative decimal number")
    return parsed


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"
