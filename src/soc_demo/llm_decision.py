"""Normalize structured decisions returned by model-backed experiment arms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .decision_contracts import DecisionContract
from .domain import (
    ActionProposal,
    ActionRisk,
    ActionTargetScope,
    AnalystTier,
    ArtifactRef,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    Judgment,
    Scenario,
)
from .errors import WorkflowError
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .models import (
    ModelRequest,
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
)


LLM_DECISION_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "judgments": {"type": "array"},
        "evidence_refs": {"type": "array"},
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


class LlmDecisionError(WorkflowError):
    """Raised when a model-backed decision cannot complete safely."""


@dataclass(frozen=True, slots=True)
class LlmCostModel:
    """Calculate model cost from provider-reported input and output tokens."""

    input_cost_per_1k_usd: Decimal | int | float | str | None = None
    output_cost_per_1k_usd: Decimal | int | float | str | None = None

    def __post_init__(self) -> None:
        _validate_rate_pair(
            self.input_cost_per_1k_usd, self.output_cost_per_1k_usd,
        )

    def cost_for(self, usage: ModelUsage) -> tuple[Decimal, bool]:
        """Return the known cost and whether token usage was incomplete."""
        if not isinstance(usage, ModelUsage):
            raise LlmDecisionError("usage must be a ModelUsage value")
        if self.input_cost_per_1k_usd is None:
            return Decimal(0), True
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


@dataclass(frozen=True, slots=True)
class ParsedDecision:
    """Contain normalized model output before shared-runner execution."""

    decision: DecisionRecord
    action_proposals: tuple[ActionProposal, ...]
    review_specs: tuple[ReviewSpec, ...]

    def __post_init__(self) -> None:
        PolicyResult(self.decision, self.action_proposals, self.review_specs)


def decision_response_schema(contract: DecisionContract | None) -> dict[str, Any]:
    """Return the model schema with any declared judgment contract applied."""
    schema = deepcopy(LLM_DECISION_RESPONSE_SCHEMA)
    if contract is not None:
        schema["properties"]["judgments"] = contract.judgments_schema()
    return schema


def parse_decision(
    normalized_output: NormalizedJsonOutput,
    run_id: str,
    response: ModelResponse,
    scenario: Scenario | Case,
    enrichment_attempts: tuple[EnrichmentAttempt, ...],
    *,
    contract: DecisionContract | None = None,
) -> ParsedDecision:
    """Parse and validate one model decision against available evidence.

    Args:
        normalized_output: Structured model output matching the response schema.
        run_id: Identifier used to create decision and proposal records.
        response: Model response that produced the normalized output.
        scenario: Source scenario or turn-visible case used for evidence validation.
        enrichment_attempts: Enrichment evidence available to the decision.
        contract: Optional decision contract to validate with the response.

    Returns:
        ParsedDecision: The validated decision, proposals, and review requests.

    Raises:
        LlmDecisionError: The output references unavailable evidence or is malformed.
    """
    if not isinstance(normalized_output, NormalizedJsonOutput):
        raise LlmDecisionError("normalized_output must be a NormalizedJsonOutput value")
    if not isinstance(response, ModelResponse):
        raise LlmDecisionError("response must be a ModelResponse value")
    value = normalized_output.value
    decision_id = f"decision-{run_id}"
    created_at = response.received_at
    judgments = _parse_judgments(value.get("judgments"), decision_id, created_at)
    evidence_refs = _parse_evidence_refs(value.get("evidence_refs", ()), "evidence_refs")
    proposals = _parse_proposals(value.get("action_proposals"), response, created_at)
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
    if isinstance(scenario, Scenario):
        case = scenario.case
    elif isinstance(scenario, Case):
        case = scenario
    else:
        raise LlmDecisionError("scenario must be a Scenario or available Case value")
    _validate_decision_evidence(case, decision, proposals, enrichment_attempts)
    if contract is not None:
        contract.validate(decision, case, enrichment_attempts, proposals)
    proposal_ids = {proposal.proposal_id for proposal in proposals}
    for review in reviews:
        if not set(review.proposal_ids).issubset(proposal_ids):
            raise LlmDecisionError("review references an unknown proposal")
    return ParsedDecision(decision, proposals, reviews)


def validate_model_response(response: ModelResponse, request: ModelRequest) -> None:
    """Validate that a model response matches its request identity."""
    if not isinstance(response, ModelResponse):
        raise LlmDecisionError("model_client.generate must return a ModelResponse value")
    if response.call_id != request.call_id:
        raise LlmDecisionError("model response call_id does not match the request")
    if response.provider != request.provider or response.model != request.model:
        raise LlmDecisionError(
            "model response provider or model does not match the request"
        )


def validate_tool_round(
    response: ModelResponse,
    round_number: int,
    max_tool_rounds: int,
    previous_tool_ids: set[str],
) -> None:
    """Validate a model response before accepting its decision or tool calls.

    Args:
        response: The normalized model response for the current request.
        round_number: The zero-based model turn number.
        max_tool_rounds: The maximum number of tool-call rounds allowed.
        previous_tool_ids: Tool call IDs returned by earlier model turns.

    Raises:
        LlmDecisionError: The response is incomplete or violates the tool protocol.
    """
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


def timestamp_at(value: str, offset_ms: int) -> str:
    """Return an ISO timestamp at a logical offset from a start time."""
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise LlmDecisionError("started_at must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise LlmDecisionError("started_at must include a timezone")
    if not isinstance(offset_ms, int) or isinstance(offset_ms, bool) or offset_ms < 0:
        raise LlmDecisionError("offset_ms must be a non-negative integer")
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()


def decimal_string(value: Decimal) -> str:
    """Return a decimal without insignificant trailing zeroes."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _validate_rate_pair(input_rate: object, output_rate: object) -> None:
    if (input_rate is None) != (output_rate is None):
        raise LlmDecisionError(
            "input and output prices must both be supplied or both be omitted"
        )
    if input_rate is not None:
        _decimal(input_rate, "input_cost_per_1k_usd")
        _decimal(output_rate, "output_cost_per_1k_usd")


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
                component=_require_text_value(item.get("component", "llm"), "component"),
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
            raise LlmDecisionError(
                f"action_proposals[{index}].risk is unsupported"
            ) from error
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
                target_scope=_parse_target_scope(
                    item.get("target_scope"), f"action_proposals[{index}].target_scope",
                ),
            )
        )
    return tuple(proposals)


def _parse_target_scope(value: Any, name: str) -> ActionTargetScope | None:
    if value is None:
        return None
    item = _require_mapping(value, name)
    if set(item) != {"message_id", "recipient_id"}:
        raise LlmDecisionError(f"{name} must contain only message_id and recipient_id")
    return ActionTargetScope(
        _require_text_value(item["message_id"], f"{name}.message_id"),
        _require_text_value(item["recipient_id"], f"{name}.recipient_id"),
    )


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
                raise LlmDecisionError("review step tier is unsupported") from error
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
    case: Case,
    decision: DecisionRecord,
    proposals: tuple[ActionProposal, ...],
    enrichment_attempts: tuple[EnrichmentAttempt, ...],
) -> None:
    known_ids = {case.case_id}
    known_ids.update(alert.alert_id for alert in case.alerts)
    known_ids.update(event.event_id for event in case.events)
    known_ids.update(entity.entity_id for entity in case.entities)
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
            raise LlmDecisionError(
                f"evidence reference {evidence_ref.reference_id} does not exist"
            )


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LlmDecisionError(f"{name} must be an object")
    return value


def _require_sequence(value: Any, name: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise LlmDecisionError(f"{name} must be an array")
    return value


def _require_text_value(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LlmDecisionError(f"{name} must be a non-empty string")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise LlmDecisionError(f"{name} must be a boolean")
    return value


def _require_nonnegative_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise LlmDecisionError(f"{name} must be a non-negative integer")
    return value


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise LlmDecisionError(f"{name} must be a number")
    return float(value)


def _optional_mapping(value: Any) -> Mapping[str, float]:
    if not isinstance(value, Mapping):
        raise LlmDecisionError("probabilities must be an object")
    result = {}
    for key, probability in value.items():
        if not isinstance(key, str):
            raise LlmDecisionError("probability labels must be strings")
        if not isinstance(probability, (int, float)) or isinstance(probability, bool):
            raise LlmDecisionError("probabilities must contain numbers")
        result[key] = float(probability)
    return result


def _decimal(value: Decimal | int | float | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise LlmDecisionError(f"{name} must be a finite non-negative decimal number")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise LlmDecisionError(
            f"{name} must be a finite non-negative decimal number"
        ) from error
    if not parsed.is_finite() or parsed < 0:
        raise LlmDecisionError(f"{name} must be a finite non-negative decimal number")
    return parsed
