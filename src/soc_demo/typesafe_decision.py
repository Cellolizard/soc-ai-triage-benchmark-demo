"""Execute TypeSafe decision stages for experiment arms."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from .errors import WorkflowError
from .experiment import ExperimentInput
from .trace import StageSpan
from .typesafe import (
    TypeSafeClient,
    TypeSafeError,
    TypeSafeQuestion,
    TypeSafeRequest,
    TypeSafeResponse,
    TypeSafeUsage,
)


class TypeSafeQuestionPlanner(Protocol):
    """Define the questions for one TypeSafe evaluation state."""

    def plan(self, state: Mapping[str, Any]) -> Mapping[str, TypeSafeQuestion]:
        """Return the typed questions to evaluate against the state."""


@dataclass(frozen=True, slots=True)
class TypeSafeCostModel:
    """Calculate TypeSafe cost from reported token usage."""

    input_cost_per_1k_usd: Decimal | int | float | str = 0
    output_cost_per_1k_usd: Decimal | int | float | str = 0

    def __post_init__(self) -> None:
        _decimal(self.input_cost_per_1k_usd, "input_cost_per_1k_usd")
        _decimal(self.output_cost_per_1k_usd, "output_cost_per_1k_usd")

    def cost_for(self, usage: TypeSafeUsage) -> tuple[Decimal, bool]:
        """Return the known cost and whether token usage was incomplete."""
        if not isinstance(usage, TypeSafeUsage):
            raise WorkflowError("usage must be a TypeSafeUsage value")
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
class TypeSafeStageResult:
    """Contain the request, response, timing, and cost for one stage."""

    request: TypeSafeRequest
    response: TypeSafeResponse
    stage_span: StageSpan
    cost_usd: str
    unknown_charge: bool
    completion_offset_ms: int


class TypeSafeDecisionStage:
    """Run one TypeSafe question set against a structured state."""

    def __init__(
        self,
        client: TypeSafeClient,
        question_planner: TypeSafeQuestionPlanner,
        cost_model: TypeSafeCostModel | None = None,
        version: str | None = None,
    ) -> None:
        if not callable(getattr(client, "evaluate", None)):
            raise TypeSafeError("client must implement evaluate")
        if not callable(getattr(question_planner, "plan", None)):
            raise TypeSafeError("question_planner must implement plan")
        self.client = client
        self.question_planner = question_planner
        self.cost_model = cost_model or TypeSafeCostModel()
        self.version = _require_identifier(
            version or getattr(client, "version", "unversioned-typesafe-client"),
            "version",
        )

    def evaluate(
        self,
        experiment_input: ExperimentInput,
        state: Mapping[str, Any],
        call_id: str,
        start_offset_ms: int,
    ) -> TypeSafeStageResult:
        """Evaluate the planned questions and record their timing and cost."""
        if not isinstance(experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        _require_identifier(call_id, "call_id")
        _require_nonnegative_integer(start_offset_ms, "start_offset_ms")
        model_reference = experiment_input.spec.configuration.typesafe_model
        if model_reference is None:
            raise TypeSafeError("TypeSafe configuration requires typesafe_model")
        questions = self.question_planner.plan(state)
        request = TypeSafeRequest(
            run_id=experiment_input.spec.run_id,
            call_id=call_id,
            model=model_reference.model,
            state=state,
            questions=questions,
            requested_at=_timestamp_at(
                experiment_input.spec.started_at,
                start_offset_ms,
            ),
        )
        response = self.client.evaluate(request)
        if not isinstance(response, TypeSafeResponse):
            raise TypeSafeError("client.evaluate must return a TypeSafeResponse value")
        if response.call_id != request.call_id:
            raise TypeSafeError("TypeSafe response call_id does not match the request")
        latency_ms = response.simulated_latency_ms
        if latency_ms == 0 and response.actual_latency_ms is not None:
            latency_ms = response.actual_latency_ms
        cost, unknown_charge = self.cost_model.cost_for(response.usage)
        stage_span = StageSpan(
            stage_id=f"{call_id}-{response.response_id}",
            kind="typesafe_call",
            start_offset_ms=start_offset_ms,
            duration_ms=latency_ms,
            record_ids=(response.response_id,),
        )
        return TypeSafeStageResult(
            request=request,
            response=response,
            stage_span=stage_span,
            cost_usd=_decimal_string(cost),
            unknown_charge=unknown_charge,
            completion_offset_ms=start_offset_ms + latency_ms,
        )


def _timestamp_at(value: str, offset_ms: int) -> str:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise WorkflowError("started_at must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise WorkflowError("started_at must include a timezone")
    return (
        timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)
    ).isoformat()


def _decimal(value: Decimal | int | float | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise WorkflowError(f"{name} must be a finite non-negative decimal number")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise WorkflowError(
            f"{name} must be a finite non-negative decimal number"
        ) from error
    if not parsed.is_finite() or parsed < 0:
        raise WorkflowError(f"{name} must be a finite non-negative decimal number")
    return parsed


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _require_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeSafeError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise TypeSafeError(f"{name} must not contain whitespace")
    return value


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TypeSafeError(f"{name} must be a non-negative integer")
