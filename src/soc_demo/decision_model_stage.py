"""Evaluate routed questions and account for decision-service calls."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from .decision_call_records import DecisionCallRecord
from .decision_contracts import DecisionContract
from .decision_models import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionClient,
    DecisionProviderError,
    DecisionRequest,
    DecisionResponse,
    DecisionService,
    DecisionUsage,
    validate_decision_response,
)
from .domain import Judgment, RunMode, SchemaError
from .errors import WorkflowError
from .experiment import ExperimentInput
from .failures import RunFailure
from .llm_decision import timestamp_at
from .trace import StageSpan


@dataclass(frozen=True, slots=True)
class DecisionCostModel:
    """Calculate known charges from reported usage and explicit token prices."""

    input_cost_per_1k_usd: str | Decimal | None = None
    output_cost_per_1k_usd: str | Decimal | None = None

    def __post_init__(self) -> None:
        for value in (self.input_cost_per_1k_usd, self.output_cost_per_1k_usd):
            if value is not None:
                _rate(value)

    def cost_for(self, usage: DecisionUsage | None) -> tuple[Decimal, bool]:
        """Return the known subtotal and whether any charge remains unknown."""
        if usage is None:
            return Decimal(0), True
        known = Decimal(0)
        unknown = False
        for count, price in (
            (usage.input_tokens, self.input_cost_per_1k_usd),
            (usage.output_tokens, self.output_cost_per_1k_usd),
        ):
            if count is None or price is None:
                unknown = True
            else:
                known += Decimal(count) * _rate(price) / Decimal(1000)
        return known, unknown


def _rate(value) -> Decimal:
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as error:
        raise WorkflowError("decision token prices must be finite non-negative decimals") from error
    if not price.is_finite() or price < 0:
        raise WorkflowError("decision token prices must be finite non-negative decimals")
    return price


def record_decision_call(
    request: DecisionRequest,
    invoke: Callable[[DecisionRequest], DecisionResponse],
    prices: DecisionCostModel,
    mode: RunMode,
    start_offset_ms: int,
) -> DecisionCallRecord:
    """Record one decision request without substituting a provider identity."""
    started = time.monotonic()
    response = None
    failure_code = None
    exception_type = None
    duration = 0
    duration_known = False
    known_cost = Decimal(0)
    unknown_charge = True
    try:
        returned = invoke(deepcopy(request))
        try:
            validate_decision_response(returned, request)
        except SchemaError:
            failure_code = "invalid_response"
            exception_type = "ResponseContractError"
        else:
            response = deepcopy(returned)
            duration = response.simulated_latency_ms or response.actual_latency_ms or 0
            duration_known = True
            if mode is RunMode.LIVE:
                requested = datetime.fromisoformat(request.requested_at.replace("Z", "+00:00"))
                response = replace(
                    response,
                    received_at=(requested + timedelta(milliseconds=duration)).isoformat(),
                )
            known_cost, unknown_charge = prices.cost_for(response.usage)
    except (SchemaError, OSError) as error:
        failure_code = (
            error.failure_code if isinstance(error, DecisionProviderError) else "provider_error"
        )
        exception_type = type(error).__name__
    if not duration_known and mode is RunMode.LIVE:
        duration = max(0, round((time.monotonic() - started) * 1000))
        duration_known = True
    span = StageSpan(
        stage_id=f"{request.call_id}-{'failed' if failure_code else 'completed'}",
        kind="decision_model_call",
        start_offset_ms=start_offset_ms,
        duration_ms=duration,
        record_ids=(request.call_id,),
    )
    failure = (
        RunFailure(span.stage_id, failure_code, exception_type, duration_known)
        if failure_code is not None
        else None
    )
    cost_text = format(known_cost, "f")
    if "." in cost_text:
        cost_text = cost_text.rstrip("0").rstrip(".")
    return DecisionCallRecord(request, response, span, cost_text, unknown_charge, failure)


class DecisionModelStage:
    """Evaluate the contract questions assigned to one decision service."""

    def __init__(
        self,
        client: DecisionClient,
        contract: DecisionContract,
        cost_model: DecisionCostModel | None = None,
    ) -> None:
        if not callable(getattr(client, "evaluate", None)):
            raise WorkflowError("decision client must implement evaluate")
        if not isinstance(contract, DecisionContract):
            raise WorkflowError("decision stage requires a DecisionContract")
        self.client = client
        self.contract = deepcopy(contract)
        self.cost_model = cost_model or DecisionCostModel()
        self.version = getattr(client, "version", "decision-model-stage-v1")

    def evaluate(
        self,
        experiment_input: ExperimentInput,
        state: Mapping[str, Any],
        call_id: str,
        start_offset_ms: int,
    ) -> DecisionCallRecord:
        """Evaluate one question set over the complete shared SOP context."""
        binding = experiment_input.spec.configuration.settings.get("decision_model", {})
        if state.get("decision_contract") != self.contract.as_input():
            raise WorkflowError("decision stage must match the input contract")
        request = DecisionRequest(
            run_id=experiment_input.spec.run_id,
            call_id=call_id,
            requested_at=timestamp_at(experiment_input.spec.started_at, start_offset_ms),
            service=DecisionService(binding["service"]),
            requested_model=binding["model"],
            state=state,
            questions={
                question.question_id: ChoiceQuestion(
                    f"{self.contract.instructions}\n\n{question.prompt}",
                    question.choices,
                )
                for question in self.contract.questions
            },
        )
        return record_decision_call(
            request,
            self.client.evaluate,
            self.cost_model,
            experiment_input.spec.configuration.mode,
            start_offset_ms,
        )


def judgments_from_decision_response(
    contract: DecisionContract,
    response: DecisionResponse,
) -> tuple[Judgment, ...]:
    """Preserve the selected service's choices and confidence in contract order."""
    judgments = []
    if set(response.answers) != {question.question_id for question in contract.questions}:
        raise WorkflowError("decision response must answer exactly the assigned questions")
    for question in contract.questions:
        answer = response.answers[question.question_id]
        if not isinstance(answer, ChoiceAnswer) or answer.choice not in question.choices:
            raise WorkflowError("routed decision requires a permitted choice answer")
        if set(answer.probabilities) != set(question.choices):
            raise WorkflowError("decision probabilities must cover all contract choices")
        judgments.append(
            Judgment(
                judgment_id=f"judgment-{response.call_id}-{question.question_id}",
                question_id=question.question_id,
                value=answer.choice,
                component=f"{response.service.value}:{response.reported_model or response.requested_model}",
                created_at=response.received_at,
                confidence=answer.confidence,
                probabilities=answer.probabilities,
            )
        )
    return tuple(judgments)
