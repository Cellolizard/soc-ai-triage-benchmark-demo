"""Define provider-neutral records for typed decision evaluations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol

from .domain import SchemaError


class DecisionError(SchemaError):
    """Indicate an invalid decision record or service binding."""

    failure_code = "invalid_decision_record"


class DecisionService(str, Enum):
    """Identify the decision service independently of its model."""

    GOOGLE_DECISIONS = "google_decisions"
    TYPESAFE_SYSTEMONE = "typesafe_systemone"


class DecisionProviderError(DecisionError):
    """Describe a service failure with a local code and optional HTTP status."""

    def __init__(self, service: DecisionService, failure_code: str, status_code: int | None = None):
        """Record the service and sanitized failure details."""
        self.service = service
        self.failure_code = failure_code
        self.status_code = status_code
        status = "" if status_code is None else f" (HTTP {status_code})"
        super().__init__(f"{service.value}: {failure_code}{status}")


def _require_text(value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise DecisionError("Expected nonempty text")


def _timestamp(value: str) -> None:
    _require_text(value)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise DecisionError("Expected an ISO timestamp") from None
    if parsed.tzinfo is None:
        raise DecisionError("Expected a timezone")


def _counter(value: int) -> None:
    if type(value) is not int or value < 0:
        raise DecisionError("Expected a nonnegative integer")


def _probability(value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise DecisionError("Expected a probability between zero and one")


def _mapping(value: Mapping) -> dict:
    if not isinstance(value, Mapping):
        raise DecisionError("Expected a mapping")
    copied = dict(value)
    for key in copied:
        _require_text(key)
    return copied


def probability_tolerance(probabilities: Mapping[str, float]) -> float:
    """Allow one unit of display rounding for two-decimal provider examples."""
    if all(round(p, 2) == p for p in probabilities.values()):
        return 0.01 + 1e-12
    return 1e-6


def _distribution(values: Mapping[str, float]) -> dict[str, float]:
    probabilities = _mapping(values)
    for value in probabilities.values():
        _probability(value)
    if len(probabilities) < 2:
        raise DecisionError("Expected at least two probabilities")
    if abs(sum(probabilities.values()) - 1) > probability_tolerance(probabilities):
        raise DecisionError("Probabilities must sum to one")
    return probabilities


@dataclass(frozen=True, slots=True)
class NoulQuestion:
    """Ask whether a condition holds."""

    instructions: str
    true_description: str | None = None
    false_description: str | None = None
    type: str = field(default="noul", init=False)

    def __post_init__(self) -> None:
        _require_text(self.instructions)
        for value in (self.true_description, self.false_description):
            if value is not None and not isinstance(value, str):
                raise DecisionError("Expected a binary outcome description")


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    """Select one option from a named set."""

    instructions: str
    criteria: Mapping[str, str]
    type: str = field(default="choice", init=False)

    def __post_init__(self) -> None:
        _require_text(self.instructions)
        options = _mapping(self.criteria)
        if len(options) < 2 or not all(isinstance(v, str) for v in options.values()):
            raise DecisionError("Expected at least two options with string descriptions")
        object.__setattr__(self, "criteria", options)


@dataclass(frozen=True, slots=True)
class ScoreQuestion:
    """Rate the input against an ordered rubric."""

    instructions: str
    criteria: tuple[str, ...]
    type: str = field(default="score", init=False)

    def __post_init__(self) -> None:
        _require_text(self.instructions)
        if not isinstance(self.criteria, (list, tuple)) or len(self.criteria) < 2:
            raise DecisionError("Expected at least two ordered levels")
        for level in self.criteria:
            _require_text(level)
        object.__setattr__(self, "criteria", tuple(self.criteria))


Question = NoulQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True, slots=True)
class NoulAnswer:
    """Record the probability of yes and any reported confidence."""

    noul: float
    confidence: float | None = None
    type: str = field(default="noul", init=False)

    def __post_init__(self) -> None:
        _probability(self.noul)
        if self.confidence is not None:
            _probability(self.confidence)


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """Record the selected option and its outcome distribution."""

    choice: str
    probabilities: Mapping[str, float]
    confidence: float
    type: str = field(default="choice", init=False)

    def __post_init__(self) -> None:
        _require_text(self.choice)
        probabilities = _distribution(self.probabilities)
        if self.choice not in probabilities:
            raise DecisionError("Choice must identify an option in the distribution")
        _probability(self.confidence)
        object.__setattr__(self, "probabilities", probabilities)


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """Record a continuous score and its underlying rubric levels."""

    score: float
    legend: Mapping[str, str]
    probabilities: Mapping[str, float]
    confidence: float
    type: str = field(default="score", init=False)

    def __post_init__(self) -> None:
        probabilities = _distribution(self.probabilities)
        legend = _mapping(self.legend)
        indices = {str(i) for i in range(len(legend))}
        if legend.keys() != indices or legend.keys() != probabilities.keys():
            raise DecisionError("Expected matching zero-based rubric indices")
        for description in legend.values():
            _require_text(description)
        if type(self.score) not in (float, int) or not 0 <= self.score <= len(legend) - 1:
            raise DecisionError("Score must fall within rubric bounds")
        _probability(self.confidence)
        object.__setattr__(self, "legend", legend)
        object.__setattr__(self, "probabilities", probabilities)


Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True, slots=True)
class DecisionUsage:
    """Preserve the distinction between a reported zero and an absent counter."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    input_tokens_by_modality: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens, self.total_tokens):
            if value is not None:
                _counter(value)
        if self.input_tokens_by_modality is not None:
            counts = _mapping(self.input_tokens_by_modality)
            for value in counts.values():
                _counter(value)
            object.__setattr__(self, "input_tokens_by_modality", counts)


def _binding(service: DecisionService, call_id: str, model: str) -> None:
    if not isinstance(service, DecisionService):
        raise DecisionError("Expected a decision service")
    _require_text(call_id)
    _require_text(model)


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """Bind a shared evidence snapshot and question set to one local call."""

    run_id: str
    call_id: str
    requested_at: str
    service: DecisionService
    requested_model: str
    state: str | dict[str, Any] | list[Any]
    questions: Mapping[str, Question]

    def __post_init__(self) -> None:
        _binding(self.service, self.call_id, self.requested_model)
        _require_text(self.run_id)
        _timestamp(self.requested_at)
        questions = _mapping(self.questions)
        if not questions or not all(isinstance(q, Question) for q in questions.values()):
            raise DecisionError("Expected typed decision questions")
        if not isinstance(self.state, (str, dict, list)):
            raise DecisionError("Expected JSON text, object, or array state")
        try:
            state = json.loads(json.dumps(self.state, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            raise DecisionError("State must be JSON-compatible") from None
        if state != self.state:
            raise DecisionError("State must round-trip through JSON")
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "questions", deepcopy(questions))


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    """Record typed answers, reported metadata, and local timing."""

    call_id: str
    service: DecisionService
    requested_model: str
    received_at: str
    answers: Mapping[str, Answer]
    reported_model: str | None = None
    provider_response_id: str | None = None
    usage: DecisionUsage | None = None
    actual_latency_ms: int | None = None
    simulated_latency_ms: int = 0

    def __post_init__(self) -> None:
        _binding(self.service, self.call_id, self.requested_model)
        _timestamp(self.received_at)
        for value in (self.reported_model, self.provider_response_id):
            if value is not None:
                _require_text(value)
        _counter(self.simulated_latency_ms)
        if self.actual_latency_ms is not None:
            _counter(self.actual_latency_ms)
        if self.usage is not None and not isinstance(self.usage, DecisionUsage):
            raise DecisionError("Expected typed decision usage")
        answers = _mapping(self.answers)
        if not answers or not all(isinstance(a, Answer) for a in answers.values()):
            raise DecisionError("Expected typed decision answers")
        object.__setattr__(self, "answers", deepcopy(answers))


def validate_decision_response(response: DecisionResponse, request: DecisionRequest) -> None:
    """Check the adapter result before recording it.

    Raises:
        DecisionError: An argument has the wrong type or the result violates the request contract.
    """
    if not isinstance(request, DecisionRequest):
        raise DecisionError("Expected a typed decision request")
    if not isinstance(response, DecisionResponse):
        raise DecisionError("Expected a typed decision response")
    if (response.call_id, response.service, response.requested_model) != (
        request.call_id,
        request.service,
        request.requested_model,
    ):
        raise DecisionError("Response binding differs from request")
    if (
        response.service == DecisionService.GOOGLE_DECISIONS
        and response.usage is not None
        and response.usage.output_tokens not in (None, 0)
    ):
        raise DecisionError("Unexpected Google Decisions output token usage")
    if response.answers.keys() != request.questions.keys():
        raise DecisionError("Response question IDs differ from request")
    for key, question in request.questions.items():
        answer = response.answers[key]
        if answer.type != question.type:
            raise DecisionError("Response answer type differs from request")
        if isinstance(answer, ChoiceAnswer):
            if answer.probabilities.keys() != question.criteria.keys():
                raise DecisionError("Response options differ from request")
        if isinstance(answer, ScoreAnswer):
            expected = {str(i): level for i, level in enumerate(question.criteria)}
            if answer.legend != expected:
                raise DecisionError("Response rubric differs from request")


class DecisionClient(Protocol):
    """Evaluate one complete set of questions against shared evidence."""

    def evaluate(self, request: DecisionRequest) -> DecisionResponse:
        """Evaluate the request and return typed answers with reported metadata."""
