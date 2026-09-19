"""Define TypeSafe System One contracts and the HTTP adapter."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, TypeAlias

from .domain import SchemaError
from .http_transport import UrllibJsonTransport
from .models import JsonTransport, ModelError


class TypeSafeError(SchemaError):
    """Raised when a TypeSafe request or response is invalid."""


class TypeSafeProviderError(TypeSafeError):
    """Describe a rejected provider request without retaining its response body."""

    def __init__(self, status_code: int, provider_code: str | None = None) -> None:
        self.failure_code = (
            "provider_max_tokens_exceeded"
            if provider_code == "max_tokens_exceeded"
            else "provider_http_error"
        )
        super().__init__(f"TypeSafe request failed with HTTP {status_code}: {self.failure_code}")


class TypeSafeQuestionType(str, Enum):
    """Identify the supported TypeSafe question primitives."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


@dataclass(frozen=True, slots=True)
class _QuestionBase:
    instructions: Any

    def __post_init__(self) -> None:
        copied = _copy_json_value(self.instructions, "instructions")
        if not isinstance(copied, (str, Mapping, list)):
            raise TypeSafeError("instructions must be a string, object, or array")
        object.__setattr__(self, "instructions", copied)

    def _payload(self, question_type: str) -> dict[str, Any]:
        return {"type": question_type, "instructions": deepcopy(self.instructions)}


@dataclass(frozen=True, slots=True)
class NoulQuestion(_QuestionBase):
    """Define a TypeSafe yes-or-no question."""

    criteria: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.criteria is None:
            return
        copied = _copy_json_object(self.criteria, "criteria")
        if set(copied) - {"true", "false"}:
            raise TypeSafeError("Noul criteria keys must be true or false")
        for value in copied.values():
            if not isinstance(value, str) or not value.strip():
                raise TypeSafeError("Noul criteria values must be non-empty strings")
        object.__setattr__(self, "criteria", copied)

    def to_payload(self) -> dict[str, Any]:
        """Return the HTTP representation of the question."""
        payload = self._payload(TypeSafeQuestionType.NOUL)
        if self.criteria is not None:
            payload["criteria"] = deepcopy(dict(self.criteria))
        return payload


@dataclass(frozen=True, slots=True)
class ChoiceQuestion(_QuestionBase):
    """Define a TypeSafe choice question."""

    criteria: Mapping[str, str | None]

    def __post_init__(self) -> None:
        super().__post_init__()
        copied = _copy_json_object(self.criteria, "criteria")
        if len(copied) < 2:
            raise TypeSafeError("Choice criteria must contain at least two options")
        for key, value in copied.items():
            _require_identifier(key, "choice option")
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise TypeSafeError("Choice criteria values must be strings or null")
        object.__setattr__(self, "criteria", copied)

    def to_payload(self) -> dict[str, Any]:
        """Return the HTTP representation of the question."""
        payload = self._payload(TypeSafeQuestionType.CHOICE)
        payload["criteria"] = deepcopy(dict(self.criteria))
        return payload


@dataclass(frozen=True, slots=True)
class ScoreQuestion(_QuestionBase):
    """Define a TypeSafe ordered-rubric question."""

    criteria: tuple[str, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.criteria, (str, bytes)):
            raise TypeSafeError("Score criteria must be an ordered sequence")
        try:
            copied = tuple(self.criteria)
        except TypeError as error:
            raise TypeSafeError("Score criteria must be an ordered sequence") from error
        if len(copied) < 2:
            raise TypeSafeError("Score criteria must contain at least two levels")
        for value in copied:
            if not isinstance(value, str) or not value.strip():
                raise TypeSafeError("Score criteria values must be non-empty strings")
        object.__setattr__(self, "criteria", copied)

    def to_payload(self) -> dict[str, Any]:
        """Return the HTTP representation of the question."""
        payload = self._payload(TypeSafeQuestionType.SCORE)
        payload["criteria"] = list(self.criteria)
        return payload


TypeSafeQuestion: TypeAlias = NoulQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True, slots=True)
class TypeSafeRequest:
    """Contain one System One evaluation request."""

    run_id: str
    call_id: str
    model: str
    state: str | Mapping[str, Any] | list[Any]
    questions: Mapping[str, TypeSafeQuestion]
    requested_at: str

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("call_id", self.call_id),
            ("model", self.model),
        ):
            _require_identifier(value, name)
        _require_timestamp(self.requested_at, "requested_at")
        copied_state = _copy_json_value(self.state, "state")
        if not isinstance(copied_state, (str, Mapping, list)):
            raise TypeSafeError("state must be a string, object, or array")
        object.__setattr__(self, "state", copied_state)
        copied_questions = _copy_questions(self.questions)
        object.__setattr__(self, "questions", copied_questions)

    def to_payload(self) -> dict[str, Any]:
        """Return the HTTP representation of the request."""
        return {
            "state": deepcopy(self.state),
            "model": self.model,
            "questions": {
                question_id: question.to_payload()
                for question_id, question in self.questions.items()
            },
        }


@dataclass(frozen=True, slots=True)
class TypeSafeUsage:
    """Record token usage returned by TypeSafe."""

    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        _require_nonnegative_integer(self.input_tokens, "input_tokens")
        _require_nonnegative_integer(self.output_tokens, "output_tokens")


@dataclass(frozen=True, slots=True)
class NoulAnswer:
    """Contain a normalized TypeSafe Noul answer."""

    noul: float

    def __post_init__(self) -> None:
        _require_probability(self.noul, "noul")


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """Contain a normalized TypeSafe Choice answer."""

    choice: str
    probabilities: Mapping[str, float]
    confidence: float

    def __post_init__(self) -> None:
        _require_identifier(self.choice, "choice")
        copied = _normalize_probabilities(self.probabilities)
        if self.choice not in copied:
            raise TypeSafeError("choice must be present in probabilities")
        _require_probability(self.confidence, "confidence")
        object.__setattr__(self, "probabilities", copied)


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """Contain a normalized TypeSafe Score answer."""

    score: float
    legend: Mapping[str, str]
    probabilities: Mapping[str, float]
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.score, (int, float)) or isinstance(self.score, bool):
            raise TypeSafeError("score must be a number")
        if not math.isfinite(self.score):
            raise TypeSafeError("score must be finite")
        copied_legend = _copy_json_object(self.legend, "legend")
        for key, value in copied_legend.items():
            if not isinstance(key, str) or not key.isdigit():
                raise TypeSafeError("Score legend keys must be numeric strings")
            if not isinstance(value, str) or not value.strip():
                raise TypeSafeError("Score legend values must be non-empty strings")
        copied_probabilities = _normalize_probabilities(self.probabilities)
        if set(copied_legend) != set(copied_probabilities):
            raise TypeSafeError("Score legend and probabilities must use the same levels")
        _require_probability(self.confidence, "confidence")
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "legend", copied_legend)
        object.__setattr__(self, "probabilities", copied_probabilities)


TypeSafeAnswer: TypeAlias = NoulAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True, slots=True)
class TypeSafeResponse:
    """Contain one normalized System One response."""

    call_id: str
    response_id: str
    model: str
    answers: Mapping[str, TypeSafeAnswer]
    usage: TypeSafeUsage
    received_at: str
    actual_latency_ms: int | None = None
    raw_response: Mapping[str, Any] = field(default_factory=dict)
    simulated_latency_ms: int = 0

    def __post_init__(self) -> None:
        for name, value in (
            ("call_id", self.call_id),
            ("response_id", self.response_id),
            ("model", self.model),
        ):
            _require_identifier(value, name)
        copied_answers = _copy_answers(self.answers)
        object.__setattr__(self, "answers", copied_answers)
        if not isinstance(self.usage, TypeSafeUsage):
            raise TypeSafeError("usage must be a TypeSafeUsage value")
        _require_timestamp(self.received_at, "received_at")
        _require_nonnegative_integer(self.simulated_latency_ms, "simulated_latency_ms")
        if self.actual_latency_ms is not None:
            _require_nonnegative_integer(self.actual_latency_ms, "actual_latency_ms")
        object.__setattr__(
            self,
            "raw_response",
            _copy_json_object(self.raw_response, "raw_response"),
        )


class TypeSafeClient(Protocol):
    """Define the TypeSafe evaluation boundary."""

    def evaluate(self, request: TypeSafeRequest) -> TypeSafeResponse:
        """Evaluate a typed question set against a state."""


@dataclass(frozen=True, slots=True)
class TypeSafeClientConfig:
    """Configure a TypeSafe System One client."""

    api_key: str = field(repr=False)
    base_url: str = field(default="https://api.typesafe.ai", repr=False)
    timeout_seconds: float = 60.0
    model: str = "jev-latest"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "TypeSafeClientConfig":
        """Create configuration from TypeSafe environment variables."""
        values = os.environ if environ is None else environ
        api_key = values.get("TYPESAFE_API_KEY", "")
        if not api_key:
            raise TypeSafeError("TYPESAFE_API_KEY is required for a live TypeSafe client")
        return cls(
            api_key=api_key,
            base_url=values.get("TYPESAFE_BASE_URL", "https://api.typesafe.ai"),
            model=values.get("TYPESAFE_MODEL", "jev-latest"),
        )

    def __post_init__(self) -> None:
        _require_text(self.api_key, "api_key")
        _require_text(self.base_url, "base_url")
        _require_identifier(self.model, "model")
        if not isinstance(self.timeout_seconds, (int, float)):
            raise TypeSafeError("timeout_seconds must be a number")
        if self.timeout_seconds <= 0:
            raise TypeSafeError("timeout_seconds must be greater than zero")


@dataclass(slots=True)
class TypeSafeSystemOneClient:
    """Call the TypeSafe System One HTTP endpoint."""

    config: TypeSafeClientConfig
    transport: JsonTransport = field(default_factory=UrllibJsonTransport)
    version: str = "typesafe-systemone-v1"

    def __post_init__(self) -> None:
        if not isinstance(self.config, TypeSafeClientConfig):
            raise TypeSafeError("config must be a TypeSafeClientConfig value")
        if not callable(getattr(self.transport, "post", None)):
            raise TypeSafeError("transport must implement post")
        _require_identifier(self.version, "version")

    def evaluate(self, request: TypeSafeRequest) -> TypeSafeResponse:
        """Send one typed evaluation request to TypeSafe."""
        if not isinstance(request, TypeSafeRequest):
            raise TypeSafeError("request must be a TypeSafeRequest value")
        started = time.monotonic()
        try:
            response = self.transport.post(
                f"{self.config.base_url.rstrip('/')}/v1/systemone",
                {"Authorization": f"Bearer {self.config.api_key}"},
                request.to_payload(),
                self.config.timeout_seconds,
            )
        except ModelError as error:
            raise TypeSafeError("TypeSafe request could not be completed") from error
        actual_latency_ms = int(round((time.monotonic() - started) * 1000))
        if response.status_code < 200 or response.status_code >= 300:
            raise TypeSafeProviderError(
                response.status_code,
                _provider_error_code(response.body),
            )
        return _normalize_response(request, response.body, actual_latency_ms)


@dataclass(slots=True)
class ScriptedTypeSafeClient:
    """Return explicit TypeSafe responses without making network calls."""

    responses: Mapping[str, TypeSafeResponse]
    version: str = "scripted-typesafe-v1"
    calls: list[TypeSafeRequest] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.version, "version")
        copied = dict(self.responses)
        for call_id, response in copied.items():
            _require_identifier(call_id, "call ID")
            if not isinstance(response, TypeSafeResponse):
                raise TypeSafeError("responses must contain TypeSafeResponse values")
        self.responses = deepcopy(copied)

    def evaluate(self, request: TypeSafeRequest) -> TypeSafeResponse:
        """Return the scripted response for the request call ID."""
        if not isinstance(request, TypeSafeRequest):
            raise TypeSafeError("request must be a TypeSafeRequest value")
        response = self.responses.get(request.call_id)
        if response is None:
            raise TypeSafeError(f"no scripted response exists for {request.call_id}")
        if response.call_id != request.call_id or response.model != request.model:
            raise TypeSafeError("scripted response does not match the request")
        validate_typesafe_response(response, request)
        self.calls.append(deepcopy(request))
        return deepcopy(response)


def validate_typesafe_response(
    response: TypeSafeResponse, request: TypeSafeRequest
) -> None:
    """Validate response identity and answers against the requested questions."""
    if not isinstance(response, TypeSafeResponse):
        raise TypeSafeError("client.evaluate must return a TypeSafeResponse value")
    if response.call_id != request.call_id:
        raise TypeSafeError("TypeSafe response call_id does not match the request")
    if set(response.answers) != set(request.questions):
        raise TypeSafeError("TypeSafe response answers must match the request questions")
    for question_id, answer in response.answers.items():
        _validate_answer(request.questions[question_id], answer, question_id)


def _normalize_response(
    request: TypeSafeRequest,
    body: Mapping[str, Any],
    actual_latency_ms: int,
) -> TypeSafeResponse:
    copied_body = _copy_json_object(body, "response body")
    model = copied_body.get("model")
    answers = copied_body.get("answers")
    usage = copied_body.get("usage")
    if not isinstance(model, str) or not model.strip():
        raise TypeSafeError("TypeSafe response is missing model")
    if not isinstance(answers, Mapping):
        raise TypeSafeError("TypeSafe response is missing answers")
    if set(answers) != set(request.questions):
        raise TypeSafeError("TypeSafe response answers must match the request questions")
    if not isinstance(usage, Mapping):
        raise TypeSafeError("TypeSafe response is missing usage")
    normalized_answers = {
        question_id: _normalize_answer(
            request.questions[question_id],
            answer,
            question_id,
        )
        for question_id, answer in answers.items()
    }
    response_id = copied_body.get("id")
    if not isinstance(response_id, str) or not response_id.strip():
        response_id = _response_id(request.call_id, copied_body)
    return TypeSafeResponse(
        call_id=request.call_id,
        response_id=response_id,
        model=model,
        answers=normalized_answers,
        usage=TypeSafeUsage(
            input_tokens=_required_integer(usage, "input_tokens"),
            output_tokens=_required_integer(usage, "output_tokens"),
        ),
        received_at=datetime.now(timezone.utc).isoformat(),
        simulated_latency_ms=0,
        actual_latency_ms=actual_latency_ms,
        raw_response=copied_body,
    )


def _normalize_answer(
    question: TypeSafeQuestion,
    value: Any,
    question_id: str,
) -> TypeSafeAnswer:
    if not isinstance(value, Mapping):
        raise TypeSafeError(f"answer {question_id} must be an object")
    answer_type = value.get("type")
    if isinstance(question, NoulQuestion):
        if answer_type != TypeSafeQuestionType.NOUL:
            raise TypeSafeError(f"answer {question_id} has the wrong type")
        return NoulAnswer(_required_number(value, "noul"))
    if isinstance(question, ChoiceQuestion):
        if answer_type != TypeSafeQuestionType.CHOICE:
            raise TypeSafeError(f"answer {question_id} has the wrong type")
        answer = ChoiceAnswer(
            choice=_required_string(value, "choice"),
            probabilities=_required_mapping(value, "probabilities"),
            confidence=_required_number(value, "confidence"),
        )
        _validate_answer(question, answer, question_id)
        return answer
    if answer_type != TypeSafeQuestionType.SCORE:
        raise TypeSafeError(f"answer {question_id} has the wrong type")
    answer = ScoreAnswer(
        score=_required_number(value, "score"),
        legend=_required_mapping(value, "legend"),
        probabilities=_required_mapping(value, "probabilities"),
        confidence=_required_number(value, "confidence"),
    )
    _validate_answer(question, answer, question_id)
    return answer


def _validate_answer(
    question: TypeSafeQuestion, answer: TypeSafeAnswer, question_id: str
) -> None:
    if isinstance(question, NoulQuestion):
        if not isinstance(answer, NoulAnswer):
            raise TypeSafeError(f"answer {question_id} has the wrong type")
        return
    if isinstance(question, ChoiceQuestion):
        if not isinstance(answer, ChoiceAnswer):
            raise TypeSafeError(f"answer {question_id} has the wrong type")
        if set(answer.probabilities) != set(question.criteria):
            raise TypeSafeError(f"answer {question_id} probabilities do not match criteria")
        return
    if not isinstance(answer, ScoreAnswer):
        raise TypeSafeError(f"answer {question_id} has the wrong type")
    expected_levels = {str(index) for index in range(len(question.criteria))}
    if set(answer.probabilities) != expected_levels:
        raise TypeSafeError(f"answer {question_id} levels do not match criteria")
    expected_legend = {
        str(index): criterion for index, criterion in enumerate(question.criteria)
    }
    if dict(answer.legend) != expected_legend:
        raise TypeSafeError(f"answer {question_id} legend does not match criteria")
    if not 0 <= answer.score <= len(question.criteria) - 1:
        raise TypeSafeError(f"answer {question_id} score is outside criteria")


def _copy_questions(value: Mapping[str, TypeSafeQuestion]) -> dict[str, TypeSafeQuestion]:
    if not isinstance(value, Mapping) or not value:
        raise TypeSafeError("questions must be a non-empty object")
    copied: dict[str, TypeSafeQuestion] = {}
    for question_id, question in value.items():
        _require_identifier(question_id, "question ID")
        if not isinstance(question, (NoulQuestion, ChoiceQuestion, ScoreQuestion)):
            raise TypeSafeError("questions must contain TypeSafe question values")
        copied[question_id] = deepcopy(question)
    return copied


def _copy_answers(value: Mapping[str, TypeSafeAnswer]) -> dict[str, TypeSafeAnswer]:
    if not isinstance(value, Mapping) or not value:
        raise TypeSafeError("answers must be a non-empty object")
    copied: dict[str, TypeSafeAnswer] = {}
    for answer_id, answer in value.items():
        _require_identifier(answer_id, "answer ID")
        if not isinstance(answer, (NoulAnswer, ChoiceAnswer, ScoreAnswer)):
            raise TypeSafeError("answers must contain TypeSafe answer values")
        copied[answer_id] = deepcopy(answer)
    return copied


def _normalize_probabilities(value: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise TypeSafeError("probabilities must be a non-empty object")
    copied: dict[str, float] = {}
    for key, probability in value.items():
        _require_identifier(key, "probability key")
        _require_probability(probability, f"probability for {key}")
        copied[key] = float(probability)
    if not math.isclose(sum(copied.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise TypeSafeError("probabilities must sum to one")
    return copied


def _required_mapping(value: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    result = value.get(key)
    if not isinstance(result, Mapping):
        raise TypeSafeError(f"answer field {key} must be an object")
    return result


def _required_string(value: Mapping[str, Any], key: str) -> str:
    result = value.get(key)
    if not isinstance(result, str) or not result.strip():
        raise TypeSafeError(f"answer field {key} must be a non-empty string")
    return result


def _required_number(value: Mapping[str, Any], key: str) -> float:
    result = value.get(key)
    if not isinstance(result, (int, float)) or isinstance(result, bool):
        raise TypeSafeError(f"answer field {key} must be a number")
    if not math.isfinite(result):
        raise TypeSafeError(f"answer field {key} must be finite")
    return float(result)


def _required_integer(value: Mapping[str, Any], key: str) -> int:
    result = value.get(key)
    _require_nonnegative_integer(result, key)
    return result


def _response_id(call_id: str, body: Mapping[str, Any]) -> str:
    encoded = json.dumps(body, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{call_id}:{encoded}".encode("utf-8")).hexdigest()
    return f"typesafe-{digest[:24]}"


def _provider_error_code(body: Any) -> str | None:
    """Return a recognized error identifier without retaining provider text."""
    if not isinstance(body, Mapping):
        return None
    candidates = [body]
    for key in ("detail", "error"):
        candidate = body.get(key)
        if isinstance(candidate, str):
            try:
                candidate = json.loads(candidate)
            except ValueError:
                continue
        if isinstance(candidate, Mapping):
            candidates.append(candidate)
    for candidate in candidates:
        if candidate.get("error_type") == "max_tokens_exceeded":
            return "max_tokens_exceeded"
        if candidate.get("code") == "max_tokens_exceeded":
            return "max_tokens_exceeded"
    return None


def _copy_json_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeSafeError(f"{name} must be a JSON object")
    copied = deepcopy(dict(value))
    _copy_json_value(copied, name)
    return copied


def _copy_json_value(value: Any, name: str) -> Any:
    try:
        copied = deepcopy(value)
        json.dumps(copied, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TypeSafeError(f"{name} must contain only JSON-compatible values") from error
    return copied


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TypeSafeError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise TypeSafeError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TypeSafeError(f"{name} must be a non-empty string")


def _require_probability(value: object, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or value > 1
    ):
        raise TypeSafeError(f"{name} must be a finite number from zero to one")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TypeSafeError(f"{name} must be a non-negative integer")


def _require_timestamp(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise TypeSafeError(f"{name} must be an ISO 8601 timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise TypeSafeError(f"{name} must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise TypeSafeError(f"{name} must include a timezone")
