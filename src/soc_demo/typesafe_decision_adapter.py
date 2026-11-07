"""Adapt a System One client to the provider-neutral decision protocol."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from time import monotonic

from . import decision_models as dm
from . import typesafe as jev
from .models import HttpJsonResponse, JsonTransport

_SERVICE = dm.DecisionService.TYPESAFE_SYSTEMONE


def _question(question: dm.Question) -> jev.TypeSafeQuestion:
    if isinstance(question, dm.NoulQuestion):
        criteria = {
            name: value
            for name, value in (
                ("true", question.true_description),
                ("false", question.false_description),
            )
            if value
        }
        return jev.NoulQuestion(question.instructions, criteria or None)
    if isinstance(question, dm.ChoiceQuestion):
        criteria = {key: value or None for key, value in question.criteria.items()}
        return jev.ChoiceQuestion(question.instructions, criteria)
    return jev.ScoreQuestion(question.instructions, question.criteria)


def _answer(answer: jev.TypeSafeAnswer, raw: Mapping) -> dm.Answer:
    if isinstance(answer, jev.NoulAnswer):
        return dm.NoulAnswer(answer.noul, raw.get("confidence"))
    if isinstance(answer, jev.ChoiceAnswer):
        return dm.ChoiceAnswer(answer.choice, answer.probabilities, answer.confidence)
    return dm.ScoreAnswer(answer.score, answer.legend, answer.probabilities, answer.confidence)


@dataclass(slots=True)
class _CallTransport:
    """Keep the original status and metadata for one legacy client call."""

    transport: JsonTransport
    response: HttpJsonResponse | None = None

    def post(self, url, headers, payload, timeout_seconds):
        """Forward the request once and retain the response for this evaluation."""
        self.response = self.transport.post(url, headers, payload, timeout_seconds)
        return self.response


def _partial_metadata(body: Mapping) -> bool:
    usage = body.get("usage")
    return (
        body.get("model") is None
        or usage is None
        or (
            isinstance(usage, Mapping)
            and (usage.get("input_tokens") is None or usage.get("output_tokens") is None)
        )
    )


def _recover_answers(legacy: jev.TypeSafeRequest, body: Mapping) -> dict:
    # System One requires complete metadata in its legacy DTO. Apply the same
    # per-question decoder to the received bytes when only metadata is missing.
    values = body.get("answers")
    if not isinstance(values, Mapping) or values.keys() != legacy.questions.keys():
        raise dm.DecisionError("Jev answer IDs differ from request")
    try:
        return {
            key: jev._normalize_answer(question, values[key], key)
            for key, question in legacy.questions.items()
        }
    except jev.TypeSafeError:
        pass
    raise dm.DecisionError("Invalid Jev answer")


@dataclass(slots=True)
class TypeSafeDecisionAdapter:
    """Preserve Jev's wire contract and project its reported fields."""

    client: jev.TypeSafeSystemOneClient
    version: str = "typesafe-decisions-v1"

    def evaluate(self, request: dm.DecisionRequest) -> dm.DecisionResponse:
        """Evaluate the request with System One and return its reported metadata."""
        if request.service != _SERVICE or request.requested_model != self.client.config.model:
            raise dm.DecisionError("Request differs from the System One client binding")
        try:
            legacy = jev.TypeSafeRequest(
                run_id=request.run_id,
                call_id=request.call_id,
                model=request.requested_model,
                requested_at=request.requested_at,
                state=request.state,
                questions={key: _question(q) for key, q in request.questions.items()},
            )
        except jev.TypeSafeError:
            raise dm.DecisionError("Request violates the System One input contract") from None

        transport = _CallTransport(self.client.transport)
        started = monotonic()
        failure = None
        result = None
        try:
            result = replace(self.client, transport=transport).evaluate(legacy)
        except jev.TypeSafeProviderError as error:
            failure = error.failure_code
        except jev.TypeSafeError:
            if transport.response is None:
                failure = "provider_transport_error"
            elif not _partial_metadata(transport.response.body):
                failure = "invalid_decision_record"
        except Exception:
            failure = "provider_transport_error"
        http = transport.response
        if failure or http is None:
            raise dm.DecisionProviderError(
                _SERVICE,
                failure or "provider_transport_error",
                http.status_code if http else None,
            )
        body = http.body
        if result is None:
            answers = _recover_answers(legacy, body)
            received_at = datetime.now(timezone.utc).isoformat()
            latency = round((monotonic() - started) * 1000)
            simulated_latency = 0
        else:
            answers = result.answers
            received_at = result.received_at
            latency = result.actual_latency_ms
            simulated_latency = result.simulated_latency_ms
        raw_usage = body.get("usage")
        if raw_usage is not None and not isinstance(raw_usage, Mapping):
            raise dm.DecisionError("Expected a Jev usage object")
        usage = (
            None
            if raw_usage is None
            else dm.DecisionUsage(
                raw_usage.get("input_tokens"),
                raw_usage.get("output_tokens"),
            )
        )
        response = dm.DecisionResponse(
            call_id=request.call_id,
            service=_SERVICE,
            requested_model=request.requested_model,
            received_at=received_at,
            actual_latency_ms=latency,
            simulated_latency_ms=simulated_latency,
            reported_model=body.get("model"),
            provider_response_id=body.get("id"),
            answers={key: _answer(answers[key], body["answers"][key]) for key in request.questions},
            usage=usage,
        )
        dm.validate_decision_response(response, request)
        return response
