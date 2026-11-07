"""Call Google's Decisions endpoint with provider-neutral evaluation records."""

from __future__ import annotations

import json
import math
import os
import re
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import decision_models as dm
from .http_transport import UrllibJsonTransport
from .models import JsonTransport

_SERVICE = dm.DecisionService.GOOGLE_DECISIONS
_BLOCK_CODES = {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}


@dataclass(frozen=True, slots=True)
class GeminiDecisionConfig:
    """Configure Decisions independently of the generation client."""

    api_key: str = field(repr=False)
    model: str = "gemini-decision-eap"
    api_version: str = "v1beta"
    timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise dm.DecisionError("GEMINI_API_KEY is required")
        if not isinstance(self.model, str) or not self.model.strip():
            raise dm.DecisionError("Expected a decision model name")
        if self.api_version != "v1beta":
            raise dm.DecisionError("Expected the v1beta Decisions API")
        timeout = self.timeout_seconds
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise dm.DecisionError("Expected a positive finite timeout")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> GeminiDecisionConfig:
        """Load decision-specific options and the shared Gemini credential."""
        values = os.environ if environ is None else environ
        try:
            timeout = float(values.get("GEMINI_DECISION_TIMEOUT_SECONDS", "60"))
        except (TypeError, ValueError):
            raise dm.DecisionError("Invalid decision timeout") from None
        return cls(
            api_key=values.get("GEMINI_API_KEY", ""),
            model=values.get("GEMINI_DECISION_MODEL", "gemini-decision-eap"),
            api_version=values.get("GEMINI_DECISION_API_VERSION", "v1beta"),
            timeout_seconds=timeout,
        )


def _question_payload(question: dm.Question) -> dict[str, Any]:
    result: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
    if isinstance(question, dm.NoulQuestion):
        criteria = {
            key: value
            for key, value in (
                ("true_description", question.true_description),
                ("false_description", question.false_description),
            )
            if value is not None
        }
        if criteria:
            result["criteria"] = criteria
        return result
    if len(question.criteria) > 255:
        raise dm.DecisionError("Google supports up to 255 options or levels")
    if isinstance(question, dm.ScoreQuestion):
        result["criteria"] = list(question.criteria)
    else:
        for key in question.criteria:
            if (
                len(key) > 128
                or key != key.strip()
                or any(
                    unicodedata.category(c) in {"Cc", "Cs"} or (c.isspace() and c != " ")
                    for c in key
                )
            ):
                raise dm.DecisionError("Invalid Google choice option ID")
        result["criteria"] = dict(question.criteria)
    return result


def _usage(value: Any) -> dm.DecisionUsage | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise dm.DecisionError("Expected a Google usage object")
    rows = value.get("input_tokens_by_modality")
    counts = None
    if rows is not None:
        if not isinstance(rows, list):
            raise dm.DecisionError("Expected a modality breakdown")
        counts = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise dm.DecisionError("Expected a modality count")
            name = row.get("modality")
            if not isinstance(name, str) or name in counts or "tokens" not in row:
                raise dm.DecisionError("Invalid modality count")
            counts[name] = row["tokens"]
    return dm.DecisionUsage(
        value.get("total_input_tokens"),
        value.get("total_output_tokens"),
        value.get("total_tokens"),
        counts,
    )


def _answer(value: Any) -> dm.Answer:
    if not isinstance(value, Mapping):
        raise dm.DecisionError("Expected a Google answer object")
    kind = value.get("type")
    confidence = value.get("confidence")
    if kind == "noul":
        answer = dm.NoulAnswer(value.get("noul"), confidence)
        if not 0.01 <= answer.noul <= 0.99:
            raise dm.DecisionError("Google binary probability outside supported range")
        top = max(answer.noul, 1 - answer.noul)
    elif kind == "choice":
        answer = dm.ChoiceAnswer(value.get("choice"), value.get("probabilities"), confidence)
        probabilities = answer.probabilities
        top = max(probabilities.values())
        winner = min(k for k, p in probabilities.items() if p == top)
        if answer.choice != winner:
            raise dm.DecisionError("Google choice differs from the winning option")
    elif kind == "score":
        answer = dm.ScoreAnswer(
            value.get("score"),
            value.get("legend"),
            value.get("probabilities"),
            confidence,
        )
        top = max(answer.probabilities.values())
        expected = sum(int(k) * p for k, p in answer.probabilities.items())
        if abs(answer.score - expected) > dm.probability_tolerance(answer.probabilities):
            raise dm.DecisionError("Google score differs from its expected rubric value")
    else:
        raise dm.DecisionError("Unrecognized Google answer type")
    if confidence is None or not math.isclose(confidence, top, abs_tol=1e-6):
        raise dm.DecisionError("Google confidence differs from its outcome probability")
    return answer


@dataclass(slots=True)
class GeminiDecisionClient:
    """Evaluate neutral records through the Decisions REST API."""

    config: GeminiDecisionConfig
    transport: JsonTransport = field(default_factory=UrllibJsonTransport)
    version: str = "google-decisions-v1beta"

    def evaluate(self, request: dm.DecisionRequest) -> dm.DecisionResponse:
        """Submit the full state once and decode answers by question ID."""
        if request.service != _SERVICE or request.requested_model != self.config.model:
            raise dm.DecisionError("Request differs from the Google client binding")
        if len(request.questions) > 1000 or not all(
            re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key) for key in request.questions
        ):
            raise dm.DecisionError("Invalid Google question count or identifier")
        payload = {
            "model": request.requested_model,
            "input": json.dumps(
                request.state,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
            "questions": {key: _question_payload(q) for key, q in request.questions.items()},
        }
        url = f"https://generativelanguage.googleapis.com/{self.config.api_version}/decisions"
        started = time.monotonic()
        try:
            http = self.transport.post(
                url,
                {"x-goog-api-key": self.config.api_key, "Content-Type": "application/json"},
                payload,
                self.config.timeout_seconds,
            )
        except Exception:
            # A transport exception can contain private headers or response content.
            http = None
        if http is None:
            raise dm.DecisionProviderError(_SERVICE, "provider_transport_error")
        latency = round((time.monotonic() - started) * 1000)
        body = http.body
        if not 200 <= http.status_code < 300:
            error = body.get("error") if isinstance(body, Mapping) else None
            code = error.get("code") if isinstance(error, Mapping) else None
            blocked = http.status_code == 400 and isinstance(code, str) and code in _BLOCK_CODES
            failure = "provider_input_blocked" if blocked else "provider_http_error"
            raise dm.DecisionProviderError(_SERVICE, failure, http.status_code)
        if not isinstance(body, Mapping):
            raise dm.DecisionError("Expected a Google response object")
        feedback = body.get("prompt_feedback")
        if isinstance(feedback, Mapping) and feedback.get("block_reason"):
            raise dm.DecisionProviderError(_SERVICE, "provider_input_blocked")
        answers = body.get("answers")
        if not isinstance(answers, Mapping) or answers.keys() != request.questions.keys():
            raise dm.DecisionError("Google answer IDs differ from request")
        response = dm.DecisionResponse(
            call_id=request.call_id,
            service=_SERVICE,
            requested_model=request.requested_model,
            received_at=datetime.now(timezone.utc).isoformat(),
            actual_latency_ms=latency,
            reported_model=body.get("model"),
            provider_response_id=body.get("id"),
            answers={key: _answer(answers[key]) for key in request.questions},
            usage=_usage(body.get("usage")),
        )
        dm.validate_decision_response(response, request)
        return response
