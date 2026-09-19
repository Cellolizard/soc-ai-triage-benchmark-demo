"""Gemini Interactions API adapter for direct Developer API access."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .http_transport import UrllibJsonTransport
from .models import (
    JsonTransport,
    ModelError,
    ModelRequest,
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    ToolCall,
    normalize_json_output,
)


@dataclass(frozen=True, slots=True)
class GeminiClientConfig:
    """Configures a Gemini Interactions API client."""

    api_key: str = field(repr=False)
    base_url: str = field(
        default="https://generativelanguage.googleapis.com/v1beta", repr=False,
    )
    timeout_seconds: float = 60.0
    model: str | None = None
    max_output_tokens: int | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "GeminiClientConfig":
        """Read Gemini credentials, model, and response limits from environment variables."""
        values = os.environ if environ is None else environ
        api_key = values.get("GEMINI_API_KEY", "")
        model = values.get("GEMINI_MODEL", "")
        if not api_key:
            raise ModelError("GEMINI_API_KEY is required for a live Gemini client")
        if not model:
            raise ModelError("GEMINI_MODEL is required for a live Gemini client")
        max_output_tokens = values.get("GEMINI_MAX_OUTPUT_TOKENS", "")
        if not max_output_tokens:
            raise ModelError("GEMINI_MAX_OUTPUT_TOKENS is required for a live Gemini client")
        try:
            output_limit = int(max_output_tokens)
        except ValueError as error:
            raise ModelError("GEMINI_MAX_OUTPUT_TOKENS must be a positive integer") from error
        return cls(
            api_key=api_key,
            base_url=values.get(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            model=model,
            max_output_tokens=output_limit,
        )

    def __post_init__(self) -> None:
        _require_text(self.api_key, "api_key")
        _require_text(self.base_url, "base_url")
        if self.model is not None:
            _require_identifier(self.model, "model")
        if not isinstance(self.timeout_seconds, (int, float)):
            raise ModelError("timeout_seconds must be a number")
        if self.timeout_seconds <= 0:
            raise ModelError("timeout_seconds must be greater than zero")
        if self.max_output_tokens is not None and (
            not isinstance(self.max_output_tokens, int)
            or isinstance(self.max_output_tokens, bool)
            or self.max_output_tokens < 1
        ):
            raise ModelError("max_output_tokens must be a positive integer")


@dataclass(slots=True)
class GeminiInteractionClient:
    """Calls the Gemini Interactions API and normalizes its response."""

    config: GeminiClientConfig
    transport: JsonTransport = field(default_factory=UrllibJsonTransport)
    provider: str = "google"
    _history_by_call: dict[tuple[str, str], tuple[dict[str, Any], ...]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _history_by_response: dict[tuple[str, str], tuple[dict[str, Any], ...]] = field(
        default_factory=dict, init=False, repr=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.config, GeminiClientConfig):
            raise ModelError("config must be a GeminiClientConfig value")
        if not callable(getattr(self.transport, "post", None)):
            raise ModelError("transport must implement post")
        _require_identifier(self.provider, "provider")

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Send one request to the Gemini Interactions API."""
        if not isinstance(request, ModelRequest):
            raise ModelError("request must be a ModelRequest value")
        if request.provider != self.provider:
            raise ModelError("request provider does not match the Gemini client")
        payload = _gemini_request_payload(
            request, self._history_for_request(request), self.config.max_output_tokens,
        )
        started = time.monotonic()
        response = self.transport.post(
            f"{self.config.base_url.rstrip('/')}/interactions",
            {"x-goog-api-key": self.config.api_key},
            payload,
            self.config.timeout_seconds,
        )
        actual_latency_ms = int(round((time.monotonic() - started) * 1000))
        if response.status_code < 200 or response.status_code >= 300:
            raise ModelError(f"Gemini request failed with HTTP {response.status_code}")
        normalized = _normalize_gemini_response(request, response.body, actual_latency_ms)
        steps = response.body.get("steps", ())
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            history = tuple(payload["input"]) + tuple(
                dict(step) for step in steps if isinstance(step, Mapping)
            )
            self._history_by_call[(request.run_id, request.call_id)] = history
            if normalized.response_id is not None:
                self._history_by_response[(request.run_id, normalized.response_id)] = history
        return normalized

    def _history_for_request(self, request: ModelRequest) -> tuple[dict[str, Any], ...]:
        state = request.input
        previous_call_id = state.get("previous_call_id") if isinstance(state, Mapping) else None
        previous_response_id = (
            state.get("previous_response_id") if isinstance(state, Mapping) else None
        )
        if previous_call_id is None and previous_response_id is None:
            content = state if isinstance(state, str) else json.dumps(
                state, sort_keys=True, ensure_ascii=True, allow_nan=False,
            )
            return ({
                "type": "user_input",
                "content": [{"type": "text", "text": content}],
            },)
        if previous_call_id is not None and (
            not isinstance(previous_call_id, str) or not previous_call_id
        ):
            raise ModelError("previous_call_id must be a non-empty string")
        if previous_response_id is not None and (
            not isinstance(previous_response_id, str) or not previous_response_id
        ):
            raise ModelError("previous_response_id must be a non-empty string")
        prior_by_call = (
            self._history_by_call.get((request.run_id, previous_call_id))
            if previous_call_id is not None else None
        )
        prior_by_response = (
            self._history_by_response.get((request.run_id, previous_response_id))
            if previous_response_id is not None else None
        )
        if (
            previous_call_id is not None and prior_by_call is None
            or previous_response_id is not None and prior_by_response is None
        ):
            raise ModelError("Gemini stateless history is unavailable for this call")
        if (
            prior_by_call is not None and prior_by_response is not None
            and prior_by_call != prior_by_response
        ):
            raise ModelError("Gemini continuation identifiers reference different history")
        prior = prior_by_call or prior_by_response
        if prior is None:
            raise ModelError("Gemini stateless history is unavailable for this call")
        history = list(prior)
        completed_ids = {
            step.get("call_id") for step in history
            if step.get("type") == "function_result"
        }
        function_calls = {
            step.get("id"): step
            for step in history if step.get("type") == "function_call"
        }
        tool_results = state.get("tool_results", ())
        if not isinstance(tool_results, Sequence) or isinstance(tool_results, (str, bytes)):
            raise ModelError("tool_results must be a sequence")
        for result in tool_results:
            if not isinstance(result, Mapping):
                raise ModelError("tool result must be an object")
            call_id = result.get("tool_call_id")
            name = result.get("tool_name")
            output = result.get("output")
            if not isinstance(call_id, str) or not isinstance(name, str):
                raise ModelError("tool result identity is invalid")
            call = function_calls.get(call_id)
            if call is None or call.get("name") != name:
                raise ModelError("tool result does not match a prior Gemini function call")
            if call_id in completed_ids:
                continue
            history.append({
                "type": "function_result",
                "name": name,
                "call_id": call_id,
                "result": [{
                    "type": "text",
                    "text": json.dumps(
                        output, sort_keys=True, ensure_ascii=True, allow_nan=False,
                    ),
                }],
            })
            completed_ids.add(call_id)
        return tuple(history)


def _gemini_request_payload(
    request: ModelRequest,
    history: tuple[dict[str, Any], ...],
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": request.model,
        "input": [dict(step) for step in history],
        "store": False,
    }
    if max_output_tokens is not None:
        payload["generation_config"] = {"max_output_tokens": max_output_tokens}
    if request.system_instruction is not None:
        payload["system_instruction"] = request.system_instruction
    if request.response_schema is not None:
        payload["response_format"] = {
            "type": "text",
            "mime_type": "application/json",
            "schema": request.response_schema,
        }
    if request.tools:
        payload["tools"] = [tool.to_function_tool() for tool in request.tools]
    return payload


def _normalize_gemini_response(
    request: ModelRequest,
    body: Mapping[str, Any],
    actual_latency_ms: int,
) -> ModelResponse:
    response_id = body.get("id")
    model = body.get("model", request.model)
    status = body.get("status")
    if response_id is not None and (not isinstance(response_id, str) or not response_id):
        raise ModelError("Gemini response id must be a non-empty string when present")
    if not isinstance(model, str) or not model:
        raise ModelError("Gemini response is missing model")
    try:
        response_status = ModelResponseStatus(status)
    except ValueError as error:
        raise ModelError("Gemini response has an unsupported status") from error
    output_text = _extract_output_text(body.get("steps", ()))
    tool_calls = _extract_tool_calls(body.get("steps", ()))
    normalized_output = None
    if request.response_schema is not None and output_text is not None:
        normalized_output = normalize_json_output(output_text, request.response_schema)
    elif request.response_schema is not None and response_status is ModelResponseStatus.COMPLETED:
        raise ModelError("completed Gemini response is missing structured output")
    return ModelResponse(
        call_id=request.call_id,
        response_id=response_id,
        provider=request.provider,
        model=model,
        status=response_status,
        output_text=output_text,
        normalized_output=normalized_output,
        tool_calls=tuple(tool_calls),
        usage=_usage_from_response(body.get("usage", {})),
        received_at=_timestamp_now(),
        actual_latency_ms=actual_latency_ms,
        raw_response=body,
    )


def _extract_output_text(steps: Any) -> str | None:
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise ModelError("Gemini response steps must be an array")
    text_parts: list[str] = []
    for step in steps:
        if not isinstance(step, Mapping) or step.get("type") != "model_output":
            continue
        content = step.get("content", ())
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            raise ModelError("Gemini model output content must be an array")
        for part in content:
            if isinstance(part, Mapping) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
    return "".join(text_parts) or None


def _extract_tool_calls(steps: Any) -> list[ToolCall]:
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise ModelError("Gemini response steps must be an array")
    tool_calls = []
    for step in steps:
        if not isinstance(step, Mapping) or step.get("type") != "function_call":
            continue
        call_id = step.get("id")
        name = step.get("name")
        arguments = step.get("arguments", {})
        if not isinstance(call_id, str) or not call_id:
            raise ModelError("Gemini function call is missing id")
        if not isinstance(name, str) or not name:
            raise ModelError("Gemini function call is missing name")
        tool_calls.append(ToolCall(call_id, name, arguments))
    return tool_calls


def _usage_from_response(value: Any) -> ModelUsage:
    if not isinstance(value, Mapping):
        raise ModelError("Gemini usage must be an object")
    return ModelUsage(
        input_tokens=_optional_integer(value, "total_input_tokens"),
        output_tokens=_optional_integer(value, "total_output_tokens"),
        thought_tokens=_optional_integer(value, "total_thought_tokens"),
        tool_use_tokens=_optional_integer(value, "total_tool_use_tokens"),
        cached_tokens=_optional_integer(value, "total_cached_tokens"),
        total_tokens=_optional_integer(value, "total_tokens"),
    )


def _optional_integer(value: Mapping[str, Any], key: str) -> int | None:
    result = value.get(key)
    if result is None:
        return None
    _require_nonnegative_integer(result, key)
    return result


def _timestamp_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ModelError(f"{name} must not contain whitespace")


def _require_text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be a non-empty string")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ModelError(f"{name} must be a non-negative integer")
