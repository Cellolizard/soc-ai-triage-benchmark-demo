"""Gemini Interactions API adapter for direct Developer API access."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any

from .models import (
    HttpJsonResponse,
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

    api_key: str
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_seconds: float = 60.0
    model: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "GeminiClientConfig":
        """Create configuration from the `GEMINI_API_KEY` environment variable."""
        values = os.environ if environ is None else environ
        api_key = values.get("GEMINI_API_KEY", "")
        model = values.get("GEMINI_MODEL", "")
        if not api_key:
            raise ModelError("GEMINI_API_KEY is required for a live Gemini client")
        if not model:
            raise ModelError("GEMINI_MODEL is required for a live Gemini client")
        return cls(
            api_key=api_key,
            base_url=values.get(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta",
            ),
            model=model,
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


@dataclass(slots=True)
class UrllibJsonTransport:
    """Sends JSON requests with Python's standard library."""

    user_agent: str = "typesafe-soc-triage-demo/0.1"

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_seconds: float,
    ) -> HttpJsonResponse:
        """Send a JSON POST request and decode its JSON response."""
        encoded_payload = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8")
        request_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
            **dict(headers),
        }
        request = Request(url, data=encoded_payload, headers=request_headers, method="POST")
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                body = _decode_json_response(response.read())
                return HttpJsonResponse(response.status, body)
        except HTTPError as error:
            body = _decode_json_response(error.read())
            return HttpJsonResponse(error.code, body)
        except URLError as error:
            raise ModelError("Gemini request could not reach the provider") from error


@dataclass(slots=True)
class GeminiInteractionClient:
    """Calls the Gemini Interactions API and normalizes its response."""

    config: GeminiClientConfig
    transport: JsonTransport = field(default_factory=UrllibJsonTransport)
    provider: str = "google"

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
        payload = _gemini_request_payload(request)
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
        return _normalize_gemini_response(request, response.body, actual_latency_ms)


def _gemini_request_payload(request: ModelRequest) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": request.model,
        "input": request.input,
        "store": False,
    }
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
    if not isinstance(response_id, str) or not response_id:
        raise ModelError("Gemini response is missing id")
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


def _decode_json_response(body: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelError("provider response was not valid JSON") from error
    if not isinstance(decoded, Mapping):
        raise ModelError("provider response must be a JSON object")
    return dict(decoded)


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
