"""Deterministic model client for mock and replay runs."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

from .models import ModelError, ModelRequest, ModelResponse


@dataclass(slots=True)
class ScriptedModelClient:
    """Returns explicit model responses without making network calls."""

    responses: Mapping[str, ModelResponse]
    version: str = "scripted-model-v1"
    calls: list[ModelRequest] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.version, "version")
        copied = dict(self.responses)
        for call_id, response in copied.items():
            _require_identifier(call_id, "call ID")
            if not isinstance(response, ModelResponse):
                raise ModelError("responses must contain ModelResponse values")
        self.responses = deepcopy(copied)

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Return the scripted response for the request call ID."""
        if not isinstance(request, ModelRequest):
            raise ModelError("request must be a ModelRequest value")
        response = self.responses.get(request.call_id)
        if response is None:
            raise ModelError(f"no scripted response exists for {request.call_id}")
        if response.call_id != request.call_id or response.provider != request.provider:
            raise ModelError("scripted response does not match the request")
        self.calls.append(deepcopy(request))
        return deepcopy(response)


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ModelError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ModelError(f"{name} must not contain whitespace")
