"""Record provider call outcomes, including incomplete timing and charges."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Generic, TypeVar

from .domain import RunMode, SchemaError
from .failures import RunFailure
from .models import ModelRequest, ModelResponse
from .trace import StageSpan
from .typesafe import TypeSafeProviderError, TypeSafeRequest, TypeSafeResponse


Response = TypeVar("Response", ModelResponse, TypeSafeResponse)


@dataclass(frozen=True, slots=True)
class ProviderCallResult(Generic[Response]):
    """Contain the available response, timing, and cost for a provider call."""

    response: Response | None
    stage_span: StageSpan
    cost_usd: str
    unknown_charge: bool
    failure: RunFailure | None = None

    @property
    def completion_offset_ms(self) -> int:
        """Return the recorded end offset, excluding any unknown duration."""
        return self.stage_span.end_offset_ms


def record_provider_call(
    request: ModelRequest | TypeSafeRequest,
    invoke: Callable,
    charge: Callable[[Response], tuple[Decimal, bool]],
    validate: Callable[[Response], None],
    mode: RunMode,
    start_offset_ms: int,
) -> ProviderCallResult[Response]:
    """Record provider usage and align live responses to the experiment timeline."""
    response = None
    failure_code = None
    exception_type = None
    cost = Decimal(0)
    unknown_charge = True
    duration_ms = 0
    duration_known = False
    started = time.monotonic()
    try:
        returned = invoke(deepcopy(request))
    except (SchemaError, OSError) as error:
        failure_code = (
            error.failure_code
            if isinstance(error, TypeSafeProviderError)
            else "provider_error"
        )
        exception_type = type(error).__name__
    else:
        response_type = ModelResponse if isinstance(request, ModelRequest) else TypeSafeResponse
        if isinstance(returned, response_type):
            response = deepcopy(returned)
        if response is None or not _matches_request(response, request):
            failure_code = "invalid_response"
            exception_type = "ResponseIdentityError"
        else:
            duration_ms = response.simulated_latency_ms
            if duration_ms == 0 and response.actual_latency_ms is not None:
                duration_ms = response.actual_latency_ms
            if mode is RunMode.LIVE:
                response = replace(
                    response,
                    received_at=_logical_response_time(request.requested_at, duration_ms),
                )
            duration_known = True
            cost, unknown_charge = charge(response)
            try:
                validate(response)
            except SchemaError as error:
                failure_code = "invalid_response"
                exception_type = type(error).__name__
    if not duration_known and mode is RunMode.LIVE:
        duration_ms = max(0, round((time.monotonic() - started) * 1000))
        duration_known = True
    trusted_response = response is not None and _matches_request(response, request)
    kind = "llm_call" if isinstance(request, ModelRequest) else "typesafe_call"
    if trusted_response:
        stage_id = f"{request.call_id}-{response.response_id or 'local'}"
        record_ids = (
            (response.response_id,) if response.response_id is not None
            else (response.call_id,)
        )
    else:
        stage_id = f"{request.call_id}-failed"
        record_ids = (request.call_id,)
    span = StageSpan(
        stage_id=stage_id,
        kind=kind,
        start_offset_ms=start_offset_ms,
        duration_ms=duration_ms,
        record_ids=record_ids,
    )
    failure = (
        RunFailure(stage_id, failure_code, exception_type, duration_known)
        if failure_code else None
    )
    cost_text = format(cost, "f")
    if "." in cost_text:
        cost_text = cost_text.rstrip("0").rstrip(".")
    return ProviderCallResult(response, span, cost_text, unknown_charge, failure)


def _matches_request(response, request) -> bool:
    if response.call_id != request.call_id:
        return False
    if isinstance(request, ModelRequest):
        return response.provider == request.provider and response.model == request.model
    return True


def _logical_response_time(requested_at: str, duration_ms: int) -> str:
    """Map a live response onto the experiment timeline using its measured duration."""
    requested_time = datetime.fromisoformat(requested_at.replace("Z", "+00:00"))
    return (requested_time + timedelta(milliseconds=duration_ms)).isoformat()
