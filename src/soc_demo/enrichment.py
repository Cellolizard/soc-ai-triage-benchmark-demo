"""Enrichment provider contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from .domain import (
    EnrichmentAttempt,
    EvidenceStatus,
    SchemaError,
)


class EnrichmentError(SchemaError):
    """Raised when an enrichment request or fixture is invalid."""


@dataclass(frozen=True, slots=True)
class EnrichmentRequest:
    """Identifies one enrichment call within an experiment run."""

    run_id: str
    call_id: str
    provider: str
    operation: str
    target: str
    requested_at: str
    fixture_id: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("run_id", self.run_id),
            ("call_id", self.call_id),
            ("operation", self.operation),
            ("target", self.target),
        ):
            _require_identifier(value, name)
        _require_identifier(self.provider, "provider", allow_whitespace=True)
        _require_identifier(self.requested_at, "requested_at", allow_whitespace=True)
        try:
            timestamp = datetime.fromisoformat(self.requested_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise EnrichmentError("requested_at must be an ISO 8601 timestamp") from error
        if timestamp.tzinfo is None:
            raise EnrichmentError("requested_at must include a timezone")
        if self.fixture_id is not None:
            _require_identifier(self.fixture_id, "fixture_id")


@dataclass(frozen=True, slots=True)
class EnrichmentProviderResult:
    """Contains normalized evidence returned by an enrichment provider."""

    fixture_id: str
    provider: str
    operation: str
    target: str
    observed_at: str
    evidence_status: EvidenceStatus
    simulated_latency_ms: int
    response: Mapping[str, Any] | None = None
    usage_units: float | None = 0
    cost_usd: float | None = 0
    error_code: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.fixture_id, "fixture_id")
        _require_identifier(self.provider, "provider", allow_whitespace=True)
        _require_identifier(self.operation, "operation")
        _require_identifier(self.target, "target")
        _require_identifier(self.observed_at, "observed_at", allow_whitespace=True)
        try:
            timestamp = datetime.fromisoformat(self.observed_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise EnrichmentError("observed_at must be an ISO 8601 timestamp") from error
        if timestamp.tzinfo is None:
            raise EnrichmentError("observed_at must include a timezone")
        if not isinstance(self.evidence_status, EvidenceStatus):
            raise EnrichmentError("evidence_status must be an EvidenceStatus value")
        _require_nonnegative_integer(self.simulated_latency_ms, "simulated_latency_ms")
        if self.response is not None:
            copied_response = _copy_json_mapping(self.response, "response")
            object.__setattr__(self, "response", copied_response)
        if self.usage_units is not None:
            _require_nonnegative_number(self.usage_units, "usage_units")
        if self.cost_usd is not None:
            _require_nonnegative_number(self.cost_usd, "cost_usd")
        if self.error_code is not None:
            _require_identifier(self.error_code, "error_code", allow_whitespace=True)


class EnrichmentProvider(Protocol):
    """Defines the provider boundary used by an enrichment service."""

    def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
        """Execute one provider lookup."""


def _copy_json_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EnrichmentError(f"{name} must be a JSON object")
    if any(not isinstance(key, str) for key in value):
        raise EnrichmentError(f"{name} keys must be strings")
    copied = deepcopy(dict(value))
    try:
        json.dumps(copied, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise EnrichmentError(f"{name} must contain only JSON-compatible values") from error
    return copied


def _fixture_key(fixture: EnrichmentFixture) -> tuple[str, str, str]:
    return fixture.provider, fixture.operation, fixture.target


def _request_key(request: EnrichmentRequest) -> tuple[str, str, str]:
    return request.provider, request.operation, request.target


def _require_identifier(value: Any, name: str, *, allow_whitespace: bool = False) -> None:
    if not isinstance(value, str) or not value.strip():
        raise EnrichmentError(f"{name} must be a non-empty string")
    if not allow_whitespace and any(character.isspace() for character in value):
        raise EnrichmentError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: Any, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise EnrichmentError(f"{name} must be a non-negative integer")


def _require_nonnegative_number(value: Any, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise EnrichmentError(f"{name} must be a finite non-negative number")


def _validate_provider_result(
    request: EnrichmentRequest, result: EnrichmentProviderResult
) -> None:
    if not isinstance(result, EnrichmentProviderResult):
        raise EnrichmentError("provider.lookup must return EnrichmentProviderResult")
    if (result.provider, result.operation, result.target) != _request_key(request):
        raise EnrichmentError("provider result does not match the request")
    if request.fixture_id is not None and result.fixture_id != request.fixture_id:
        raise EnrichmentError("provider result does not match fixture_id")


from .enrichment_mock import MockEnrichmentProvider
from .enrichment_service import EnrichmentService
