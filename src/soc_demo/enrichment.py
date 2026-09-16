"""Provider contracts and deterministic enrichment services."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from .domain import (
    CacheMode,
    EnrichmentAttempt,
    EnrichmentFixture,
    EvidenceStatus,
    FaultInjection,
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
            ("provider", self.provider),
            ("operation", self.operation),
            ("target", self.target),
        ):
            _require_identifier(value, name)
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
        _require_identifier(self.provider, "provider")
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


@dataclass(slots=True)
class MockEnrichmentProvider:
    """Returns deterministic provider results from scenario fixtures."""

    fixtures: tuple[EnrichmentFixture, ...]
    fault_schedule: tuple[FaultInjection, ...] = ()
    provider_version: str = "mock-provider-v1"
    _fixtures_by_id: dict[str, EnrichmentFixture] = field(default_factory=dict, init=False)
    _fixtures_by_key: dict[tuple[str, str, str], EnrichmentFixture] = field(
        default_factory=dict, init=False
    )
    _provider_invocations: dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.provider_version, "provider_version")
        try:
            self.fixtures = tuple(deepcopy(self.fixtures))
            self.fault_schedule = tuple(deepcopy(self.fault_schedule))
        except TypeError as error:
            raise EnrichmentError("fixtures and fault_schedule must be iterable") from error

        for fixture in self.fixtures:
            if not isinstance(fixture, EnrichmentFixture):
                raise EnrichmentError("fixtures entries must be EnrichmentFixture values")
            if fixture.fixture_id in self._fixtures_by_id:
                raise EnrichmentError(f"duplicate fixture ID: {fixture.fixture_id}")
            key = (fixture.provider, fixture.operation, fixture.target)
            if key in self._fixtures_by_key:
                raise EnrichmentError(
                    "duplicate enrichment fixture lookup key: "
                    f"{fixture.provider}/{fixture.operation}/{fixture.target}"
                )
            if fixture.fault is not None and fixture.fault.operation != fixture.operation:
                raise EnrichmentError(
                    f"fixture {fixture.fixture_id} has a fault for another operation"
                )
            if fixture.response is not None:
                _copy_json_mapping(fixture.response, f"fixture {fixture.fixture_id} response")
            if fixture.cost_usd is not None:
                _require_nonnegative_number(fixture.cost_usd, "cost_usd")
            self._fixtures_by_id[fixture.fixture_id] = fixture
            self._fixtures_by_key[key] = fixture

        fault_ids: set[str] = set()
        fault_keys: set[tuple[str, int]] = set()
        for fault in self.fault_schedule:
            if not isinstance(fault, FaultInjection):
                raise EnrichmentError("fault_schedule entries must be FaultInjection values")
            if fault.fault_id in fault_ids:
                raise EnrichmentError(f"duplicate fault ID: {fault.fault_id}")
            fault_ids.add(fault.fault_id)
            key = (fault.operation, fault.trigger_after_attempt)
            if key in fault_keys:
                raise EnrichmentError(
                    "fault schedule contains overlapping faults for "
                    f"{fault.operation} at attempt {fault.trigger_after_attempt}"
                )
            fault_keys.add(key)
            for fixture in self.fixtures:
                if fixture.fault is not None and (
                    fixture.fault.operation,
                    fixture.fault.trigger_after_attempt,
                ) == key:
                    raise EnrichmentError(
                        f"fixture {fixture.fixture_id} overlaps a scheduled fault"
                    )

    def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
        """Return the fixture result for a request."""
        if not isinstance(request, EnrichmentRequest):
            raise EnrichmentError("request must be an EnrichmentRequest value")
        fixture = self._select_fixture(request)
        invocation_number = self._provider_invocations.get(fixture.fixture_id, 0) + 1
        self._provider_invocations[fixture.fixture_id] = invocation_number
        fault = self._fault_for(fixture, invocation_number)
        evidence_status = fixture.evidence_status
        response = deepcopy(fixture.response)
        simulated_latency_ms = fixture.modeled_latency_ms
        error_code = None
        if fault is not None:
            evidence_status = fault.outcome
            simulated_latency_ms += fault.delay_ms
            error_code = fault.error_code
            if evidence_status in {EvidenceStatus.UNAVAILABLE, EvidenceStatus.MISSING}:
                response = None

        return EnrichmentProviderResult(
            fixture_id=fixture.fixture_id,
            provider=fixture.provider,
            operation=fixture.operation,
            target=fixture.target,
            observed_at=fixture.observed_at,
            evidence_status=evidence_status,
            simulated_latency_ms=simulated_latency_ms,
            response=response,
            usage_units=fixture.usage_units,
            cost_usd=fixture.cost_usd,
            error_code=error_code,
        )

    def reset(self) -> None:
        """Clear provider invocation counters."""
        self._provider_invocations.clear()

    def _fault_for(
        self, fixture: EnrichmentFixture, invocation_number: int
    ) -> FaultInjection | None:
        candidates = [
            fault
            for fault in self.fault_schedule
            if fault.operation == fixture.operation
            and fault.trigger_after_attempt + 1 == invocation_number
        ]
        if fixture.fault is not None and (
            fixture.fault.trigger_after_attempt + 1 == invocation_number
        ):
            candidates.append(fixture.fault)
        if len(candidates) > 1:
            raise EnrichmentError(
                f"multiple faults apply to fixture {fixture.fixture_id} at "
                f"provider invocation {invocation_number}"
            )
        return candidates[0] if candidates else None

    def _select_fixture(self, request: EnrichmentRequest) -> EnrichmentFixture:
        if request.fixture_id is not None:
            fixture = self._fixtures_by_id.get(request.fixture_id)
            if fixture is None:
                raise EnrichmentError(f"fixture {request.fixture_id} does not exist")
            if _fixture_key(fixture) != _request_key(request):
                raise EnrichmentError(f"fixture {request.fixture_id} does not match the request")
            return fixture

        fixture = self._fixtures_by_key.get(_request_key(request))
        if fixture is None:
            raise EnrichmentError("no fixture matches the enrichment request")
        return fixture


@dataclass(slots=True)
class EnrichmentService:
    """Adds deterministic caching and attempt records to a provider."""

    provider: EnrichmentProvider
    cache_mode: CacheMode = CacheMode.COLD
    cache_seed: tuple[EnrichmentAttempt, ...] = ()
    cache_latency_ms: int = 0
    scenario_fingerprint: str = "unversioned-scenario"
    provider_version: str | None = None
    _cache: dict[tuple[str, str, str, str, str], EnrichmentAttempt] = field(
        default_factory=dict, init=False
    )
    _attempt_counts: dict[tuple[str, str, str, str, str], int] = field(
        default_factory=dict, init=False
    )
    _calls: dict[
        tuple[str, str], tuple[tuple[str, str, str, str | None], EnrichmentAttempt]
    ] = field(default_factory=dict, init=False)
    _history: list[EnrichmentAttempt] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if not callable(getattr(self.provider, "lookup", None)):
            raise EnrichmentError("provider must implement lookup")
        if not isinstance(self.cache_mode, CacheMode):
            raise EnrichmentError("cache_mode must be a CacheMode value")
        _require_nonnegative_integer(self.cache_latency_ms, "cache_latency_ms")
        _require_identifier(self.scenario_fingerprint, "scenario_fingerprint")
        if self.provider_version is None:
            self.provider_version = getattr(self.provider, "provider_version", "")
        if not self.provider_version:
            self.provider_version = "unversioned-provider"
        _require_identifier(self.provider_version, "provider_version")
        try:
            self.cache_seed = tuple(deepcopy(self.cache_seed))
        except TypeError as error:
            raise EnrichmentError("cache_seed must be iterable") from error
        if self.cache_mode is CacheMode.COLD and self.cache_seed:
            raise EnrichmentError("COLD cache mode must not include cache_seed")
        if self.cache_mode is CacheMode.WARM and not self.cache_seed:
            raise EnrichmentError("WARM cache mode requires cache_seed")
        for seed in self.cache_seed:
            self._validate_cache_seed(seed)
            key = self._cache_key_values(seed.provider, seed.operation, seed.target)
            if key in self._cache:
                raise EnrichmentError("cache_seed contains duplicate lookup keys")
            self._cache[key] = deepcopy(seed)

    def lookup(self, request: EnrichmentRequest) -> EnrichmentAttempt:
        """Return a cached or provider-backed enrichment attempt."""
        if not isinstance(request, EnrichmentRequest):
            raise EnrichmentError("request must be an EnrichmentRequest value")
        call_key = (request.run_id, request.call_id)
        signature = (
            request.provider,
            request.operation,
            request.target,
            request.fixture_id,
        )
        previous = self._calls.get(call_key)
        if previous is not None:
            if previous[0] != signature:
                raise EnrichmentError(
                    f"call ID {request.call_id} was reused with different request data"
                )
            return deepcopy(previous[1])

        cache_key = self._cache_key(request)
        cached = self._cache.get(cache_key)
        if cached is not None:
            attempt_number = self._next_attempt_number(cache_key)
            attempt = _cache_attempt(request, cached, attempt_number, self.cache_latency_ms)
            return self._record_call(call_key, signature, attempt)

        result = self.provider.lookup(request)
        _validate_provider_result(request, result)
        attempt_number = self._next_attempt_number(cache_key)
        attempt = EnrichmentAttempt(
            attempt_id=_attempt_id(request, attempt_number, cache_hit=False),
            fixture_id=result.fixture_id,
            provider=result.provider,
            operation=result.operation,
            target=result.target,
            attempted_at=request.requested_at,
            observed_at=result.observed_at,
            evidence_status=result.evidence_status,
            attempt_number=attempt_number,
            simulated_latency_ms=result.simulated_latency_ms,
            actual_latency_ms=None,
            response=deepcopy(result.response),
            usage_units=result.usage_units,
            cost_usd=result.cost_usd,
            error_code=result.error_code,
        )
        if _cacheable(attempt):
            self._cache[cache_key] = deepcopy(attempt)
        return self._record_call(call_key, signature, attempt)

    @property
    def history(self) -> tuple[EnrichmentAttempt, ...]:
        """Return accepted attempts in request order."""
        return tuple(deepcopy(self._history))

    def _cache_key(
        self, request: EnrichmentRequest
    ) -> tuple[str, str, str, str, str]:
        return self._cache_key_values(request.provider, request.operation, request.target)

    def _cache_key_values(
        self, provider: str, operation: str, target: str
    ) -> tuple[str, str, str, str, str]:
        return (
            self.scenario_fingerprint,
            self.provider_version,
            provider,
            operation,
            target,
        )

    def _next_attempt_number(
        self, cache_key: tuple[str, str, str, str, str]
    ) -> int:
        attempt_number = self._attempt_counts.get(cache_key, 0) + 1
        self._attempt_counts[cache_key] = attempt_number
        return attempt_number

    def _record_call(
        self,
        call_key: tuple[str, str],
        signature: tuple[str, str, str, str | None],
        attempt: EnrichmentAttempt,
    ) -> EnrichmentAttempt:
        copied_attempt = deepcopy(attempt)
        self._calls[call_key] = (signature, copied_attempt)
        self._history.append(deepcopy(copied_attempt))
        return deepcopy(copied_attempt)

    def _validate_cache_seed(self, seed: EnrichmentAttempt) -> None:
        if not isinstance(seed, EnrichmentAttempt):
            raise EnrichmentError("cache_seed entries must be EnrichmentAttempt values")
        if seed.cache_hit:
            raise EnrichmentError("cache_seed entries must be provider results")
        if seed.evidence_status not in {EvidenceStatus.AVAILABLE, EvidenceStatus.NEGATIVE}:
            raise EnrichmentError("cache_seed entries must contain cacheable evidence")
        if seed.error_code is not None:
            raise EnrichmentError("cache_seed entries must not contain errors")


def _cacheable(attempt: EnrichmentAttempt) -> bool:
    return (
        not attempt.cache_hit
        and attempt.error_code is None
        and attempt.evidence_status in {EvidenceStatus.AVAILABLE, EvidenceStatus.NEGATIVE}
    )


def _cache_attempt(
    request: EnrichmentRequest,
    cached: EnrichmentAttempt,
    attempt_number: int,
    cache_latency_ms: int,
) -> EnrichmentAttempt:
    return EnrichmentAttempt(
        attempt_id=_attempt_id(request, attempt_number, cache_hit=True),
        fixture_id=cached.fixture_id,
        provider=cached.provider,
        operation=cached.operation,
        target=cached.target,
        attempted_at=request.requested_at,
        observed_at=cached.observed_at,
        evidence_status=cached.evidence_status,
        attempt_number=attempt_number,
        simulated_latency_ms=cache_latency_ms,
        actual_latency_ms=None,
        cache_hit=True,
        response=deepcopy(cached.response),
        usage_units=0,
        cost_usd=0,
    )


def _attempt_id(request: EnrichmentRequest, attempt_number: int, cache_hit: bool) -> str:
    value = json.dumps(
        [
            "mock-enrichment-attempt-v1",
            request.run_id,
            request.call_id,
            attempt_number,
            "cache" if cache_hit else "provider",
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return f"enrichment-{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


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
