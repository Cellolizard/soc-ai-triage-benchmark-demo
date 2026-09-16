"""Add caching and attempt records to an enrichment provider."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

from .domain import CacheMode, EnrichmentAttempt, EvidenceStatus
from .enrichment import (
    EnrichmentError,
    EnrichmentProvider,
    EnrichmentProviderResult,
    EnrichmentRequest,
    _require_identifier,
    _require_nonnegative_integer,
    _validate_provider_result,
)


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
