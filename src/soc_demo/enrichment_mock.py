"""Provide deterministic enrichment results from scenario fixtures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

from .domain import EnrichmentFixture, EvidenceStatus, FaultInjection
from .enrichment import (
    EnrichmentError,
    EnrichmentProviderResult,
    EnrichmentRequest,
    _copy_json_mapping,
    _fixture_key,
    _request_key,
    _require_identifier,
    _require_nonnegative_number,
)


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
