"""Run current endpoint and asset lookups before simulated isolation."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from .domain import CacheMode, EnrichmentAttempt
from .enrichment import EnrichmentProviderResult, EnrichmentRequest
from .enrichment_mock import MockEnrichmentProvider
from .enrichment_plan import PrecomputedEnrichmentResult, _decimal_string
from .enrichment_service import EnrichmentService
from .errors import WorkflowError
from .experiment import ExperimentCost, ExperimentInput
from .trace import StageSpan


_RELEASE_LOOKUPS = (
    ("cmdb", "ServiceNow CMDB", "configuration_item_release_check"),
    ("crowdstrike", "CrowdStrike", "host_state_release_check"),
)


class _RequestTimeObservedProvider:
    """Return current-state fixture data observed at its lookup time."""

    def __init__(self, provider: MockEnrichmentProvider) -> None:
        self._provider = provider
        self.provider_version = "endpoint-release-check-v1"

    def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
        """Apply the request time to a current-state fixture result."""
        result = self._provider.lookup(request)
        return replace(result, observed_at=request.requested_at)


def run_endpoint_release_checks(
    experiment_input: ExperimentInput,
    target: str,
    approval_completed_at: str,
    start_offset_ms: int,
) -> PrecomputedEnrichmentResult:
    """Query current CMDB and CrowdStrike state in parallel after approval.

    Args:
        experiment_input: Run containing the approved case and source fixtures.
        target: Exact endpoint ID in the approved isolation proposal.
        approval_completed_at: Logical time when all required approvals completed.
        start_offset_ms: Run-relative offset when the lookups begin.

    Returns:
        Attempts, latency, and cost for the release checks.

    Raises:
        WorkflowError: An input is invalid or a lookup fixture is malformed.
    """
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if not isinstance(target, str) or not target.strip():
        raise WorkflowError("target must be a non-empty host ID")
    if not isinstance(approval_completed_at, str) or not approval_completed_at.strip():
        raise WorkflowError("approval_completed_at must be a timestamp")
    if type(start_offset_ms) is not int or start_offset_ms < 0:
        raise WorkflowError("start_offset_ms must be a non-negative integer")

    scenario = experiment_input.scenario
    mock_provider = MockEnrichmentProvider(
        scenario.enrichment_fixtures,
        fault_schedule=scenario.fault_schedule,
    )
    provider = _RequestTimeObservedProvider(mock_provider)
    service = EnrichmentService(
        provider,
        cache_mode=CacheMode.COLD,
        scenario_fingerprint=experiment_input.spec.scenario_ref.content_hash,
        provider_version=provider.provider_version,
    )
    attempts: list[EnrichmentAttempt] = []
    evidence_by_step = {}
    stage_spans = []
    for lookup_id, provider_name, operation in _RELEASE_LOOKUPS:
        fixtures = tuple(
            fixture for fixture in scenario.enrichment_fixtures
            if (fixture.provider, fixture.operation, fixture.target)
            == (provider_name, operation, target)
        )
        if len(fixtures) != 1:
            continue
        stage_id = f"endpoint-release-check-{lookup_id}"
        attempt = service.lookup(EnrichmentRequest(
            experiment_input.spec.run_id,
            stage_id,
            provider_name,
            operation,
            target,
            approval_completed_at,
            fixture_id=fixtures[0].fixture_id,
        ))
        attempts.append(attempt)
        evidence_by_step[stage_id] = attempt
        stage_spans.append(StageSpan(
            stage_id,
            "enrichment",
            start_offset_ms,
            attempt.simulated_latency_ms,
            (attempt.attempt_id,),
        ))

    completion_offset_ms = max(
        (span.end_offset_ms for span in stage_spans), default=start_offset_ms,
    )
    known_cost = sum(
        (Decimal(str(attempt.cost_usd)) for attempt in attempts
         if attempt.cost_usd is not None),
        Decimal(0),
    )
    cost = ExperimentCost(
        enrichment_cost_usd=_decimal_string(known_cost),
        unknown_charge_count=sum(attempt.cost_usd is None for attempt in attempts),
    )
    return PrecomputedEnrichmentResult(
        tuple(attempts),
        evidence_by_step,
        tuple(stage_spans),
        cost,
        completion_offset_ms,
    )
