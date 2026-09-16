import unittest

from soc_demo.domain import (
    CacheMode,
    EnrichmentAttempt,
    EnrichmentFixture,
    EvidenceStatus,
    FaultInjection,
)
from soc_demo.enrichment import (
    EnrichmentError,
    EnrichmentProviderResult,
    EnrichmentRequest,
    EnrichmentService,
    MockEnrichmentProvider,
)


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def make_fixture(
    fixture_id: str = "fixture-1",
    target: str = "target-1",
    *,
    evidence_status: EvidenceStatus = EvidenceStatus.AVAILABLE,
    response: dict | None = None,
    fault: FaultInjection | None = None,
    cost_usd: float | None = 0.01,
) -> EnrichmentFixture:
    return EnrichmentFixture(
        fixture_id=fixture_id,
        provider="VirusTotal",
        operation="url_lookup",
        target=target,
        observed_at=TIMESTAMP,
        evidence_status=evidence_status,
        modeled_latency_ms=75,
        response=response or {"reputation": "malicious"},
        fault=fault,
        usage_units=2,
        cost_usd=cost_usd,
    )


def make_request(
    call_id: str = "call-1",
    target: str = "target-1",
    *,
    fixture_id: str | None = None,
) -> EnrichmentRequest:
    return EnrichmentRequest(
        run_id="run-1",
        call_id=call_id,
        provider="VirusTotal",
        operation="url_lookup",
        target=target,
        requested_at=TIMESTAMP,
        fixture_id=fixture_id,
    )


class EnrichmentTest(unittest.TestCase):
    def test_returns_modeled_evidence_and_charge(self) -> None:
        provider = MockEnrichmentProvider((make_fixture(),))
        service = EnrichmentService(provider)

        attempt = service.lookup(make_request())

        self.assertEqual(attempt.evidence_status, EvidenceStatus.AVAILABLE)
        self.assertEqual(attempt.simulated_latency_ms, 75)
        self.assertIsNone(attempt.actual_latency_ms)
        self.assertEqual(attempt.observed_at, TIMESTAMP)
        self.assertEqual(attempt.usage_units, 2)
        self.assertEqual(attempt.cost_usd, 0.01)
        self.assertFalse(attempt.cache_hit)
        self.assertTrue(attempt.attempt_id.startswith("enrichment-"))

    def test_cache_hit_has_no_provider_charge_and_isolated_response(self) -> None:
        provider = MockEnrichmentProvider(
            (make_fixture(response={"nested": {"value": "original"}}),)
        )
        service = EnrichmentService(provider, cache_latency_ms=5)

        first = service.lookup(make_request("call-1"))
        first.response["nested"]["value"] = "mutated"
        second = service.lookup(make_request("call-2"))

        self.assertEqual(second.attempt_number, 2)
        self.assertEqual(second.simulated_latency_ms, 5)
        self.assertIsNone(second.actual_latency_ms)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.usage_units, 0)
        self.assertEqual(second.cost_usd, 0)
        self.assertEqual(second.response, {"nested": {"value": "original"}})
        self.assertEqual(len(service.history), 2)

    def test_warm_cache_uses_seed_without_provider_call(self) -> None:
        seed = EnrichmentAttempt(
            attempt_id="seed-attempt",
            fixture_id="fixture-1",
            provider="VirusTotal",
            operation="url_lookup",
            target="target-1",
            attempted_at=TIMESTAMP,
            observed_at=TIMESTAMP,
            evidence_status=EvidenceStatus.NEGATIVE,
            attempt_number=1,
            simulated_latency_ms=70,
            response={"reputation": "clean"},
            usage_units=1,
            cost_usd=0.01,
        )
        provider = MockEnrichmentProvider((make_fixture(),))
        service = EnrichmentService(
            provider,
            cache_mode=CacheMode.WARM,
            cache_seed=(seed,),
            cache_latency_ms=3,
        )

        attempt = service.lookup(make_request())

        self.assertTrue(attempt.cache_hit)
        self.assertEqual(attempt.evidence_status, EvidenceStatus.NEGATIVE)
        self.assertEqual(attempt.response, {"reputation": "clean"})
        self.assertEqual(attempt.observed_at, TIMESTAMP)
        self.assertEqual(attempt.simulated_latency_ms, 3)
        self.assertEqual(attempt.cost_usd, 0)

    def test_attempt_ids_are_stable_for_equivalent_runs(self) -> None:
        first_service = EnrichmentService(MockEnrichmentProvider((make_fixture(),)))
        second_service = EnrichmentService(MockEnrichmentProvider((make_fixture(),)))

        first = first_service.lookup(make_request())
        second = second_service.lookup(make_request())

        self.assertEqual(first.attempt_id, second.attempt_id)

    def test_cache_hit_does_not_advance_provider_fault_counter(self) -> None:
        fault = FaultInjection(
            fault_id="fault-1",
            operation="url_lookup",
            trigger_after_attempt=1,
            outcome=EvidenceStatus.UNAVAILABLE,
        )
        provider = MockEnrichmentProvider((make_fixture(fault=fault),))
        service = EnrichmentService(provider)

        service.lookup(make_request("call-1"))
        cache_hit = service.lookup(make_request("call-2"))
        provider_result = provider.lookup(make_request("call-3"))

        self.assertTrue(cache_hit.cache_hit)
        self.assertEqual(provider_result.evidence_status, EvidenceStatus.UNAVAILABLE)

    def test_cache_configuration_is_explicit(self) -> None:
        seed = EnrichmentAttempt(
            attempt_id="seed-attempt",
            fixture_id="fixture-1",
            provider="VirusTotal",
            operation="url_lookup",
            target="target-1",
            attempted_at=TIMESTAMP,
            observed_at=TIMESTAMP,
            evidence_status=EvidenceStatus.AVAILABLE,
            attempt_number=1,
            simulated_latency_ms=1,
        )
        provider = MockEnrichmentProvider((make_fixture(),))

        with self.assertRaisesRegex(EnrichmentError, "COLD"):
            EnrichmentService(provider, cache_seed=(seed,))
        with self.assertRaisesRegex(EnrichmentError, "requires cache_seed"):
            EnrichmentService(provider, cache_mode=CacheMode.WARM)

    def test_call_id_retry_is_idempotent(self) -> None:
        provider = MockEnrichmentProvider((make_fixture(),))
        service = EnrichmentService(provider)

        first = service.lookup(make_request("call-1"))
        retry = service.lookup(
            EnrichmentRequest(
                run_id="run-1",
                call_id="call-1",
                provider="VirusTotal",
                operation="url_lookup",
                target="target-1",
                requested_at="2026-09-16T12:01:00+00:00",
            )
        )

        self.assertEqual(retry, first)
        self.assertEqual(len(service.history), 1)

    def test_call_id_conflict_does_not_change_state(self) -> None:
        provider = MockEnrichmentProvider((make_fixture(),))
        service = EnrichmentService(provider)
        service.lookup(make_request("call-1"))

        with self.assertRaisesRegex(EnrichmentError, "reused"):
            service.lookup(make_request("call-1", target="different-target"))

        self.assertEqual(len(service.history), 1)

    def test_fault_applies_on_next_provider_invocation_and_recovers(self) -> None:
        fault = FaultInjection(
            fault_id="fault-1",
            operation="url_lookup",
            trigger_after_attempt=1,
            outcome=EvidenceStatus.UNAVAILABLE,
            delay_ms=30,
            error_code="rate_limited",
        )
        provider = MockEnrichmentProvider(
            (make_fixture(fault=fault, evidence_status=EvidenceStatus.STALE),)
        )
        service = EnrichmentService(provider)

        first = service.lookup(make_request("call-1"))
        second = service.lookup(make_request("call-2"))
        third = service.lookup(make_request("call-3"))

        self.assertEqual(first.attempt_number, 1)
        self.assertEqual(second.attempt_number, 2)
        self.assertEqual(second.evidence_status, EvidenceStatus.UNAVAILABLE)
        self.assertEqual(second.simulated_latency_ms, 105)
        self.assertIsNone(second.response)
        self.assertEqual(second.error_code, "rate_limited")
        self.assertEqual(third.attempt_number, 3)
        self.assertEqual(third.evidence_status, EvidenceStatus.STALE)
        self.assertEqual(third.simulated_latency_ms, 75)

    def test_first_call_fault_recovers_and_only_success_is_cached(self) -> None:
        fault = FaultInjection(
            fault_id="fault-first-call",
            operation="url_lookup",
            trigger_after_attempt=0,
            outcome=EvidenceStatus.UNAVAILABLE,
            delay_ms=1000,
            error_code="timeout",
        )
        service = EnrichmentService(
            MockEnrichmentProvider((make_fixture(),), fault_schedule=(fault,)),
            cache_latency_ms=2,
        )

        failed = service.lookup(make_request("call-1"))
        recovered = service.lookup(make_request("call-2"))
        cached = service.lookup(make_request("call-3"))

        self.assertEqual(failed.evidence_status, EvidenceStatus.UNAVAILABLE)
        self.assertEqual(failed.simulated_latency_ms, 1075)
        self.assertIsNone(failed.response)
        self.assertFalse(recovered.cache_hit)
        self.assertEqual(recovered.evidence_status, EvidenceStatus.AVAILABLE)
        self.assertIsNone(recovered.error_code)
        self.assertEqual(recovered.simulated_latency_ms, 75)
        self.assertTrue(cached.cache_hit)
        self.assertEqual(cached.simulated_latency_ms, 2)
        self.assertEqual(tuple(attempt.cost_usd for attempt in service.history), (0.01, 0.01, 0))

    def test_scheduled_fault_counts_each_lookup_key_independently(self) -> None:
        fault = FaultInjection(
            fault_id="fault-1",
            operation="url_lookup",
            trigger_after_attempt=1,
            outcome=EvidenceStatus.UNAVAILABLE,
        )
        provider = MockEnrichmentProvider(
            (
                make_fixture("fixture-1", "target-1", evidence_status=EvidenceStatus.STALE),
                make_fixture("fixture-2", "target-2", evidence_status=EvidenceStatus.STALE),
            ),
            fault_schedule=(fault,),
        )
        service = EnrichmentService(provider)

        service.lookup(make_request("call-1", "target-1"))
        service.lookup(make_request("call-2", "target-2"))
        first_key_retry = service.lookup(make_request("call-3", "target-1"))
        second_key_retry = service.lookup(make_request("call-4", "target-2"))
        first_key_recovery = service.lookup(make_request("call-5", "target-1"))

        self.assertEqual(first_key_retry.evidence_status, EvidenceStatus.UNAVAILABLE)
        self.assertEqual(second_key_retry.evidence_status, EvidenceStatus.UNAVAILABLE)
        self.assertEqual(first_key_recovery.evidence_status, EvidenceStatus.STALE)
        self.assertEqual(len(service.history), 5)

    def test_fault_outcome_keeps_response_when_evidence_is_conflicting(self) -> None:
        fault = FaultInjection(
            fault_id="fault-1",
            operation="url_lookup",
            trigger_after_attempt=1,
            outcome=EvidenceStatus.CONFLICTING,
        )
        provider = MockEnrichmentProvider((make_fixture(fault=fault),))

        provider.lookup(make_request())
        result = provider.lookup(make_request("call-2"))

        self.assertEqual(result.evidence_status, EvidenceStatus.CONFLICTING)
        self.assertEqual(result.response, {"reputation": "malicious"})

    def test_lookup_requires_exact_fixture(self) -> None:
        provider = MockEnrichmentProvider((make_fixture(),))

        with self.assertRaisesRegex(EnrichmentError, "no fixture"):
            provider.lookup(make_request(target="unknown"))
        with self.assertRaisesRegex(EnrichmentError, "does not match"):
            provider.lookup(make_request(fixture_id="fixture-1", target="unknown"))

    def test_provider_rejects_duplicate_lookup_keys(self) -> None:
        with self.assertRaisesRegex(EnrichmentError, "duplicate enrichment fixture"):
            MockEnrichmentProvider((make_fixture("fixture-1"), make_fixture("fixture-2")))

    def test_custom_provider_uses_the_same_service_contract(self) -> None:
        class StubProvider:
            def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
                return EnrichmentProviderResult(
                    fixture_id="live-shaped-result",
                    provider=request.provider,
                    operation=request.operation,
                    target=request.target,
                    observed_at=TIMESTAMP,
                    evidence_status=EvidenceStatus.NEGATIVE,
                    simulated_latency_ms=11,
                    response={"source": "stub"},
                    usage_units=None,
                    cost_usd=None,
                )

        attempt = EnrichmentService(StubProvider()).lookup(make_request())

        self.assertEqual(attempt.evidence_status, EvidenceStatus.NEGATIVE)
        self.assertEqual(attempt.simulated_latency_ms, 11)
        self.assertIsNone(attempt.usage_units)
        self.assertIsNone(attempt.cost_usd)

    def test_request_rejects_invalid_timestamp(self) -> None:
        with self.assertRaisesRegex(EnrichmentError, "ISO 8601"):
            EnrichmentRequest(
                run_id="run-1",
                call_id="call-1",
                provider="VirusTotal",
                operation="url_lookup",
                target="target-1",
                requested_at="not-a-timestamp",
            )

    def test_service_rejects_malformed_provider_result(self) -> None:
        class InvalidProvider:
            def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
                return EnrichmentProviderResult(
                    fixture_id="fixture-1",
                    provider="OtherProvider",
                    operation=request.operation,
                    target=request.target,
                    observed_at=TIMESTAMP,
                    evidence_status=EvidenceStatus.AVAILABLE,
                    simulated_latency_ms=1,
                )

        service = EnrichmentService(InvalidProvider())

        with self.assertRaisesRegex(EnrichmentError, "does not match"):
            service.lookup(make_request())
        self.assertEqual(service.history, ())


if __name__ == "__main__":
    unittest.main()
