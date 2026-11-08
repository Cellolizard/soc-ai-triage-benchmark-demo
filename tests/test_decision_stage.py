"""Verify decision pricing and service-specific failure recording."""

import unittest
from dataclasses import replace
from decimal import Decimal

from soc_demo.decision_model_stage import DecisionCostModel, record_decision_call
from soc_demo.decision_models import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionProviderError,
    DecisionRequest,
    DecisionResponse,
    DecisionService,
    DecisionUsage,
)
from soc_demo.domain import RunMode


class DecisionStageTest(unittest.TestCase):
    def setUp(self):
        self.request = DecisionRequest(
            run_id="test-run",
            call_id="test-call",
            requested_at="2026-09-16T12:00:00+00:00",
            service=DecisionService.GOOGLE_DECISIONS,
            requested_model="gemini-decision-eap",
            state={"evidence": "synthetic"},
            questions={"scope": ChoiceQuestion("Choose scope.", {"yes": "Yes.", "no": "No."})},
        )
        self.response = DecisionResponse(
            call_id="test-call",
            service=DecisionService.GOOGLE_DECISIONS,
            requested_model="gemini-decision-eap",
            received_at="2026-09-16T12:00:00+00:00",
            answers={"scope": ChoiceAnswer("yes", {"yes": 0.9, "no": 0.1}, 0.9)},
            usage=DecisionUsage(input_tokens=1000, output_tokens=0),
            simulated_latency_ms=17,
        )

    def test_cost_counts_shared_input_once_and_retains_unknown_usage(self):
        prices = DecisionCostModel("0.0001", "0")
        self.assertEqual(prices.cost_for(self.response.usage), (Decimal("0.0001"), False))
        self.assertEqual(prices.cost_for(None), (Decimal("0"), True))
        self.assertEqual(
            prices.cost_for(DecisionUsage(input_tokens=1000)), (Decimal("0.0001"), True)
        )
        self.assertEqual(DecisionCostModel().cost_for(self.response.usage), (Decimal("0"), True))

    def test_call_keeps_service_identity_and_local_correlation_without_provider_id(self):
        call = record_decision_call(
            self.request,
            lambda request: self.response,
            DecisionCostModel("0.0001", "0"),
            RunMode.LIVE,
            4,
        )
        self.assertIsNone(call.failure)
        self.assertIsNone(call.response.provider_response_id)
        self.assertIsNone(call.response.reported_model)
        self.assertEqual(call.stage_span.kind, "decision_model_call")
        self.assertEqual(call.stage_span.record_ids, ("test-call",))
        self.assertEqual(call.completion_offset_ms, 21)
        self.assertEqual(call.cost_usd, "0.0001")
        self.assertFalse(call.unknown_charge)
        self.assertEqual(call.response.received_at, "2026-09-16T12:00:00.017000+00:00")

    def test_rejection_and_wrong_service_are_failures_with_unknown_charges(self):
        def reject(request):
            raise DecisionProviderError(
                DecisionService.GOOGLE_DECISIONS, "provider_input_limit", 400
            )

        rejected = record_decision_call(
            self.request,
            reject,
            DecisionCostModel("0", "0"),
            RunMode.LIVE,
            0,
        )
        self.assertEqual(rejected.failure.code, "provider_input_limit")
        self.assertTrue(rejected.failure.duration_known)
        self.assertIsNone(rejected.response)
        self.assertTrue(rejected.unknown_charge)
        wrong = replace(self.response, service=DecisionService.TYPESAFE_SYSTEMONE)
        invalid = record_decision_call(
            self.request,
            lambda request: wrong,
            DecisionCostModel("0", "0"),
            RunMode.MOCK,
            0,
        )
        self.assertEqual(invalid.failure.code, "invalid_response")
        self.assertIsNone(invalid.response)
        self.assertTrue(invalid.unknown_charge)


if __name__ == "__main__":
    unittest.main()
