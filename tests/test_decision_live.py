"""Verify independent decision credentials, budgets, and provider attribution."""

import unittest
from decimal import Decimal

from soc_demo.decision_models import DecisionUsage
from soc_demo.domain import ExperimentArm
from soc_demo.live_providers import (
    BudgetedDecisionClient,
    ProviderCallBudget,
    ProviderCallBudgetExceeded,
    create_live_provider_clients,
    maximum_provider_calls,
)


class CountingDecisionClient:
    version = "decision-test"

    def __init__(self):
        self.calls = 0

    def evaluate(self, request):
        self.calls += 1
        return request


class DecisionLiveTest(unittest.TestCase):
    def test_decision_only_does_not_require_generation_or_typesafe_settings(self):
        clients = create_live_provider_clients(
            (ExperimentArm.API_GEMINI_DECISION,),
            1,
            environ={"GEMINI_API_KEY": "synthetic-secret"},
        )
        self.assertIsNone(clients.gemini_config)
        self.assertIsNone(clients.typesafe_config)
        self.assertIsNone(clients.typesafe_model_reference)
        self.assertTrue(clients.supports((ExperimentArm.API_GEMINI_DECISION,)))
        self.assertEqual(
            clients.decision_model_binding,
            {
                "provider": "google",
                "service": "google_decisions",
                "model": "gemini-decision-1",
                "api_revision": "v1beta",
            },
        )
        self.assertEqual(
            clients.settings["gemini_decision_rate_card_usd_per_1k"],
            {
                "input": "0.0001",
                "output": "0",
            },
        )
        self.assertNotIn("synthetic-secret", repr(clients))
        self.assertNotIn("synthetic-secret", repr(clients.settings))

    def test_hybrid_keeps_generation_and_decision_models_distinct(self):
        clients = create_live_provider_clients(
            (ExperimentArm.API_LLM_GEMINI_DECISION,),
            2,
            environ={
                "GEMINI_API_KEY": "synthetic-secret",
                "GEMINI_MODEL": "gemini-generation-test",
                "GEMINI_MAX_OUTPUT_TOKENS": "256",
                "GEMINI_DECISION_MODEL": "gemini-decision-eap",
            },
        )
        self.assertEqual(clients.llm_model_reference.model, "gemini-generation-test")
        self.assertEqual(clients.gemini_decision_model_reference.model, "gemini-decision-eap")
        self.assertEqual(clients.settings["gemini_decision"]["service"], "google_decisions")
        self.assertEqual(
            clients.settings["gemini_decision_rate_card_usd_per_1k"],
            {
                "input": "0",
                "output": "0",
            },
        )
        self.assertEqual(
            maximum_provider_calls(
                (ExperimentArm.API_GEMINI_DECISION, ExperimentArm.API_LLM_GEMINI_DECISION),
                2,
                10,
            ),
            6,
        )

    def test_unknown_models_need_an_explicit_tariff(self):
        values = {"GEMINI_API_KEY": "synthetic", "GEMINI_DECISION_MODEL": "future-decision"}
        clients = create_live_provider_clients((ExperimentArm.API_GEMINI_DECISION,), 1, values)
        usage = DecisionUsage(input_tokens=1000, output_tokens=0)
        self.assertEqual(clients.decision_cost_model.cost_for(usage), (Decimal(0), True))
        priced = create_live_provider_clients(
            (ExperimentArm.API_GEMINI_DECISION,),
            1,
            {
                **values,
                "GEMINI_DECISION_INPUT_COST_PER_1K_USD": "0.2",
                "GEMINI_DECISION_OUTPUT_COST_PER_1K_USD": "0",
            },
        )
        self.assertEqual(priced.decision_cost_model.cost_for(usage), (Decimal("0.2"), False))

    def test_decision_request_reserves_the_shared_budget_once(self):
        adapter = CountingDecisionClient()
        budget = ProviderCallBudget(1)
        client = BudgetedDecisionClient(adapter, budget, "test-decision")
        self.assertEqual(client.evaluate("first"), "first")
        with self.assertRaises(ProviderCallBudgetExceeded):
            client.evaluate("blocked")
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(budget.calls, 1)


if __name__ == "__main__":
    unittest.main()
