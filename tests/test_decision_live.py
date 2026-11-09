"""Verify independent decision credentials, budgets, and provider attribution."""

import unittest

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
                "model": "gemini-decision-eap",
                "api_revision": "v1beta",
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
