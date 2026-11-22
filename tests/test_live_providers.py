"""Verify live provider setup remains explicit, bounded, and secret-safe."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import ExperimentArm
from soc_demo.errors import WorkflowError
from soc_demo.models import ModelError, ModelUsage
from soc_demo.live_providers import (
    BudgetedModelClient,
    BudgetedTypeSafeClient,
    ProviderCallBudget,
    ProviderCallBudgetExceeded,
    create_live_provider_clients,
    maximum_provider_calls,
)
from soc_demo.typesafe import TypeSafeError, TypeSafeUsage


class CountingModelClient:
    def __init__(self):
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        return request


class CountingTypeSafeClient:
    def __init__(self):
        self.calls = 0

    def evaluate(self, request):
        self.calls += 1
        return request


class LiveProviderTest(unittest.TestCase):
    def test_budget_blocks_model_and_typesafe_calls_before_the_adapter(self):
        budget = ProviderCallBudget(1)
        model = CountingModelClient()
        typesafe = CountingTypeSafeClient()
        model_client = BudgetedModelClient(model, budget, "test-model")
        typesafe_client = BudgetedTypeSafeClient(typesafe, budget, "test-typesafe")

        self.assertEqual(model_client.generate("first"), "first")
        with self.assertRaises(ProviderCallBudgetExceeded):
            typesafe_client.evaluate("over-budget")

        self.assertEqual(model.calls, 1)
        self.assertEqual(typesafe.calls, 0)
        self.assertEqual(budget.calls, 1)

    def test_shared_budget_limits_concurrent_provider_requests(self):
        budget = ProviderCallBudget(1)
        barrier = Barrier(8)

        def acquire():
            barrier.wait(timeout=5)
            try:
                budget.acquire()
                return "reserved"
            except ProviderCallBudgetExceeded:
                return "blocked"

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = tuple(executor.map(lambda _: acquire(), range(8)))

        self.assertEqual(results.count("reserved"), 1)
        self.assertEqual(results.count("blocked"), 7)
        self.assertEqual(budget.calls, 1)

    def test_provider_setup_reads_only_selected_credentials_and_excludes_secrets(self):
        deterministic = create_live_provider_clients(
            (ExperimentArm.API_ONLY,), 0, environ={},
        )
        self.assertTrue(deterministic.supports((ExperimentArm.API_ONLY,)))
        self.assertIsNone(deterministic.gemini_config)
        self.assertIsNone(deterministic.typesafe_config)

        secret = "synthetic-test-key"
        llm = create_live_provider_clients(
            (ExperimentArm.API_LLM,),
            1,
            environ={
                "GEMINI_API_KEY": secret,
                "GEMINI_MODEL": "gemini-test",
                "GEMINI_MAX_OUTPUT_TOKENS": "256",
            },
        )
        self.assertTrue(llm.supports((ExperimentArm.API_LLM,)))
        self.assertEqual(llm.llm_model_reference.model, "gemini-test")
        self.assertEqual(llm.settings["gemini"]["max_output_tokens"], 256)
        self.assertEqual(llm.settings["llm_rate_card_usd_per_1k"], {
            "input": None, "output": None,
        })
        self.assertNotIn(secret, repr(llm.settings))
        self.assertNotIn(secret, repr(llm))

        priced = create_live_provider_clients(
            (ExperimentArm.API_LLM,),
            1,
            environ={
                "GEMINI_API_KEY": secret,
                "GEMINI_MODEL": "gemini-test",
                "GEMINI_MAX_OUTPUT_TOKENS": "256",
                "GEMINI_INPUT_COST_PER_1K_USD": "0.001",
                "GEMINI_OUTPUT_COST_PER_1K_USD": "0.002",
            },
        )
        cost, unknown = priced.llm_cost_model.cost_for(
            ModelUsage(input_tokens=100, output_tokens=50)
        )
        self.assertEqual(cost, Decimal("0.0002"))
        self.assertFalse(unknown)

        typesafe = create_live_provider_clients(
            (ExperimentArm.API_TYPESAFE,),
            1,
            environ={
                "TYPESAFE_API_KEY": secret,
                "TYPESAFE_MODEL": "jev-test",
                "TYPESAFE_INPUT_COST_PER_1K_USD": "0.003",
                "TYPESAFE_OUTPUT_COST_PER_1K_USD": "0.004",
            },
        )
        typesafe_cost, typesafe_unknown = typesafe.typesafe_cost_model.cost_for(
            TypeSafeUsage(input_tokens=100, output_tokens=50)
        )
        self.assertEqual(typesafe_cost, Decimal("0.0005"))
        self.assertFalse(typesafe_unknown)

    def test_call_bound_covers_each_selected_arm_and_tool_turn(self):
        self.assertEqual(
            maximum_provider_calls(LEGACY_ARMS, 1, 3),
            8,
        )
        self.assertEqual(
            maximum_provider_calls((ExperimentArm.LLM_ONLY,), 2, 1),
            4,
        )
        with self.assertRaisesRegex(WorkflowError, "non-negative integer"):
            maximum_provider_calls((ExperimentArm.API_ONLY,), -1, 0)

    def test_credentials_are_required_only_for_selected_model_arms(self):
        with self.assertRaisesRegex(ModelError, "GEMINI_API_KEY"):
            create_live_provider_clients((ExperimentArm.API_LLM,), 1, environ={})
        with self.assertRaisesRegex(TypeSafeError, "TYPESAFE_API_KEY"):
            create_live_provider_clients((ExperimentArm.API_TYPESAFE,), 1, environ={})


if __name__ == "__main__":
    unittest.main()
