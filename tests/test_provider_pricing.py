"""Verify unpriced provider usage is not reported as free."""

import unittest
from decimal import Decimal

from soc_demo.errors import WorkflowError
from soc_demo.llm_decision import LlmCostModel, LlmDecisionError
from soc_demo.models import ModelUsage
from soc_demo.typesafe import TypeSafeUsage
from soc_demo.typesafe_decision import TypeSafeCostModel


class ProviderPricingTest(unittest.TestCase):
    def test_missing_rate_cards_mark_usage_unpriced(self):
        llm_cost, llm_unknown = LlmCostModel().cost_for(
            ModelUsage(input_tokens=120, output_tokens=30)
        )
        typesafe_cost, typesafe_unknown = TypeSafeCostModel().cost_for(
            TypeSafeUsage(input_tokens=80, output_tokens=20)
        )

        self.assertEqual(llm_cost, Decimal(0))
        self.assertTrue(llm_unknown)
        self.assertEqual(typesafe_cost, Decimal(0))
        self.assertTrue(typesafe_unknown)

    def test_partial_rate_card_is_rejected(self):
        with self.assertRaisesRegex(LlmDecisionError, "both rates"):
            LlmCostModel("0.01", None)
        with self.assertRaisesRegex(WorkflowError, "both rates"):
            TypeSafeCostModel(None, "0.02")


if __name__ == "__main__":
    unittest.main()
