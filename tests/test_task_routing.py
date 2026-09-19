"""Verify task routing assigns every shared decision exactly once."""

import unittest

from soc_demo.decision_routing import DecisionExecutor, TaskRoutingError, TaskRoutingPlan
from soc_demo.phishing_decision import phishing_decision_contract


ROUTING = {
    "version": "phishing-hybrid-routing-v1",
    "routes": [
        {"question_id": "message_assessment", "primary_executor": "llm",
         "comparison_executors": []},
        {"question_id": "credential_exposure", "primary_executor": "api_automation",
         "comparison_executors": []},
        {"question_id": "application_access_exposure", "primary_executor": "typesafe",
         "comparison_executors": []},
        {"question_id": "payload_execution", "primary_executor": "api_automation",
         "comparison_executors": []},
        {"question_id": "financial_exposure", "primary_executor": "api_automation",
         "comparison_executors": []},
        {"question_id": "instruction_verification", "primary_executor": "api_automation",
         "comparison_executors": []},
        {"question_id": "privileged_access_exposure", "primary_executor": "typesafe",
         "comparison_executors": ["llm"]},
    ],
}


class TaskRoutingTest(unittest.TestCase):
    def test_routes_shared_questions_and_selects_only_assigned_provider_tasks(self):
        contract = phishing_decision_contract()
        plan = TaskRoutingPlan.from_mapping(ROUTING)

        plan.validate_contract(contract)

        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.API_AUTOMATION),
            ("credential_exposure", "payload_execution", "financial_exposure",
             "instruction_verification"),
        )
        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.LLM),
            ("message_assessment",),
        )
        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.TYPESAFE),
            ("application_access_exposure", "privileged_access_exposure"),
        )
        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.LLM, include_comparisons=True),
            ("message_assessment", "privileged_access_exposure"),
        )
        self.assertEqual(
            tuple(item.question_id for item in contract.select_questions(
                plan.question_ids_for(DecisionExecutor.TYPESAFE)
            ).questions),
            ("application_access_exposure", "privileged_access_exposure"),
        )

    def test_rejects_incomplete_or_duplicate_task_ownership(self):
        contract = phishing_decision_contract()
        missing = {**ROUTING, "routes": ROUTING["routes"][:-1]}
        duplicate = {**ROUTING, "routes": [*ROUTING["routes"], ROUTING["routes"][0]]}

        with self.assertRaisesRegex(TaskRoutingError, "each contract question"):
            TaskRoutingPlan.from_mapping(missing).validate_contract(contract)
        with self.assertRaisesRegex(TaskRoutingError, "question IDs must be unique"):
            TaskRoutingPlan.from_mapping(duplicate)


if __name__ == "__main__":
    unittest.main()
