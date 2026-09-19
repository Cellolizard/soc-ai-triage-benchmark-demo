"""Verify task routing assigns every shared decision exactly once."""

import unittest

from soc_demo.decision_routing import (
    DecisionExecutor,
    DecisionTaskRoute,
    TaskRoutingError,
    TaskRoutingPlan,
    merge_routed_judgments,
)
from soc_demo.domain import Judgment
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

    def test_rejects_a_hybrid_route_without_work_for_each_executor(self):
        api_only = TaskRoutingPlan(
            "api-only-routing",
            tuple(
                DecisionTaskRoute(question["question_id"], DecisionExecutor.API_AUTOMATION)
                for question in ROUTING["routes"]
            ),
        )

        with self.assertRaisesRegex(TaskRoutingError, "at least one question assigned"):
            api_only.validate_executor_coverage(tuple(DecisionExecutor))

    def test_primary_executor_wins_and_comparison_output_remains_separate(self):
        contract = phishing_decision_contract()
        plan = TaskRoutingPlan.from_mapping(ROUTING)
        outputs = {}
        questions = {item.question_id: item for item in contract.questions}
        for executor in DecisionExecutor:
            question_ids = plan.question_ids_for(executor, include_comparisons=True)
            outputs[executor] = tuple(
                Judgment(
                    f"{executor.value}-{question_id}",
                    question_id,
                    (
                        "unknown" if executor is DecisionExecutor.LLM
                        else "confirmed"
                    ) if question_id == "privileged_access_exposure" else (
                        "undetermined" if question_id == "message_assessment"
                        else questions[question_id].uncertain_value
                    ),
                    executor.value,
                    "2026-09-16T12:00:00+00:00",
                )
                for question_id in question_ids
            )

        llm_privilege = next(
            item for item in outputs[DecisionExecutor.LLM]
            if item.question_id == "privileged_access_exposure"
        )
        typesafe_privilege = next(
            item for item in outputs[DecisionExecutor.TYPESAFE]
            if item.question_id == "privileged_access_exposure"
        )
        decision = merge_routed_judgments(
            contract,
            plan,
            outputs,
            decision_id="routed-decision",
            created_at="2026-09-16T12:00:01+00:00",
        )

        final_privilege, = tuple(
            item for item in decision.judgments
            if item.question_id == "privileged_access_exposure"
        )
        self.assertEqual(llm_privilege.value, "unknown")
        self.assertEqual(typesafe_privilege.value, "confirmed")
        self.assertEqual(final_privilege.component, DecisionExecutor.TYPESAFE.value)
        self.assertEqual(final_privilege.value, "confirmed")
        self.assertEqual(len(decision.judgments), len(contract.questions))

    def test_rejects_missing_or_unassigned_executor_answers(self):
        contract = phishing_decision_contract()
        plan = TaskRoutingPlan.from_mapping(ROUTING)

        with self.assertRaisesRegex(TaskRoutingError, "must answer exactly"):
            merge_routed_judgments(
                contract,
                plan,
                {DecisionExecutor.API_AUTOMATION: ()},
                decision_id="incomplete-decision",
                created_at="2026-09-16T12:00:01+00:00",
            )


if __name__ == "__main__":
    unittest.main()
