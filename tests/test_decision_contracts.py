"""Verify shared assessment contracts without treating validity as accuracy."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from fault_support import make_harness
from soc_demo.comparison_records import ComparisonError, ComparisonPair
from soc_demo.comparison_validation import validate_pairs
from soc_demo.decision_contracts import DecisionContractError
from soc_demo.domain import DecisionRecord, EvidenceRef, ExperimentArm, Judgment, to_dict
from soc_demo.errors import WorkflowError
from soc_demo.models import NormalizedJsonOutput
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.typesafe import ChoiceAnswer
from soc_demo.typesafe_decision import ContractQuestionPlanner
from test_workflow import TIMESTAMP, make_scenario


def uncertain_judgments(contract):
    return tuple(Judgment(
        f"judgment-{question.question_id}", question.question_id,
        question.uncertain_value, "scripted-test", TIMESTAMP,
    ) for question in contract.questions)


def set_judgments(harness, judgments):
    harness.policy.result = replace(
        harness.policy.result, decision=replace(harness.policy.result.decision, judgments=judgments)
    )
    for call_id, response in tuple(harness.model.responses.items()):
        if response.normalized_output is None:
            continue
        value = dict(response.normalized_output.value)
        value["judgments"] = [{
            "question_id": item.question_id,
            "value": item.value,
            "evidence_refs": [to_dict(ref) for ref in item.evidence_refs],
        } for item in judgments]
        encoded = json.dumps(value)
        harness.model.responses[call_id] = replace(
            response, output_text=encoded, normalized_output=NormalizedJsonOutput(value, encoded)
        )


class DecisionContractTest(unittest.TestCase):
    def test_validation_checks_completeness_answer_domains_and_typed_evidence_identity(self):
        scenario = make_scenario()
        contract = phishing_decision_contract()
        judgments = uncertain_judgments(contract)
        decision = DecisionRecord("decision", "test", TIMESTAMP, judgments=judgments)
        contract.validate(decision, scenario.case, ())
        observed = replace(judgments[0], value="malicious", evidence_refs=(
            EvidenceRef("event", scenario.case.events[0].event_id),
        ))
        supported_shape = replace(decision, judgments=(observed, *judgments[1:]))
        contract.validate(supported_shape, scenario.case, ())

        invalid = (
            replace(decision, judgments=judgments[:-1]),
            replace(decision, judgments=(*judgments, replace(judgments[0], judgment_id="copy"))),
            replace(decision, judgments=(replace(judgments[0], question_id="typo"),
                                         *judgments[1:])),
            replace(decision, judgments=(replace(judgments[0], value="pending"), *judgments[1:])),
            replace(decision, judgments=(replace(observed, evidence_refs=()), *judgments[1:])),
            replace(decision, judgments=(replace(judgments[0], probabilities={"typo": 1}),
                                         *judgments[1:])),
            replace(supported_shape, evidence_refs=(EvidenceRef(
                "entity", observed.evidence_refs[0].reference_id
            ),)),
            replace(supported_shape, evidence_refs=(EvidenceRef("enrichment", "fixture-url-1"),)),
        )
        for index, value in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(DecisionContractError):
                contract.validate(value, scenario.case, ())
        ambiguous_case = replace(scenario.case, events=(
            *scenario.case.events,
            replace(scenario.case.events[0], source_namespace="other-source"),
        ))
        with self.assertRaisesRegex(DecisionContractError, "one available record"):
            contract.validate(supported_shape, ambiguous_case, ())

    def test_contract_reaches_all_arms_without_changing_enrichment_access_or_approval(self):
        contract = phishing_decision_contract()
        snapshots = []
        for arm in ExperimentArm:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                harness.experiment_input = replace(
                    harness.experiment_input, decision_contract=contract
                )
                set_judgments(harness, uncertain_judgments(contract))
                if arm is ExperimentArm.API_TYPESAFE:
                    harness.component.stage.question_planner = ContractQuestionPlanner(contract)
                    call_id = "typesafe-primary-decision"
                    harness.typesafe.responses[call_id] = replace(
                        harness.typesafe.responses[call_id], answers={
                            question.question_id: ChoiceAnswer(
                                question.uncertain_value,
                                {value: float(value == question.uncertain_value)
                                 for value in question.choices},
                                1.0,
                            ) for question in contract.questions
                        },
                    )

                result = harness.run()

                self.assertIsNone(result.failure)
                self.assertEqual(len(result.experiment_run.decisions[0].judgments), 7)
                self.assertEqual(len(harness.analyst.calls), 1)
                snapshots.append(capture_run(harness.experiment_input, result))
                snapshot = snapshots[-1].to_dict()
                self.assertEqual(snapshot["experiment_input"]["decision_contract"],
                                 contract.as_input())
                for request in harness.model.calls:
                    self.assertEqual(request.input["decision_contract"], contract.as_input())
                    self.assertEqual(request.response_schema["properties"]["judgments"],
                                     contract.judgments_schema())
                    self.assertNotIn("ground_truth", request.input)
                for request in harness.typesafe.calls:
                    self.assertEqual(request.state["decision_contract"], contract.as_input())
                if arm is ExperimentArm.LLM_ONLY:
                    self.assertEqual(harness.model.calls[0].input["tool_results"], [])
                    self.assertNotIn("enrichment", harness.model.calls[0].input)
                    self.assertEqual(len(harness.model.calls[1].input["tool_results"]), 1)
                if arm is ExperimentArm.API_TYPESAFE:
                    for question in contract.questions:
                        self.assertEqual(harness.typesafe.calls[0].questions[question.question_id]
                                         .criteria, question.choices)

        pair = ComparisonPair("trial", tuple(snapshot.summary.run_id for snapshot in snapshots))
        validate_pairs(((pair, tuple(snapshots)),), ExperimentArm.API_ONLY)
        changed = snapshots[1].to_dict()
        changed["experiment_input"]["decision_contract"]["questions"][0]["prompt"] = "Changed."
        altered = (snapshots[0], RunSnapshot(json.dumps(changed)), *snapshots[2:])
        with self.assertRaisesRegex(ComparisonError, "decision_contract"):
            validate_pairs(((pair, altered),), ExperimentArm.API_ONLY)
        changed["triage_result"]["experiment_run"]["decisions"][0]["judgments"].pop()
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(changed))

    def test_invalid_decisions_preserve_incurred_costs_but_dispatch_no_reviews_or_actions(self):
        contract = phishing_decision_contract()
        judgments = uncertain_judgments(contract)
        for arm in ExperimentArm:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                harness.experiment_input = replace(
                    harness.experiment_input, decision_contract=contract
                )
                set_judgments(harness, judgments[:-1])

                result = harness.run()

                self.assertEqual(result.failure.code, "invalid_decision")
                self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
                self.assertEqual(result.cost.analyst_cost_usd, "0")
                self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
                self.assertEqual(result.experiment_run.decisions, ())
                self.assertEqual(result.experiment_run.action_proposals, ())
                self.assertEqual(harness.analyst.calls, [])
                self.assertEqual(result.status, "failed")
                snapshot = capture_run(harness.experiment_input, result).to_dict()
                self.assertEqual(snapshot["metrics"]["cost"]["enrichment_cost_usd"], "0.01")
                if harness.model.calls:
                    self.assertGreater(float(result.cost.llm_cost_usd), 0)
                    self.assertTrue(result.model_responses)
                if arm is ExperimentArm.API_LLM_TYPESAFE:
                    self.assertEqual(harness.typesafe.calls, [])

        harness = make_harness(ExperimentArm.API_LLM_TYPESAFE, make_scenario())
        harness.experiment_input = replace(harness.experiment_input, decision_contract=contract)
        set_judgments(harness, judgments)
        harness.policy.result = replace(
            harness.policy.result,
            decision=replace(harness.policy.result.decision, judgments=judgments[:-1]),
        )
        result = harness.run()
        self.assertEqual(result.failure.stage_id, "decision-contract-validation")
        self.assertGreater(float(result.cost.llm_cost_usd), 0)
        self.assertGreater(float(result.cost.typesafe_cost_usd), 0)
        self.assertEqual(harness.analyst.calls, [])

    def test_phishing_vocabulary_covers_corpus_labels_without_reading_them_to_plan_questions(self):
        contract = phishing_decision_contract()
        questions = {question.question_id: question for question in contract.questions}
        root = Path(__file__).parents[1] / "scenarios/frontier-bank/phishing"
        for entry in load_scenario_corpus(root).entries:
            for judgment in entry.scenario.ground_truth.judgments:
                self.assertLessEqual(set(judgment.accepted_values),
                                     set(questions[judgment.question_id].choices))
        planner = ContractQuestionPlanner(contract)
        state = {"decision_contract": contract.as_input()}
        first = planner.plan(state)
        state["ground_truth"] = {"message_assessment": "legitimate"}
        self.assertEqual(first, planner.plan(state))
        first["message_assessment"].criteria.clear()
        self.assertTrue(planner.plan(state)["message_assessment"].criteria)
        state["decision_contract"]["version"] = "different"
        with self.assertRaisesRegex(WorkflowError, "must match"):
            planner.plan(state)


if __name__ == "__main__":
    unittest.main()
