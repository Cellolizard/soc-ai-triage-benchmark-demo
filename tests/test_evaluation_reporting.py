"""Verify corpus coverage follows each scenario's shared decision contract."""

import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.evaluation_reporting import (
    evaluate_corpus_runs,
    summarize_corpus_evaluations,
)
from soc_demo.domain import ExperimentArm
from soc_demo.errors import WorkflowError
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.phishing_profile import load_phishing_experiment_profile


PROFILE_PATH = Path(__file__).parents[1] / "profiles/frontier-bank/phishing-mock-v3.json"


class EvaluationReportingTest(unittest.TestCase):
    def setUp(self):
        self.profile = load_phishing_experiment_profile(PROFILE_PATH)

    def test_label_coverage_uses_the_run_contract_question_set(self):
        run, = self.profile.run(
            scenario_ids=("frontier-phishing-malware-001",),
            arms=(ExperimentArm.API_ONLY,),
        )
        contract = phishing_decision_contract().select_questions(("payload_execution",))
        run = replace(
            run,
            experiment_input=replace(run.experiment_input, decision_contract=contract),
        )

        evaluations = evaluate_corpus_runs((run,))
        summary = summarize_corpus_evaluations((run,), evaluations)

        coverage, = summary.scenario_coverage
        self.assertEqual(coverage.question_count, 1)
        self.assertEqual(coverage.labeled_question_ids, ("payload_execution",))
        self.assertEqual(coverage.missing_question_ids, ())
        self.assertEqual(coverage.label_coverage, 1.0)
        self.assertEqual(summary.possible_judgment_count, 1)
        self.assertTrue(any("target scope" in item for item in summary.limitations))
        self.assertTrue(any(
            "does not measure successful execution" in item
            for item in summary.limitations
        ))
        self.assertTrue(any(
            "unresolved gate blocks are not counted" in item.lower()
            for item in summary.limitations
        ))
        self.assertFalse(any("message-recipient" in item for item in summary.limitations))

    def test_runs_for_one_scenario_must_share_a_decision_contract(self):
        runs = self.profile.run(scenario_ids=("frontier-phishing-malware-001",))
        narrowed = phishing_decision_contract().select_questions(("payload_execution",))
        runs = (
            replace(
                runs[0],
                experiment_input=replace(runs[0].experiment_input, decision_contract=narrowed),
            ),
            *runs[1:],
        )

        evaluations = evaluate_corpus_runs(runs)

        with self.assertRaisesRegex(WorkflowError, "decision contract"):
            summarize_corpus_evaluations(runs, evaluations)
