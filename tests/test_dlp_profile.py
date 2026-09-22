"""Verify shared evidence, routed work, and durable data-handling outcomes."""

import unittest
from pathlib import Path

from soc_demo.domain import ExperimentArm
from soc_demo.run_capture import capture_run
from soc_demo.scenario_profiles import load_corpus_profile


ROOT = Path(__file__).parents[1]


class DlpProfileTest(unittest.TestCase):
    def test_blocked_dlp_attempt_does_not_create_a_new_containment_action(self):
        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/dlp-exfiltration-mock-v1.json")
        for run in profile.run():
            with self.subTest(arm=run.experiment_input.spec.configuration.arm):
                self.assertIsNone(run.triage_result.failure)
                saved = run.triage_result.experiment_run
                judgments = {j.question_id: j.value for j in saved.decisions[0].judgments}
                self.assertEqual(judgments["transfer_outcome"], "blocked")
                self.assertEqual(judgments["containment_eligibility"], "no_restriction_supported")
                self.assertFalse(saved.action_proposals)
                self.assertIsNone(run.action_result)
                capture_run(run.experiment_input, run.triage_result,
                            investigation_config=run.investigation_config)
