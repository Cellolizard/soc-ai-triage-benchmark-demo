"""Verify the checked-in phishing profile builds reproducible mock runs."""

import json
import unittest
from pathlib import Path

from soc_demo.domain import ActionGateOutcome, ExperimentArm, RunMode, to_dict
from soc_demo.errors import WorkflowError
from soc_demo.phishing_profile import load_phishing_experiment_profile


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v1.json"


class PhishingExperimentProfileTest(unittest.TestCase):
    def test_profile_runs_one_selected_case_through_all_five_mock_arms(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-malware-001",))

        self.assertEqual(len(runs), len(ExperimentArm))
        self.assertEqual(
            {run.experiment_input.spec.configuration.arm for run in runs},
            set(ExperimentArm),
        )
        self.assertTrue(all(run.triage_result.failure is None for run in runs))
        for run in runs:
            configuration = run.experiment_input.spec.configuration
            self.assertIs(configuration.mode, RunMode.MOCK)
            self.assertEqual(run.entry.scenario.scenario_id, "frontier-phishing-malware-001")
            provider_records = json.dumps([
                to_dict(request)
                for request in (
                    *run.triage_result.model_requests,
                    *run.triage_result.typesafe_requests,
                )
            ])
            self.assertNotIn("ground_truth", provider_records)
        llm_only = next(
            run for run in runs
            if run.experiment_input.spec.configuration.arm is ExperimentArm.LLM_ONLY
        )
        self.assertTrue(llm_only.triage_result.investigation.mcp_tool_executions)
        self.assertTrue(llm_only.investigation_config.mcp_tool_definitions)

    def test_profile_rejects_unknown_scenario_ids_before_running(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        with self.assertRaisesRegex(WorkflowError, "unknown scenario ID"):
            profile.run(scenario_ids=("not-in-the-corpus",))

    def test_profile_applies_shared_response_planning_and_records_gate_outcomes(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-credential-001",))
        by_arm = {
            run.experiment_input.spec.configuration.arm: run for run in runs
        }

        self.assertEqual(
            len(by_arm[ExperimentArm.API_LLM].triage_result.experiment_run.action_proposals),
            1,
        )
        allowed = by_arm[ExperimentArm.API_LLM].triage_result.experiment_run
        self.assertEqual(len(allowed.action_gate_decisions), 1)
        self.assertIs(allowed.action_gate_decisions[0].outcome, ActionGateOutcome.ALLOWED)

        blocked = by_arm[ExperimentArm.LLM_ONLY].triage_result.experiment_run
        self.assertEqual(blocked.action_proposals, ())
        self.assertEqual(len(blocked.action_gate_decisions), 1)
        self.assertIs(blocked.action_gate_decisions[0].outcome, ActionGateOutcome.BLOCKED)

        held = by_arm[ExperimentArm.API_LLM_TYPESAFE].triage_result.experiment_run
        self.assertEqual(held.action_proposals, ())
        self.assertEqual(held.action_gate_decisions, ())
        self.assertTrue(any(
            request.request_id.startswith("phishing-sop-check")
            for request in held.review_requests
        ))


if __name__ == "__main__":
    unittest.main()
