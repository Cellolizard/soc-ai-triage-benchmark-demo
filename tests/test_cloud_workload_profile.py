"""Verify the cloud workload profile routes all five shared architecture arms."""

import unittest
from pathlib import Path

from soc_demo.decision_routing import DecisionExecutor, TaskRoutingPlan
from soc_demo.domain import ActionRoutingStatus, ExperimentArm, RunMode, ScenarioFamily
from soc_demo.scenario_profiles import load_corpus_profile


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/compromised-cloud-workload-mock-v1.json"


class CloudWorkloadProfileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_corpus_profile(PROFILE_PATH)

    def test_profile_shares_the_decision_contract_and_routes_atomic_tasks(self):
        profile = self.profile
        hybrid = profile.factories[ExperimentArm.API_LLM_TYPESAFE].configuration
        routing = TaskRoutingPlan.from_mapping(
            hybrid.settings["decision_routing"],
        )
        routes = {item.question_id: item for item in routing.routes}

        self.assertIs(profile.family, ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD)
        self.assertEqual(set(profile.factories), set(ExperimentArm))
        self.assertEqual(profile.assembly.max_mcp_tool_calls, 10)
        self.assertEqual(routes["configuration_integrity"].primary_executor,
                         DecisionExecutor.API_AUTOMATION)
        self.assertEqual(routes["containment_eligibility"].primary_executor,
                         DecisionExecutor.TYPESAFE)
        self.assertEqual(routes["containment_eligibility"].comparison_executors,
                         (DecisionExecutor.LLM,))

    def test_all_arms_record_the_same_blocked_candidate_without_executing_it(self):
        runs = self.profile.run(mode=RunMode.MOCK)

        self.assertEqual(len(runs), len(ExperimentArm))
        proposal_ids = set()
        for run in runs:
            with self.subTest(arm=run.experiment_input.spec.configuration.arm.value):
                self.assertIsNone(run.triage_result.failure)
                gates = run.triage_result.experiment_run.action_gate_decisions
                self.assertEqual(len(gates), 1)
                gate, = gates
                self.assertEqual(gate.proposal.action_name,
                                 "restrict_cloud_workload_network")
                self.assertIs(gate.routing_status, ActionRoutingStatus.UNRESOLVED)
                self.assertEqual(run.triage_result.experiment_run.action_proposals, ())
                self.assertEqual(run.triage_result.experiment_run.action_attempts, ())
                proposal_ids.add(gate.proposal.proposal_id)
        self.assertEqual(len(proposal_ids), 1)


if __name__ == "__main__":
    unittest.main()
