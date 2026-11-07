"""Verify the cloud workload profile routes all five shared architecture arms."""

import unittest
from pathlib import Path

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.cloud_resource_names import cloud_lookup_target_matches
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
        self.assertEqual(set(profile.factories), set(LEGACY_ARMS))
        self.assertEqual(profile.assembly.max_mcp_tool_calls, 10)
        self.assertEqual(routes["configuration_integrity"].primary_executor,
                         DecisionExecutor.API_AUTOMATION)
        self.assertEqual(routes["containment_eligibility"].primary_executor,
                         DecisionExecutor.TYPESAFE)
        self.assertEqual(routes["containment_eligibility"].comparison_executors,
                         (DecisionExecutor.LLM,))

    def test_all_arms_record_the_same_blocked_candidate_without_executing_it(self):
        runs = self.profile.run(mode=RunMode.MOCK)

        self.assertEqual(len(runs), len(LEGACY_ARMS))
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

    def test_llm_only_accepts_compute_engine_rest_paths_for_instance_lookups(self):
        run, = self.profile.run(arms=(ExperimentArm.LLM_ONLY,), mode=RunMode.MOCK)
        self.assertIsNone(run.triage_result.failure)
        attempts = run.triage_result.experiment_run.enrichment_attempts
        operations = {item.operation: item for item in attempts}
        target = (
            "projects/frontier-bank-prod/zones/us-central1-a/"
            "instances/gce-ledger-prod-007"
        )

        for operation in ("instance_lookup", "network_policy_lookup"):
            with self.subTest(operation=operation):
                attempt = operations[operation]
                self.assertEqual(attempt.target, target)
                self.assertEqual(attempt.evidence_status.value, "available")

        decisions = run.triage_result.experiment_run.decisions
        judgments = {item.question_id: item for item in decisions[-1].judgments}
        self.assertEqual(judgments["workload_identity"].value, "resolved")
        gate, = run.triage_result.experiment_run.action_gate_decisions
        conditions = {item.condition_id: item for item in gate.conditions}
        self.assertEqual(conditions["exact_workload_identity"].status.value, "met")
        self.assertIn(
            operations["network_policy_lookup"].attempt_id,
            {item.reference_id for item in conditions[
                "effective_network_policy"
            ].evidence_refs},
        )

    def test_compute_engine_name_matching_preserves_exact_vm_scope(self):
        asset_name = (
            "//compute.googleapis.com/projects/frontier-bank-prod/"
            "zones/us-central1-a/instances/gce-ledger-prod-007"
        )
        rest_path = (
            "projects/frontier-bank-prod/zones/us-central1-a/"
            "instances/gce-ledger-prod-007"
        )

        self.assertTrue(cloud_lookup_target_matches(
            "Google Cloud", "instance_lookup", asset_name, rest_path,
        ))
        self.assertFalse(cloud_lookup_target_matches(
            "Google Cloud", "instance_lookup", asset_name,
            rest_path + "/getEffectiveFirewalls",
        ))
        self.assertFalse(cloud_lookup_target_matches(
            "Google Cloud", "instance_lookup", asset_name,
            rest_path.replace("us-central1-a", "us-central1-b"),
        ))
        self.assertFalse(cloud_lookup_target_matches(
            "Google Cloud", "resource_lookup", asset_name, rest_path,
        ))


if __name__ == "__main__":
    unittest.main()
