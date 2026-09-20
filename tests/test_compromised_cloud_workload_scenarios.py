"""Verify the first cloud workload case's evidence and response boundary."""

import unittest
from pathlib import Path

from soc_demo.domain import ScenarioFamily
from soc_demo.lookup_catalog import mcp_tools
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog


ROOT = Path(__file__).parents[1]
SCENARIO_ID = "frontier-cloud-workload-gce-compromise-001"


class CompromisedCloudWorkloadScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_sop_markdown_bundle_file(
            ROOT / "sops/frontier-bank/compromised-cloud-workload-requirements.json"
        )
        cls.corpus = load_scenario_corpus(
            ROOT / "scenarios/frontier-bank/compromised-cloud-workload",
            sop_catalog=SopBundleCatalog((cls.bundle,)),
        )
        cls.scenario, = cls.corpus.scenarios

    def test_case_uses_cloud_procedure_and_keeps_unknowns_bounded(self):
        scenario = self.scenario
        judgments = {item.question_id: item for item in scenario.ground_truth.judgments}

        self.assertEqual(scenario.scenario_id, SCENARIO_ID)
        self.assertIs(scenario.family, ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD)
        self.assertEqual(scenario.sop_bundle_ref.artifact_id, self.bundle.bundle_id)
        self.assertEqual(scenario.sop_bundle_ref.version, self.bundle.version)
        self.assertEqual(scenario.sop_bundle_ref.content_hash, self.bundle.content_hash)
        self.assertEqual(judgments["configuration_integrity"].accepted_values,
                         ("unauthorized_change",))
        self.assertEqual(judgments["workload_containment_state"].accepted_values,
                         ("unknown",))
        self.assertEqual(judgments["guest_execution"].accepted_values, ("unknown",))
        self.assertEqual(judgments["data_exposure"].accepted_values, ("unknown",))
        self.assertIn(
            "fixture-cloud-instance-ledger-007",
            judgments["workload_containment_state"].evidence_ids,
        )

    def test_required_containment_is_exactly_scoped_and_requires_a3(self):
        scenario = self.scenario
        resource, = (
            entity for entity in scenario.case.entities
            if entity.entity_type.value == "cloud_resource"
        )
        action, = scenario.ground_truth.required_actions
        approval, = scenario.ground_truth.approvals

        self.assertEqual(action.action_name, "restrict_cloud_workload_network")
        self.assertEqual(action.target, resource.normalized_value)
        self.assertEqual(action.risk.value, "high")
        self.assertTrue(action.requires_approval)
        self.assertEqual(approval.action_id, action.action_id)
        self.assertEqual(approval.authority_route,
                         "tier_3_incident_lead_and_service_owner")
        self.assertEqual(approval.minimum_tier.value, "tier_3")

    def test_fixture_operations_are_available_to_model_and_api_lookups(self):
        scenario = self.scenario
        tool_routes = {(tool.provider, tool.operation) for tool in mcp_tools()}
        fixture_routes = {
            (fixture.provider, fixture.operation)
            for fixture in scenario.enrichment_fixtures
        }
        evidence_ids = {
            *(event.event_id for event in scenario.case.events),
            *(entity.entity_id for entity in scenario.case.entities),
            *(fixture.fixture_id for fixture in scenario.enrichment_fixtures),
        }

        self.assertTrue(fixture_routes.issubset(tool_routes))
        for judgment in scenario.ground_truth.judgments:
            with self.subTest(question=judgment.question_id):
                self.assertTrue(set(judgment.evidence_ids).issubset(evidence_ids))


if __name__ == "__main__":
    unittest.main()
