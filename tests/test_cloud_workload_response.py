"""Verify cloud containment proposals require supported, scoped findings."""

import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.api_contracts import PolicyContext
from soc_demo.domain import AnalystTier, EnrichmentAttempt, Event, EvidenceRef
from soc_demo.experiment import ReviewStep
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog


ROOT = Path(__file__).parents[1]
SCENARIO_PATH = ROOT / "scenarios/frontier-bank/compromised-cloud-workload"
SOP_PATH = ROOT / "sops/frontier-bank/compromised-cloud-workload-requirements.json"


class CloudWorkloadResponseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from soc_demo.cloud_workload_assessment import CloudWorkloadAssessmentPolicy

        cls.bundle = load_sop_markdown_bundle_file(SOP_PATH)
        cls.catalog = SopBundleCatalog((cls.bundle,))
        cls.scenario, = load_scenario_corpus(
            SCENARIO_PATH, sop_catalog=cls.catalog,
        ).scenarios
        cls.policy = CloudWorkloadAssessmentPolicy(
            cls.catalog.resolve(cls.scenario.sop_bundle_ref),
            review_step=ReviewStep(AnalystTier.TIER_2, 300_000, 180_000),
        )

    def setUp(self):
        from soc_demo.cloud_workload_response import CloudWorkloadResponsePlanner

        self.planner = CloudWorkloadResponsePlanner()

    def test_supported_control_plane_finding_proposes_exact_blocked_a3_action(self):
        context = self._context(self.scenario.case)
        assessment = self.policy.evaluate(context)

        result = self.planner.process(
            assessment.decision,
            (),
            assessment.review_specs,
            self.scenario.case,
            tuple(context.evidence_by_step.values()),
        )

        proposal, = result.action_proposals
        resource, = (
            item for item in self.scenario.case.entities
            if item.entity_type.value == "cloud_resource"
        )
        self.assertEqual(proposal.action_name, "restrict_cloud_workload_network")
        self.assertEqual(proposal.target, resource.normalized_value)
        self.assertEqual(proposal.risk.value, "high")
        self.assertTrue(proposal.requires_approval)
        self.assertTrue(assessment.decision.escalated)
        self.assertTrue(proposal.evidence_refs)
        self.assertEqual(result.decision.proposed_action_ids, (proposal.proposal_id,))

    def test_uncertain_change_or_eligibility_does_not_propose_containment(self):
        context = self._context(self.scenario.case)
        assessment = self.policy.evaluate(context)
        original = assessment.decision

        for question_id, value in (
            ("configuration_integrity", "uncertain"),
            ("containment_eligibility", "unknown"),
        ):
            with self.subTest(question=question_id):
                judgments = tuple(
                    replace(item, value=value) if item.question_id == question_id else item
                    for item in original.judgments
                )
                result = self.planner.process(
                    replace(original, judgments=judgments),
                    (),
                    assessment.review_specs,
                    self.scenario.case,
                    tuple(context.evidence_by_step.values()),
                )

                self.assertEqual(result.action_proposals, ())
                self.assertEqual(result.decision.proposed_action_ids, ())

    def test_conflicting_instance_and_asset_records_do_not_propose(self):
        context = self._context(self.scenario.case)
        assessment = self.policy.evaluate(context)
        attempts = tuple(
            replace(
                item,
                response={**item.response, "instance_id": "different-instance"},
            )
            if item.operation == "configuration_item_lookup" else item
            for item in context.evidence_by_step.values()
        )

        result = self.planner.process(
            assessment.decision,
            (),
            assessment.review_specs,
            self.scenario.case,
            attempts,
        )

        self.assertEqual(result.action_proposals, ())
        self.assertEqual(result.decision.proposed_action_ids, ())

    def test_plan_record_content_is_bound_to_proposal_identity(self):
        context = self._context(self.scenario.case)
        assessment = self.policy.evaluate(context)
        resource, = (
            item for item in self.scenario.case.entities
            if item.entity_type.value == "cloud_resource"
        )
        instance = next(
            item for item in context.evidence_by_step.values()
            if item.operation == "instance_lookup"
        )
        plan = {
            "record_id": "CHG-FB-CLOUD-007-01",
            "record_version": "1",
            "resource_name": resource.normalized_value,
            "instance_id": instance.response["id"],
            "traffic_restrictions": [{"direction": "egress", "peer": "internet"}],
            "retained_access": "approved responder path",
            "continuity_review": "reviewed",
            "preservation_review": "reviewed",
            "verification": ["intended egress restriction is effective"],
            "reversal": "restore the recorded prior policy",
        }
        proposal_ids = []
        for version in ("1", "2"):
            event = Event(
                f"event-cloud-network-plan-{version}",
                "frontier-bank.synthetic",
                "cloud_network_containment_plan",
                "2026-10-23T03:09:00+00:00",
                {**plan, "record_version": version},
            )
            case = replace(self.scenario.case, events=(*self.scenario.case.events, event))
            result = self.planner.process(
                assessment.decision,
                (),
                assessment.review_specs,
                case,
                tuple(context.evidence_by_step.values()),
            )
            proposal, = result.action_proposals
            proposal_ids.append(proposal.proposal_id)
            self.assertIn(EvidenceRef("event", event.event_id), proposal.evidence_refs)

        self.assertNotEqual(proposal_ids[0], proposal_ids[1])

    def _context(self, case):
        attempts = {}
        for index, fixture in enumerate(self.scenario.enrichment_fixtures):
            attempts[f"step-{index}"] = EnrichmentAttempt(
                attempt_id=f"attempt-{fixture.fixture_id}",
                fixture_id=fixture.fixture_id,
                provider=fixture.provider,
                operation=fixture.operation,
                target=fixture.target,
                attempted_at=case.opened_at,
                observed_at=fixture.observed_at,
                evidence_status=fixture.evidence_status,
                attempt_number=1,
                simulated_latency_ms=fixture.modeled_latency_ms,
                response=fixture.response,
                usage_units=fixture.usage_units,
                cost_usd=fixture.cost_usd,
            )
        return PolicyContext(case, attempts, logical_time="2026-10-23T03:10:00+00:00")


if __name__ == "__main__":
    unittest.main()
