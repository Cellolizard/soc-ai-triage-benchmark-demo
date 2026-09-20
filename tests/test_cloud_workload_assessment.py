"""Verify cloud workload evidence assessment and bounded uncertainty."""

import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.api_contracts import PolicyContext
from soc_demo.domain import AnalystTier, EnrichmentAttempt
from soc_demo.experiment import ReviewStep
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog


ROOT = Path(__file__).parents[1]
SCENARIO_ID = "frontier-cloud-workload-gce-compromise-001"
SOP_CATALOG_PATH = ROOT / "sops/frontier-bank/compromised-cloud-workload-requirements.json"
SCENARIO_PATH = ROOT / "scenarios/frontier-bank/compromised-cloud-workload"
LOGICAL_TIME = "2026-10-23T03:10:00+00:00"


class CloudWorkloadAssessmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from soc_demo.cloud_workload_assessment import CloudWorkloadAssessmentPolicy
        from soc_demo.cloud_workload_decision import cloud_workload_decision_contract

        cls.contract = cloud_workload_decision_contract()
        cls.bundle = load_sop_markdown_bundle_file(SOP_CATALOG_PATH)
        cls.scenario, = load_scenario_corpus(
            SCENARIO_PATH,
            sop_catalog=SopBundleCatalog((cls.bundle,)),
        ).scenarios
        cls.policy = CloudWorkloadAssessmentPolicy(
            SopBundleCatalog((cls.bundle,)).resolve(cls.scenario.sop_bundle_ref),
            review_step=ReviewStep(AnalystTier.TIER_2, 300_000, 180_000),
        )

    def test_contract_covers_each_labeled_decision_with_allowed_values(self):
        questions = {item.question_id: item for item in self.contract.questions}
        labels = {item.question_id: item for item in self.scenario.ground_truth.judgments}

        self.assertEqual(set(questions), set(labels))
        for question_id, label in labels.items():
            with self.subTest(question=question_id):
                self.assertTrue(set(label.accepted_values).issubset(
                    questions[question_id].choices
                ))

    def test_default_and_cloud_lookups_support_auditable_assessment(self):
        steps = self.policy.plan(self.scenario.case)
        selected = {(item.provider, item.operation, item.target) for item in steps}
        target = next(
            item.normalized_value for item in self.scenario.case.entities
            if item.entity_type.value == "cloud_resource"
        )
        principal = "ledger-deployer@frontier-bank-prod.iam.gserviceaccount.com"
        host = "gce-ledger-prod-007"

        self.assertIn(("Google Cloud", "resource_lookup", target), selected)
        self.assertIn(("Google Cloud", "instance_lookup", target), selected)
        self.assertIn(("Google Cloud", "network_policy_lookup", target), selected)
        self.assertIn(("Google Cloud", "audit_log_lookup", principal), selected)
        self.assertIn(("ServiceNow CMDB", "configuration_item_lookup", host), selected)

        context = self._context(self.scenario.case)
        result = self.policy.evaluate(context)
        result = self.policy.finalize_routed(result.decision, context)
        judgments = {item.question_id: item for item in result.decision.judgments}

        self.assertEqual(judgments["workload_identity"].value, "resolved")
        self.assertEqual(judgments["asset_classification"].value, "protected")
        self.assertEqual(judgments["configuration_integrity"].value, "unauthorized_change")
        self.assertEqual(judgments["workload_containment_state"].value, "unknown")
        self.assertEqual(judgments["guest_execution"].value, "unknown")
        self.assertEqual(judgments["data_exposure"].value, "unknown")
        self.assertEqual(judgments["containment_eligibility"].value, "supported")
        self.assertTrue(result.decision.escalated)
        self.assertEqual(len(result.review_specs), 1)
        self.assertEqual(result.review_specs[0].steps[0].tier, AnalystTier.TIER_2)
        self.assertEqual(result.action_proposals, ())

    def test_network_containment_requires_complete_current_policy_coverage(self):
        context = self._context(self.scenario.case)
        step_id, attempt = next(
            (step_id, item) for step_id, item in context.evidence_by_step.items()
            if item.operation == "network_policy_lookup"
        )
        target = attempt.target
        instance_id = next(
            fixture.response["id"] for fixture in self.scenario.enrichment_fixtures
            if fixture.operation == "instance_lookup"
        )
        for coverage, expected in (("partial", "unknown"), ("complete", "not_contained")):
            with self.subTest(coverage=coverage):
                evidence = dict(context.evidence_by_step)
                evidence[step_id] = replace(
                    attempt,
                    response={
                        "resource_name": target,
                        "instance_id": instance_id,
                        "network_containment_state": "not_contained",
                        "effective_policy_coverage": coverage,
                    },
                )
                result = self.policy.evaluate(replace(context, evidence_by_step=evidence))
                judgments = {item.question_id: item for item in result.decision.judgments}

                self.assertEqual(
                    judgments["workload_containment_state"].value, expected,
                )

    def test_change_review_without_matching_audit_event_stays_uncertain(self):
        change_event = next(
            item for item in self.scenario.case.events
            if item.event_type == "recorded_change_authorization_review"
        )
        altered_payload = {**change_event.payload, "audit_insert_id": "unrelated-audit-record"}
        case = replace(
            self.scenario.case,
            events=tuple(
                replace(item, payload=altered_payload)
                if item.event_id == change_event.event_id else item
                for item in self.scenario.case.events
            ),
        )
        context = self._context(case)
        result = self.policy.evaluate(context)
        result = self.policy.finalize_routed(result.decision, context)
        judgments = {item.question_id: item for item in result.decision.judgments}

        self.assertEqual(judgments["configuration_integrity"].value, "uncertain")
        self.assertEqual(judgments["containment_eligibility"].value, "unknown")
        self.assertEqual(result.action_proposals, ())

    def _context(self, case):
        attempts = {}
        for index, fixture in enumerate(self.scenario.enrichment_fixtures):
            attempt = EnrichmentAttempt(
                attempt_id=f"attempt-{fixture.fixture_id}",
                fixture_id=fixture.fixture_id,
                provider=fixture.provider,
                operation=fixture.operation,
                target=fixture.target,
                attempted_at=self.scenario.case.opened_at,
                observed_at=fixture.observed_at,
                evidence_status=fixture.evidence_status,
                attempt_number=1,
                simulated_latency_ms=fixture.modeled_latency_ms,
                response=fixture.response,
                usage_units=fixture.usage_units,
                cost_usd=fixture.cost_usd,
            )
            attempts[f"step-{index}"] = attempt
        return PolicyContext(case, attempts, logical_time=LOGICAL_TIME)


if __name__ == "__main__":
    unittest.main()
