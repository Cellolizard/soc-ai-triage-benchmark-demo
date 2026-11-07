"""Verify default enrichment selection, evidence boundaries, and accounting."""

import unittest
from dataclasses import replace
from pathlib import Path

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.default_enrichment import DefaultEnrichmentPlanner
from soc_demo.domain import Entity, EntityType, EvidenceStatus, ExperimentArm
from soc_demo.enrichment import EnrichmentError
from soc_demo.enrichment_plan import run_precomputed_enrichment
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ExperimentInput
from soc_demo.lookup_catalog import mcp_tools
from soc_demo.scenario_corpus import load_scenario_corpus
from test_workflow import make_scenario, make_spec


CORPUS_ROOT = Path(__file__).parents[1] / "scenarios/frontier-bank/phishing"


class DefaultEnrichmentTest(unittest.TestCase):
    def test_entity_rules_deduplicate_targets_and_ignore_alert_classification(self):
        case = make_scenario().case
        entities = list(case.entities)
        for index, (kind, value) in enumerate((
            (EntityType.EMAIL_ADDRESS, "analyst@EXAMPLE.invalid."),
            (EntityType.IP_ADDRESS, "2001:0db8:0000::1"),
            (EntityType.URL, "https://[2001:db8::1]/download"),
            (EntityType.EMAIL_ADDRESS, "analyst@[192.0.2.1]"),
            (EntityType.FILE_HASH, "a" * 64),
            (EntityType.HOST, "host-1"),
            (EntityType.USER, "user-1"),
            (EntityType.APPLICATION, "payment-1"),
            (EntityType.CLOUD_RESOURCE, "project-1"),
        )):
            entities.append(Entity(f"entity-{index}", "test", kind, value, value))
        entities.extend(replace(entity, entity_id=f"copy-{entity.entity_id}")
                        for entity in tuple(entities))
        case = replace(case, entities=tuple(entities))
        planner = DefaultEnrichmentPlanner()

        steps = planner.plan(case)

        self.assertEqual({(step.provider, step.operation, step.target) for step in steps}, {
            ("Google Threat Intelligence", "url_lookup", "https://example.invalid/login"),
            ("Google Threat Intelligence", "url_lookup", "https://[2001:db8::1]/download"),
            ("Google Threat Intelligence", "domain_lookup", "example.invalid"),
            ("Google Threat Intelligence", "ip_lookup", "2001:db8::1"),
            ("Google Threat Intelligence", "ip_lookup", "192.0.2.1"),
            ("VirusTotal", "file_hash_lookup", "a" * 64),
            ("CrowdStrike", "host_lookup", "host-1"),
            ("Frontier Identity Directory", "user_lookup", "user-1"),
            ("Google Cloud", "resource_lookup", "project-1"),
        })
        self.assertEqual(len(steps), 9)
        self.assertEqual(steps, planner.plan(replace(
            case, entities=tuple(replace(entity, labels=("untrusted-label",))
                                 for entity in reversed(case.entities)),
            alerts=tuple(replace(alert, alert_type="endpoint_malware", tags=())
                         for alert in case.alerts),
        )))
        ip_tool = next(tool for tool in mcp_tools() if tool.name == "lookup_ip_reputation")
        self.assertEqual((ip_tool.provider, ip_tool.operation),
                         ("Google Threat Intelligence", "ip_lookup"))

    def test_default_pass_runs_each_corpus_case_in_every_api_backed_arm(self):
        planner = DefaultEnrichmentPlanner()
        for entry in load_scenario_corpus(CORPUS_ROOT).entries:
            steps = planner.plan(entry.scenario.case)
            expected = {(step.provider, step.operation, step.target) for step in steps}
            self.assertTrue(expected)
            self.assertTrue(all(step.operation not in {
                "payment_lookup", "supplier_lookup", "audit_log_lookup"
            } for step in steps))
            for arm in LEGACY_ARMS:
                if arm is ExperimentArm.LLM_ONLY:
                    continue
                with self.subTest(scenario=entry.scenario.scenario_id, arm=arm.value):
                    harness = make_harness(arm, entry.scenario)
                    harness.policy.plan = planner.plan

                    result = harness.run()

                    self.assertIsNone(result.failure)
                    attempts = result.experiment_run.enrichment_attempts
                    self.assertEqual(expected, {(item.provider, item.operation, item.target)
                                                for item in attempts})
                    missing = [item for item in attempts
                               if item.evidence_status is EvidenceStatus.MISSING]
                    if entry.scenario.scenario_id == "frontier-phishing-cloud-privileged-001":
                        self.assertEqual(missing, [])
                    else:
                        self.assertTrue(missing)
                    self.assertTrue(all(item.response is None and item.cost_usd is None
                                        for item in missing))
                    self.assertEqual(result.cost.unknown_charge_count,
                                     sum(item.cost_usd is None for item in attempts))

    def test_fixture_omission_does_not_change_selection_or_create_negative_evidence(self):
        scenario = load_scenario_corpus(CORPUS_ROOT).select(limit=1)[0].scenario
        without_fixtures = replace(scenario, enrichment_fixtures=(), ground_truth=None)
        planner = DefaultEnrichmentPlanner()
        expected = planner.plan(scenario.case)
        self.assertEqual(expected, planner.plan(without_fixtures.case))
        with self.assertRaisesRegex(EnrichmentError, "no fixture matches"):
            run_precomputed_enrichment(
                ExperimentInput(make_spec(without_fixtures), without_fixtures), expected
            )

    def test_malformed_supported_observables_fail_planning(self):
        case = make_scenario().case
        for kind, value in (
            (EntityType.IP_ADDRESS, "not-an-ip"),
            (EntityType.URL, "example.invalid/no-scheme"),
            (EntityType.URL, "https://example.invalid:bad/"),
            (EntityType.URL, "https://example.invalid/\npath"),
            (EntityType.EMAIL_ADDRESS, "missing-domain@"),
            (EntityType.EMAIL_ADDRESS, "Name <analyst@example.invalid>"),
        ):
            with self.subTest(value=value), self.assertRaises(WorkflowError):
                DefaultEnrichmentPlanner().plan(replace(case, entities=(replace(
                    case.entities[0], entity_type=kind, normalized_value=value,
                ),)))


if __name__ == "__main__":
    unittest.main()
