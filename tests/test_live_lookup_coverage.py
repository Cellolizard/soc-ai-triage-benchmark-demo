"""Protect scoped tool coverage and common live investigation limits."""

import unittest
from pathlib import Path

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import EvidenceStatus, ExperimentArm
from soc_demo.enrichment import EnrichmentError
from soc_demo.live_providers import maximum_provider_calls
from soc_demo.lookup_catalog import mcp_tools
from soc_demo.mcp import MockMcpServer
from soc_demo.models import ToolCall
from soc_demo.scenario_profiles import load_corpus_profile


ROOT = Path(__file__).parents[1]
PROFILES = ROOT / "profiles/frontier-bank"


class LiveLookupCoverageTest(unittest.TestCase):
    def test_scoped_followup_lookups_return_records_or_explicit_unavailability(self):
        cases = (
            ("endpoint-malware-mock-v3.json", "frontier-endpoint-malware-workstation-001",
             "lookup_ip_reputation", "203.0.113.42", EvidenceStatus.UNAVAILABLE),
            ("compromised-cloud-workload-mock-v2.json", "frontier-cloud-workload-gce-compromise-001",
             "lookup_change_record", "SCTASK-FB-CLOUD-007-001", EvidenceStatus.AVAILABLE),
            ("dlp-exfiltration-mock-v2.json", "frontier-dlp-blocked-upload-001",
             "lookup_host_context", "fb-wks-data-042", EvidenceStatus.UNAVAILABLE),
            ("insider-risk-mock-v2.json", "frontier-insider-risk-internal-export-001",
             "lookup_cloud_resource_context", "gs://frontier-restricted-staging", EvidenceStatus.UNAVAILABLE),
        )
        for filename, scenario_id, name, target, expected in cases:
            with self.subTest(scenario=scenario_id):
                profile = load_corpus_profile(PROFILES / filename)
                scenario = next(entry.scenario for entry in profile.entries
                                if entry.scenario.scenario_id == scenario_id)
                server = MockMcpServer(mcp_tools(), scenario.enrichment_fixtures)
                result = server.call("coverage-check", ToolCall("lookup-1", name, {"target": target}),
                                     scenario.case.opened_at)
                self.assertIs(result.enrichment_attempt.evidence_status, expected)
                if expected is EvidenceStatus.UNAVAILABLE:
                    self.assertIsNone(result.enrichment_attempt.response)
                else:
                    event = next(event for event in scenario.case.events
                                 if event.payload.get("record_id") == target)
                    self.assertEqual(result.enrichment_attempt.response, event.payload)
                with self.assertRaises(EnrichmentError):
                    server.call("coverage-check", ToolCall("unscoped", name, {"target": "unscoped-target"}),
                                scenario.case.opened_at)

    def test_revisions_keep_shared_process_and_labels_with_ten_tool_calls(self):
        versions = (
            ("phishing-mock-v3.json", "phishing-mock-v4.json"),
            ("endpoint-malware-mock-v2.json", "endpoint-malware-mock-v3.json"),
            ("compromised-cloud-workload-mock-v1.json", "compromised-cloud-workload-mock-v2.json"),
            ("dlp-exfiltration-mock-v1.json", "dlp-exfiltration-mock-v2.json"),
            ("insider-risk-mock-v1.json", "insider-risk-mock-v2.json"),
        )
        for old, new in versions:
            with self.subTest(profile=new):
                before = load_corpus_profile(PROFILES / old)
                after = load_corpus_profile(PROFILES / new)
                self.assertEqual(after.assembly.max_mcp_tool_calls, 10)
                self.assertEqual(maximum_provider_calls(LEGACY_ARMS, 1,
                                                       after.assembly.max_mcp_tool_calls), 8)
                original = {entry.scenario.scenario_id: entry.scenario for entry in before.entries}
                for entry in after.entries:
                    self.assertEqual(entry.scenario.sop_bundle_ref,
                                     original[entry.scenario.scenario_id].sop_bundle_ref)
                    self.assertEqual(entry.scenario.ground_truth,
                                     original[entry.scenario.scenario_id].ground_truth)
                for arm in LEGACY_ARMS:
                    self.assertEqual(before.factories[arm].decision_contract,
                                     after.factories[arm].decision_contract)
        self.assertEqual(load_corpus_profile(PROFILES / "insider-risk-mock-v1.json")
                         .assembly.max_mcp_tool_calls, 10)
