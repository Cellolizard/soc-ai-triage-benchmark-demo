"""Verify shared SOC evidence access without prescribing decisions."""

import unittest
from dataclasses import replace
from pathlib import Path

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import EvidenceStatus, ExperimentArm
from soc_demo.errors import WorkflowError
from soc_demo.llm_only import LlmOnlyDecisionComponent
from soc_demo.mcp import McpError, MockMcpServer
from soc_demo.models import ToolCall
from soc_demo.lookup_catalog import enrichment_step, mcp_tools
from soc_demo.scenario_corpus import load_scenario_corpus


CORPUS_ROOT = Path(__file__).parents[1] / "scenarios/frontier-bank/phishing"


class LookupCatalogTest(unittest.TestCase):
    def test_corpus_lookups_deliver_equivalent_evidence_through_all_five_arms(self):
        tools = mcp_tools()
        by_operation = {(tool.provider, tool.operation): tool for tool in tools}
        statuses = set()
        for entry in load_scenario_corpus(CORPUS_ROOT).entries:
            with self.subTest(scenario=entry.scenario.scenario_id):
                scenario = entry.scenario
                selected = tuple(
                    (by_operation[(fixture.provider, fixture.operation)], fixture.target)
                    for fixture in scenario.enrichment_fixtures
                )
                steps = tuple(enrichment_step(tool.name, target)
                              for tool, target in selected)
                baseline = None
                for arm in LEGACY_ARMS:
                    with self.subTest(arm=arm.value):
                        harness = make_harness(arm, scenario)
                        harness.policy.steps = steps
                        if arm is ExperimentArm.LLM_ONLY:
                            harness.component.tool_definitions = tools
                            response = harness.model.responses["llm-decision"]
                            harness.model.responses["llm-decision"] = replace(
                                response, tool_calls=tuple(
                                    ToolCall(f"call-{index}", tool.name, {"target": target})
                                    for index, (tool, target) in enumerate(selected)
                                ),
                            )
                        result = harness.run()
                        self.assertIsNone(result.failure)
                        attempts = result.experiment_run.enrichment_attempts
                        evidence = tuple(tuple(getattr(attempt, field) for field in (
                            "provider", "operation", "target", "fixture_id", "response",
                            "evidence_status", "observed_at", "simulated_latency_ms",
                            "usage_units", "cost_usd",
                        )) for attempt in attempts)
                        if baseline is None:
                            baseline = evidence
                        self.assertEqual(evidence, baseline)
                        self.assertEqual(len(attempts), len(selected))
                        for request in harness.model.calls:
                            self.assertNotIn("ground_truth", request.input)
                            if arm is not ExperimentArm.LLM_ONLY:
                                expected_model_evidence_ids = {
                                    attempt.attempt_id for attempt in attempts
                                }
                                self.assertEqual(set(request.input["enrichment"]),
                                                 expected_model_evidence_ids)
                                self.assertEqual(request.tools, ())
                        for request in harness.typesafe.calls:
                            self.assertNotIn("ground_truth", request.state)
                            expected_typesafe_evidence_ids = (
                                {attempt.attempt_id for attempt in attempts}
                            )
                            self.assertEqual(set(request.state["enrichment"]),
                                             expected_typesafe_evidence_ids)
                        statuses.update(attempt.evidence_status for attempt in attempts)
                self.assertTrue(all(step.fixture_id is None for step in steps))
        self.assertIn(EvidenceStatus.UNAVAILABLE, statuses)

    def test_llm_only_receives_the_catalog_and_executes_only_its_selected_lookup(self):
        scenario = load_scenario_corpus(CORPUS_ROOT).select(
            scenario_ids=("frontier-phishing-credential-001",)
        )[0].scenario
        harness = make_harness(ExperimentArm.LLM_ONLY, scenario)
        response = harness.model.responses["llm-decision"]
        harness.model.responses["llm-decision"] = replace(response, tool_calls=(
            ToolCall("selected-identity", "lookup_identity_context",
                     {"target": "user-credential-001"}),
        ))
        harness.component = LlmOnlyDecisionComponent(harness.model, mcp_tools())

        result = harness.run()

        self.assertIsNone(result.failure)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.experiment_run.enrichment_attempts[0].operation, "user_lookup")
        first, second = harness.model.calls
        self.assertEqual(set(first.input), {"case", "decision_contract", "tool_results"})
        self.assertEqual(first.input["tool_results"], [])
        self.assertEqual(first.tools, tuple(tool.to_model_definition()
                                           for tool in mcp_tools()))
        self.assertEqual(len(second.input["tool_results"]), 1)
        self.assertEqual(second.input["tool_results"][0]["output"]["operation"], "user_lookup")
        self.assertNotIn("ground_truth", second.input)

    def test_step_identity_and_tool_declarations_are_isolated(self):
        first = enrichment_step("lookup_url_reputation", "https://a.example.invalid")
        second = enrichment_step("lookup_url_reputation", "https://b.example.invalid")
        repeated = enrichment_step("lookup_url_reputation", "https://a.example.invalid")
        domain = enrichment_step("lookup_domain_reputation", "a.example.invalid")
        supplier = enrichment_step("lookup_supplier_context", "a.example.invalid")
        mailbox = enrichment_step("lookup_mailbox_profile", "user-1")
        message_scope = enrichment_step("lookup_message_containment_scope", "message-1")
        asset_record = enrichment_step("lookup_asset_record", "fb-wks-042")
        cloud_resource = enrichment_step(
            "lookup_cloud_resource_context", "projects/frontier-bank-prod"
        )
        cloud_instance = enrichment_step(
            "lookup_cloud_instance_context",
            "projects/frontier-bank-prod/zones/us-central1-a/instances/vm-1",
        )
        self.assertEqual(first, repeated)
        self.assertNotEqual(first.step_id, second.step_id)
        self.assertNotEqual(domain.step_id, supplier.step_id)
        self.assertEqual((mailbox.provider, mailbox.operation, mailbox.target), (
            "Frontier Messaging Directory", "mailbox_profile_lookup", "user-1",
        ))
        self.assertEqual((message_scope.provider, message_scope.operation, message_scope.target), (
            "Frontier Messaging Directory", "message_containment_scope_lookup", "message-1",
        ))
        self.assertEqual((asset_record.provider, asset_record.operation, asset_record.target), (
            "ServiceNow CMDB", "configuration_item_lookup", "fb-wks-042",
        ))
        self.assertEqual((cloud_resource.provider, cloud_resource.operation,
                          cloud_resource.target), (
            "Google Cloud", "resource_lookup", "projects/frontier-bank-prod",
        ))
        self.assertEqual((cloud_instance.provider, cloud_instance.operation,
                          cloud_instance.target), (
            "Google Cloud", "instance_lookup",
            "projects/frontier-bank-prod/zones/us-central1-a/instances/vm-1",
        ))
        self.assertIn(
            ("Frontier Messaging Directory", "mailbox_profile_lookup"),
            {(tool.provider, tool.operation) for tool in mcp_tools()},
        )
        self.assertIn(
            ("Frontier Messaging Directory", "message_containment_scope_lookup"),
            {(tool.provider, tool.operation) for tool in mcp_tools()},
        )
        self.assertIn(
            ("ServiceNow CMDB", "configuration_item_lookup"),
            {(tool.provider, tool.operation) for tool in mcp_tools()},
        )
        self.assertIn(
            ("Google Cloud", "resource_lookup"),
            {(tool.provider, tool.operation) for tool in mcp_tools()},
        )
        self.assertIn(
            ("Google Cloud", "instance_lookup"),
            {(tool.provider, tool.operation) for tool in mcp_tools()},
        )
        tools = mcp_tools()
        tools[0].parameters["properties"].clear()
        self.assertIn("target", mcp_tools()[0].parameters["properties"])
        with self.assertRaisesRegex(WorkflowError, "unknown lookup"):
            enrichment_step("typo", first.target)

    def test_closed_tool_schema_rejects_unsupported_filters_before_lookup(self):
        scenario = load_scenario_corpus(CORPUS_ROOT).select(limit=1)[0].scenario
        server = MockMcpServer(mcp_tools(), scenario.enrichment_fixtures)
        with self.assertRaisesRegex(McpError, "undeclared arguments"):
            server.call(
                "test-run", ToolCall("test-call", "lookup_payment_context", {
                    "target": "payment-bec-pending-001", "status": "sent",
                }), scenario.case.opened_at,
            )
        self.assertEqual(server.history, ())


if __name__ == "__main__":
    unittest.main()
