"""Verify endpoint isolation authority and evidence requirements."""

import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.action_gates import evaluate_action_gates, routing_matches_gate
from soc_demo.action_gates.endpoint_isolation import evaluate_endpoint_isolation
from soc_demo.domain import (
    ActionGateOutcome,
    ActionProposal,
    ActionRisk,
    ActionRoutingStatus,
    AnalystTier,
    ApprovalRole,
    ExperimentArm,
)
from soc_demo.experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    ReviewStep,
)
from soc_demo.endpoint_malware_assessment import EndpointMalwareAssessmentPolicy
from soc_demo.run_capture import capture_run
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from fault_support import make_harness
from test_endpoint_malware_assessment import context_for


ROOT = Path(__file__).parents[1]
CORPUS_ROOT = ROOT / "scenarios/frontier-bank/endpoint-malware"
SOP_PATH = ROOT / "sops/frontier-bank/endpoint-malware-requirements.json"


class CandidateComponent:
    """Return one endpoint proposal for shared runner validation."""

    def __init__(self, decision, proposal, attempts):
        self.result = DecisionResult(
            decision,
            action_proposals=(proposal,),
            enrichment_attempts=attempts,
            component_version="endpoint-isolation-gate-test-v1",
        )

    def decide(self, experiment_input):
        return self.result


class EndpointIsolationGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = load_sop_markdown_bundle_file(SOP_PATH)
        cls.catalog = SopBundleCatalog((bundle,))
        cls.resolved = cls.catalog.resolve(cls.catalog.references[0])
        cls.scenarios = {
            entry.scenario.scenario_id: entry.scenario
            for entry in load_scenario_corpus(
                CORPUS_ROOT, sop_catalog=cls.catalog,
            ).entries
        }
        cls.policy = EndpointMalwareAssessmentPolicy(
            cls.resolved,
            review_step=ReviewStep(AnalystTier.TIER_2, 300_000, 90_000),
        )

    def candidate(self, scenario_id):
        scenario = self.scenarios[scenario_id]
        context = context_for(scenario)
        assessment = self.policy.evaluate(context)
        selected = tuple(
            judgment for judgment in assessment.decision.judgments
            if judgment.question_id in {
                "host_identity", "asset_classification", "host_containment_state",
                "process_execution", "containment_eligibility",
            }
        )
        evidence_refs = tuple(dict.fromkeys(
            reference for judgment in selected for reference in judgment.evidence_refs
        ))
        host = next(
            entity for entity in context.case.entities
            if entity.entity_type.value == "host"
        )
        risk = ActionRisk.HIGH if scenario_id.endswith("server-001") else ActionRisk.MEDIUM
        proposal = ActionProposal(
            f"proposal-isolate-{host.normalized_value}",
            "isolate_endpoint",
            host.normalized_value,
            risk,
            True,
            "endpoint-malware-assessment",
            context.logical_time,
            evidence_refs=evidence_refs,
        )
        decision = replace(
            assessment.decision,
            proposed_action_ids=(proposal.proposal_id,),
            evidence_refs=evidence_refs,
        )
        attempts = tuple(context.evidence_by_step.values())
        gate = evaluate_endpoint_isolation(
            proposal, decision, context.case, attempts, self.resolved, context.logical_time,
        )
        return context, proposal, decision, attempts, gate

    def test_ordinary_endpoint_routes_to_independent_tier_two_authority(self):
        context, proposal, _, _, gate = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.A2_APPROVAL_PENDING)
        self.assertEqual(gate.proposal, proposal)
        self.assertEqual(gate.approval_request.authority_class, "A2")
        self.assertEqual(gate.approval_request.required_roles, (ApprovalRole.SECURITY_TIER_2,))
        self.assertEqual(
            {reference.artifact_id for reference in gate.approval_request.requirement_refs},
            {"AUTH-02", "EM-HI-03"},
        )
        self.assertEqual(
            gate.approval_request.accountable_owner_id,
            "identity-endpoint-owner-042",
        )
        self.assertTrue(all(
            reference in proposal.evidence_refs
            for reference in gate.approval_request.evidence_refs
        ))
        self.assertEqual(context.case.case_id, "case-frontier-endpoint-malware-workstation-001")

    def test_shared_gate_dispatch_registers_endpoint_isolation(self):
        context, proposal, decision, attempts, _ = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )

        gates = evaluate_action_gates(
            (proposal,),
            decision,
            context.case,
            attempts,
            self.resolved,
            context.logical_time,
        )

        self.assertEqual(len(gates), 1)
        self.assertEqual(gates[0].proposal.action_name, "isolate_endpoint")
        self.assertIs(gates[0].routing_status, ActionRoutingStatus.A2_APPROVAL_PENDING)

    def test_runner_snapshot_revalidates_endpoint_gate_against_cmdb_and_sop(self):
        scenario_id = "frontier-endpoint-malware-workstation-001"
        context, proposal, decision, attempts, _ = self.candidate(scenario_id)
        scenario = self.scenarios[scenario_id]
        harness = make_harness(
            ExperimentArm.API_ONLY,
            scenario,
            decision_contract=self.policy.contract,
        )
        inputs = ExperimentInput(
            replace(harness.experiment_input.spec, started_at=context.logical_time),
            scenario,
            self.resolved,
            decision_contract=self.policy.contract,
        )

        result = ExperimentRunner().run(
            inputs,
            CandidateComponent(decision, proposal, attempts),
            harness.analyst,
        )
        snapshot = capture_run(inputs, result)

        self.assertEqual(snapshot.metrics.action_proposal_count, 0)
        self.assertEqual(result.experiment_run.action_attempts, ())
        self.assertEqual(len(result.experiment_run.action_gate_decisions), 1)
        self.assertIs(
            result.experiment_run.action_gate_decisions[0].routing_status,
            ActionRoutingStatus.A2_APPROVAL_PENDING,
        )

    def test_protected_server_routes_to_distinct_tier_three_and_service_owner_roles(self):
        _, _, _, _, gate = self.candidate("frontier-endpoint-malware-server-001")

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
        self.assertEqual(gate.approval_request.authority_class, "A3")
        self.assertEqual(gate.approval_request.required_roles, (
            ApprovalRole.INCIDENT_LEAD_TIER_3,
            ApprovalRole.SERVICE_OWNER,
        ))
        self.assertEqual(
            {reference.artifact_id for reference in gate.approval_request.requirement_refs},
            {"AUTH-02", "AUTH-04"},
        )
        self.assertEqual(
            gate.approval_request.accountable_owner_id,
            "identity-payment-platform-owner-017",
        )

    def test_critical_ci_with_ordinary_label_uses_the_protected_route(self):
        context, proposal, decision, attempts, _ = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )
        changed_attempts = tuple(
            replace(attempt, response={**attempt.response, "criticality": "critical"})
            if attempt.provider == "ServiceNow CMDB" else attempt
            for attempt in attempts
        )
        protected_proposal = replace(proposal, risk=ActionRisk.HIGH)

        gate = evaluate_endpoint_isolation(
            protected_proposal, decision, context.case, changed_attempts,
            self.resolved, context.logical_time,
        )

        self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
        self.assertEqual(gate.approval_request.authority_class, "A3")

    def test_unknown_ci_criticality_does_not_route_to_tier_two(self):
        context, proposal, decision, attempts, _ = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )
        changed_attempts = tuple(
            replace(attempt, response={**attempt.response, "criticality": "unknown"})
            if attempt.provider == "ServiceNow CMDB" else attempt
            for attempt in attempts
        )

        gate = evaluate_endpoint_isolation(
            proposal, decision, context.case, changed_attempts,
            self.resolved, context.logical_time,
        )

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.UNRESOLVED)
        self.assertIsNone(gate.approval_request)

    def test_stale_or_conflicting_host_state_cannot_create_an_approval_request(self):
        context, proposal, decision, attempts, _ = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )
        original_gate = evaluate_endpoint_isolation(
            proposal, decision, context.case, attempts, self.resolved,
            context.logical_time,
        )
        self.assertTrue(routing_matches_gate(
            original_gate, context.case, decision, attempts, self.resolved,
        ))
        variants = (
            ("ServiceNow CMDB", tuple(
                replace(attempt, response={**attempt.response, "host_id": "other-host"})
                if attempt.provider == "ServiceNow CMDB" else attempt
                for attempt in attempts
            )),
            ("CrowdStrike", tuple(
                replace(attempt, response={**attempt.response, "isolation_status": "contained"})
                if attempt.provider == "CrowdStrike" else attempt
                for attempt in attempts
            )),
        )

        for provider, changed in variants:
            with self.subTest(provider=provider):
                self.assertFalse(routing_matches_gate(
                    original_gate, context.case, decision, changed, self.resolved,
                ))
                gate = evaluate_endpoint_isolation(
                    proposal, decision, context.case, changed, self.resolved,
                    context.logical_time,
                )

                self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
                self.assertIs(gate.routing_status, ActionRoutingStatus.UNRESOLVED)
                self.assertIsNone(gate.approval_request)

    def test_legal_preservation_restriction_routes_for_legal_direction(self):
        context, proposal, decision, attempts, _ = self.candidate(
            "frontier-endpoint-malware-workstation-001",
        )
        changed = tuple(
            replace(attempt, response={**attempt.response, "legal_restriction": True})
            if attempt.provider == "ServiceNow CMDB" else attempt
            for attempt in attempts
        )

        gate = evaluate_endpoint_isolation(
            proposal, decision, context.case, changed, self.resolved,
            context.logical_time,
        )

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.LEGAL_DIRECTION_PENDING)
        self.assertIsNone(gate.approval_request)


if __name__ == "__main__":
    unittest.main()
