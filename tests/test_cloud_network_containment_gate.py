"""Verify cloud containment stays blocked until scoped approval is ready."""

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.api_contracts import PolicyContext
from soc_demo.domain import (
    ActionGateOutcome,
    ActionRoutingStatus,
    AnalystTier,
    ApprovalRole,
    EnrichmentAttempt,
    Event,
    EvidenceRef,
)
from soc_demo.experiment import ReviewStep
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog


ROOT = Path(__file__).parents[1]
SCENARIO_PATH = ROOT / "scenarios/frontier-bank/compromised-cloud-workload"
SOP_PATH = ROOT / "sops/frontier-bank/compromised-cloud-workload-requirements.json"
EVALUATED_AT = "2026-10-23T03:10:00+00:00"


class CloudNetworkContainmentGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from soc_demo.cloud_workload_assessment import CloudWorkloadAssessmentPolicy
        from soc_demo.cloud_workload_response import CloudWorkloadResponsePlanner

        cls.bundle = load_sop_markdown_bundle_file(SOP_PATH)
        cls.catalog = SopBundleCatalog((cls.bundle,))
        cls.scenario, = load_scenario_corpus(
            SCENARIO_PATH, sop_catalog=cls.catalog,
        ).scenarios
        cls.policy = CloudWorkloadAssessmentPolicy(
            cls.catalog.resolve(cls.scenario.sop_bundle_ref),
            review_step=ReviewStep(AnalystTier.TIER_2, 300_000, 180_000),
        )
        cls.response_planner = CloudWorkloadResponsePlanner()

    def test_unknown_network_and_missing_plan_do_not_request_a3_approval(self):
        case = self.scenario.case
        context = self._context(case)
        decision, proposal, attempts = self._proposal(case, context)

        gate = self._evaluate(proposal, decision, case, attempts)

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.UNRESOLVED)
        self.assertIsNone(gate.approval_request)
        conditions = {item.condition_id: item for item in gate.conditions}
        self.assertEqual(conditions["effective_network_policy"].reason_code,
                         "network_policy_coverage_unknown")
        self.assertEqual(conditions["containment_plan"].reason_code,
                         "network_plan_missing_or_ambiguous")
        self.assertEqual(conditions["service_continuity"].reason_code,
                         "failover_readiness_unverified")

    def test_verified_exact_plan_routes_distinct_tier_three_and_owner_approvers(self):
        case, context = self._execution_ready_case()
        decision, proposal, attempts = self._proposal(case, context)

        gate = self._evaluate(proposal, decision, case, attempts)

        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
        request = gate.approval_request
        self.assertIsNotNone(request)
        self.assertEqual(request.accountable_owner_id, "identity-cloud-ledger-owner-007")
        self.assertEqual(request.required_roles, (
            ApprovalRole.INCIDENT_LEAD_TIER_3,
            ApprovalRole.SERVICE_OWNER,
        ))
        self.assertEqual(
            {item.artifact_id for item in request.requirement_refs},
            {"AUTH-02", "AUTH-04"},
        )
        self.assertEqual(gate.requirement_ref.artifact_id, "CW-VM-03")
        self.assertIn(EvidenceRef("event", "event-cloud-network-plan-ready"),
                      request.evidence_refs)

    def test_plan_record_change_invalidates_saved_approval_route(self):
        from soc_demo.action_gates.cloud_network_containment import (
            routing_matches_gate,
        )

        case, context = self._execution_ready_case()
        decision, proposal, attempts = self._proposal(case, context)
        gate = self._evaluate(proposal, decision, case, attempts)
        plan_event = next(
            event for event in case.events
            if event.event_id == "event-cloud-network-plan-ready"
        )
        changed_event = replace(
            plan_event,
            payload={**plan_event.payload, "reversal_method": "different restoration"},
        )
        changed_case = replace(
            case,
            events=tuple(
                changed_event if item.event_id == plan_event.event_id else item
                for item in case.events
            ),
        )

        self.assertFalse(routing_matches_gate(
            gate, changed_case, decision, attempts, self.catalog.resolve(
                self.scenario.sop_bundle_ref
            ),
        ))

    def test_shared_action_gate_registry_dispatches_cloud_containment(self):
        from soc_demo.action_gates import evaluate_action_gates

        case, context = self._execution_ready_case()
        decision, proposal, attempts = self._proposal(case, context)

        gates = evaluate_action_gates(
            (proposal,), decision, case, attempts,
            self.catalog.resolve(self.scenario.sop_bundle_ref), EVALUATED_AT,
        )

        self.assertEqual(gates, (self._evaluate(proposal, decision, case, attempts),))

    def test_legal_restriction_requires_direction_before_a3_request(self):
        case, context = self._execution_ready_case()
        step_id, asset = next(
            (step, item) for step, item in context.evidence_by_step.items()
            if item.operation == "configuration_item_lookup"
        )
        evidence = dict(context.evidence_by_step)
        evidence[step_id] = replace(
            asset, response={**asset.response, "legal_restriction": True},
        )
        context = replace(context, evidence_by_step=evidence)
        decision, proposal, attempts = self._proposal(case, context)

        gate = self._evaluate(proposal, decision, case, attempts)

        self.assertIs(gate.routing_status, ActionRoutingStatus.LEGAL_DIRECTION_PENDING)
        self.assertIsNone(gate.approval_request)
        condition = next(item for item in gate.conditions
                         if item.condition_id == "legal_direction")
        self.assertEqual(condition.reason_code, "legal_direction_required")

    def _evaluate(self, proposal, decision, case, attempts):
        from soc_demo.action_gates.cloud_network_containment import (
            evaluate_cloud_network_containment,
        )

        return evaluate_cloud_network_containment(
            proposal,
            decision,
            case,
            attempts,
            self.catalog.resolve(self.scenario.sop_bundle_ref),
            EVALUATED_AT,
        )

    def _proposal(self, case, context):
        assessment = self.policy.evaluate(context)
        response = self.response_planner.process(
            assessment.decision,
            (),
            assessment.review_specs,
            case,
            tuple(context.evidence_by_step.values()),
        )
        proposal, = response.action_proposals
        return response.decision, proposal, tuple(context.evidence_by_step.values())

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
        return PolicyContext(case, attempts, logical_time=EVALUATED_AT)

    def _execution_ready_case(self):
        from soc_demo.domain import Case

        case = self.scenario.case
        context = self._context(case)
        resource, = (
            entity for entity in case.entities
            if entity.entity_type.value == "cloud_resource"
        )
        instance = next(
            attempt for attempt in context.evidence_by_step.values()
            if attempt.operation == "instance_lookup"
        )
        network_step, network_attempt = next(
            (step, attempt) for step, attempt in context.evidence_by_step.items()
            if attempt.operation == "network_policy_lookup"
        )
        asset_step, asset_attempt = next(
            (step, attempt) for step, attempt in context.evidence_by_step.items()
            if attempt.operation == "configuration_item_lookup"
        )
        fingerprint = "policy-fingerprint-ledger-007-v1"
        evidence = dict(context.evidence_by_step)
        evidence[network_step] = replace(
            network_attempt,
            response={
                "resource_name": resource.normalized_value,
                "instance_id": instance.response["id"],
                "effective_policy_coverage": "complete",
                "network_containment_state": "not_contained",
                "policy_fingerprint": fingerprint,
            },
        )
        evidence[asset_step] = replace(
            asset_attempt,
            response={**asset_attempt.response, "failover_readiness": "ready"},
        )
        plan = {
            "record_id": "CHG-FB-CLOUD-007-01",
            "record_version": "1",
            "plan_id": "cloud-restrict-ledger-007-v1",
            "resource_name": resource.normalized_value,
            "instance_id": instance.response["id"],
            "owner_identity": "identity-cloud-ledger-owner-007",
            "policy_fingerprint": fingerprint,
            "affected_resources": [resource.normalized_value],
            "traffic_restrictions": [
                {"direction": "egress", "action": "deny", "peer": "internet"},
            ],
            "retained_investigation_access": "frontier-responder-network",
            "continuity_assessment": {
                "status": "verified",
                "failover_readiness": "ready",
                "record_id": "SCTASK-FB-CLOUD-007-FAILOVER",
            },
            "preservation_review": {
                "status": "verified",
                "record_id": "SCTASK-FB-CLOUD-007-PRESERVATION",
            },
            "implementation_scope": "Apply the listed rules to the exact VM interface.",
            "reversal_method": "Restore the recorded pre-change policy set.",
            "verification_criteria": [
                "The intended egress restriction is effective.",
                "Responder access remains available.",
            ],
            "restriction_owner": "identity-cloud-operations-007",
            "operator_identity": "identity-cloud-operations-007",
            "review_deadline": "2026-10-24T03:10:00+00:00",
        }
        plan["plan_digest"] = hashlib.sha256(json.dumps(
            plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        event = Event(
            "event-cloud-network-plan-ready",
            "frontier-bank.synthetic",
            "cloud_network_containment_plan",
            "2026-10-23T03:09:00+00:00",
            plan,
        )
        case = replace(case, events=(*case.events, event))
        context = replace(context, case=case, evidence_by_step=evidence)
        return case, context


if __name__ == "__main__":
    unittest.main()
