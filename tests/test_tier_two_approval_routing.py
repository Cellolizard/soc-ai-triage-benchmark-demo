"""Verify ordinary endpoint approval routes use independent Tier 2 identities."""

import unittest
from dataclasses import replace

from soc_demo.approval_routing import OwnerIdentityBinding, check_pending_route_plan
from soc_demo.approvals import (
    ApprovalPlan,
    ApprovalPrincipal,
    ApprovalRequirement,
    ApprovalRole,
    AuthorityScope,
    RoleApprovalPolicy,
    RoleGrant,
)
from soc_demo.domain import (
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    ActionRisk,
    ActionRoutingStatus,
    ArtifactRef,
    EvidenceRef,
    PendingApprovalRequest,
    SchemaError,
)


TIME = "2026-10-20T09:10:00+00:00"
TIER_TWO = RoleGrant(ApprovalRole.SECURITY_TIER_2, "endpoint-isolation-scope")


def pending_tier_two_gate(roles=(ApprovalRole.SECURITY_TIER_2,)):
    evidence = EvidenceRef("enrichment", "cmdb-attempt")
    proposal = ActionProposal(
        "isolate-workstation", "isolate_endpoint", "fb-wks-042", ActionRisk.MEDIUM,
        True, "endpoint-malware-response", TIME, evidence_refs=(evidence,),
    )
    request = PendingApprovalRequest(
        "approval-request-tier-two", "endpoint-isolation-gate", proposal.proposal_id,
        "A2", proposal.proposed_by, "identity-endpoint-owner-042", roles, TIME,
        (
            ArtifactRef("AUTH-02", "endpoint-sop-v0.1", "2" * 64),
            ArtifactRef("EM-HI-03", "endpoint-sop-v0.1", "3" * 64),
        ),
        (evidence,),
    )
    return ActionGateDecision(
        "endpoint-isolation-gate", "1", proposal, ActionGateOutcome.BLOCKED, TIME,
        (ActionGateCondition(
            "tier_two_approval", ActionGateConditionStatus.NOT_MET,
            "tier_two_approval_required", (evidence,),
        ),),
        approval_request=request,
        routing_status=ActionRoutingStatus.A2_APPROVAL_PENDING,
    )


def tier_two_policy():
    scope = AuthorityScope(
        "endpoint-isolation-scope", (("isolate_endpoint", "fb-wks-042"),),
    )
    owner = ApprovalPrincipal("endpoint-owner", True, "person-owner", ())
    approver = ApprovalPrincipal("tier-two-approver", True, "person-analyst", (TIER_TWO,))
    requester = ApprovalPrincipal("soc-automation", False, None, ())
    plan = ApprovalPlan(
        "isolate-workstation", "soc-automation",
        (ApprovalRequirement("tier-two-approval", TIER_TWO),),
        independent=True,
        distinct_approvers=True,
    )
    return RoleApprovalPolicy("tier-two-policy-v1", (requester, owner, approver), (scope,), (plan,))


class TierTwoApprovalRoutingTest(unittest.TestCase):
    def test_exact_tier_two_route_requires_owner_mapping_and_independent_approver(self) -> None:
        gate = pending_tier_two_gate()
        policy = tier_two_policy()
        binding = OwnerIdentityBinding(
            "identity-endpoint-owner-042", "endpoint-owner", "directory-owner-record-042",
        )

        readiness = check_pending_route_plan(gate, policy, (binding,))

        self.assertTrue(readiness.can_request)
        self.assertEqual(readiness.plan, policy.plans[0])
        self.assertEqual(readiness.owner_binding, binding)
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)

    def test_wrong_scope_or_owner_cannot_satisfy_the_tier_two_route(self) -> None:
        gate = pending_tier_two_gate()
        policy = tier_two_policy()
        binding = OwnerIdentityBinding(
            "identity-endpoint-owner-042", "endpoint-owner", "directory-owner-record-042",
        )

        wrong_scope = replace(policy, scopes=(AuthorityScope(
            "endpoint-isolation-scope", (("isolate_endpoint", "other-host"),),
        ),))
        wrong_owner = (replace(binding, source_owner_id="other-owner"),)

        scope_result = check_pending_route_plan(gate, wrong_scope, (binding,))
        owner_result = check_pending_route_plan(gate, policy, wrong_owner)

        self.assertFalse(scope_result.can_request)
        self.assertEqual(scope_result.reason_code, "approval_scope_not_exact")
        self.assertFalse(owner_result.can_request)
        self.assertEqual(owner_result.reason_code, "owner_binding_missing")

    def test_tier_two_pending_request_does_not_accept_a_tier_three_role_set(self) -> None:
        with self.assertRaisesRegex(SchemaError, "pending approval request must match"):
            pending_tier_two_gate((
                ApprovalRole.INCIDENT_LEAD_TIER_3,
                ApprovalRole.SERVICE_OWNER,
            ))


if __name__ == "__main__":
    unittest.main()
