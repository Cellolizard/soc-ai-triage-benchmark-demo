"""Verify owner identity and scoped roles before requesting A3 approval."""

import unittest
from dataclasses import replace

from soc_demo.approval_routing import (
    OwnerIdentityBinding,
    check_pending_route_plan,
)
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
    ActionTargetScope,
    ArtifactRef,
    EvidenceRef,
    PendingApprovalRequest,
)


TIME = "2026-09-18T09:00:00+00:00"
LEAD = RoleGrant(ApprovalRole.INCIDENT_LEAD_TIER_3, "request-scope")
OWNER = RoleGrant(ApprovalRole.SERVICE_OWNER, "request-scope")


def pending_gate():
    profile_ref = EvidenceRef("enrichment", "mailbox-profile-1")
    proposal = ActionProposal(
        "proposal-1", "quarantine_message", "message-1", ActionRisk.MEDIUM,
        False, "phishing-response-planner", TIME,
        evidence_refs=(profile_ref,),
        target_scope=ActionTargetScope("message-1", "recipient-1"),
    )
    request = PendingApprovalRequest(
        "approval-request-1", "auth-03-gate-1", proposal.proposal_id, "A3",
        proposal.proposed_by, "mailbox-owner-1",
        (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER), TIME,
        (ArtifactRef("AUTH-02", "sop-v1", "0" * 64),
         ArtifactRef("AUTH-04", "sop-v1", "1" * 64)),
        (profile_ref,),
    )
    return ActionGateDecision(
        "auth-03-gate-1", "2", proposal, ActionGateOutcome.BLOCKED, TIME,
        (ActionGateCondition("ordinary_mailbox", ActionGateConditionStatus.NOT_MET,
                             "mailbox_not_eligible", (profile_ref,)),),
        approval_request=request,
        routing_status=ActionRoutingStatus.A3_APPROVAL_PENDING,
    )


def role_policy():
    scope = AuthorityScope("request-scope", (("quarantine_message", "message-1"),))
    principals = (
        ApprovalPrincipal("requester-service", False, None, ()),
        ApprovalPrincipal("lead-1", True, "person-lead-1", (LEAD,)),
        ApprovalPrincipal("owner-1", True, "person-owner-1", (OWNER,)),
    )
    plan = ApprovalPlan(
        "proposal-1", "requester-service",
        (ApprovalRequirement("lead-approval", LEAD),
         ApprovalRequirement("owner-approval", OWNER)),
        independent=True, distinct_approvers=True,
    )
    return RoleApprovalPolicy("role-policy-v1", principals, (scope,), (plan,))


class PendingApprovalRoutingTest(unittest.TestCase):
    def test_exact_plan_requires_trusted_owner_binding_and_narrow_scope(self):
        gate = pending_gate()
        policy = role_policy()
        binding = OwnerIdentityBinding(
            "mailbox-owner-1", "owner-1", "directory-owner-binding-1",
        )

        ready = check_pending_route_plan(gate, policy, (binding,))

        self.assertTrue(ready.can_request)
        self.assertEqual(ready.plan, policy.plans[0])
        self.assertEqual(ready.owner_binding, binding)
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)

        variants = (
            (policy, (), "owner_binding_missing"),
            (policy, (replace(binding, source_owner_id="other-owner"),),
             "owner_binding_missing"),
            (policy, (replace(binding, principal_id="lead-1"),),
             "accountable_owner_role_missing"),
            (policy, (binding, replace(binding, record_id="other-binding")),
             "owner_binding_ambiguous"),
            (replace(policy, scopes=(AuthorityScope("request-scope", (
                ("quarantine_message", "message-1"),
                ("quarantine_message", "other-message"),
            )),)), (binding,), "approval_scope_not_exact"),
            (replace(policy, plans=()), (binding,), "approval_plan_missing"),
            (replace(policy, plans=(replace(policy.plans[0], requirements=(
                ApprovalRequirement("owner-approval", OWNER),
            )),)), (binding,), "approval_roles_not_exact"),
        )
        for configured, bindings, reason in variants:
            with self.subTest(reason=reason):
                checked = check_pending_route_plan(gate, configured, bindings)
                self.assertFalse(checked.can_request)
                self.assertEqual(checked.reason_code, reason)

    def test_requester_and_approvers_need_distinct_authorized_people(self):
        gate = pending_gate()
        policy = role_policy()
        binding = OwnerIdentityBinding(
            "mailbox-owner-1", "owner-1", "directory-owner-binding-1",
        )
        requester, lead, owner = policy.principals
        variants = (
            (replace(policy, plans=(replace(policy.plans[0], independent=False),)),
             "independence_required"),
            (replace(policy, plans=(replace(policy.plans[0], distinct_approvers=False),)),
             "distinct_approvers_required"),
            (replace(policy, principals=(requester, replace(lead,
                person_id=owner.person_id), owner)), "distinct_humans_unavailable"),
            (replace(policy, principals=(replace(requester, human=True,
                person_id=owner.person_id), lead, owner)), "requester_is_owner"),
        )
        for configured, reason in variants:
            with self.subTest(reason=reason):
                checked = check_pending_route_plan(gate, configured, (binding,))
                self.assertFalse(checked.can_request)
                self.assertEqual(checked.reason_code, reason)

        no_request = replace(gate, approval_request=None, routing_status=None)
        checked = check_pending_route_plan(no_request, policy, (binding,))
        self.assertFalse(checked.can_request)
        self.assertEqual(checked.reason_code, "no_pending_request")
