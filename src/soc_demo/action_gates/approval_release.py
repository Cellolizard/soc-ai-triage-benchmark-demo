"""Release a pending A3 action after its scoped approvals are verified."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ..actions import (
    AuthorizationContext,
    AuthorizationDecision,
)
from ..action_scripts import ActionSimulationScript
from ..approval_routing import OwnerIdentityBinding, check_pending_route_plan
from ..approvals import ApprovalError, ApprovalRecord, RoleApprovalPolicy, check_role_approvals
from ..domain import (
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionReleaseDecision,
    ActionRoutingStatus,
    ApprovalRole,
    ExperimentRun,
)


def evaluate_a3_release(
    run_id: str,
    gate: ActionGateDecision,
    policy: RoleApprovalPolicy,
    owner_bindings: tuple[OwnerIdentityBinding, ...],
    approval_records: tuple[ApprovalRecord, ...],
    evaluated_at: str,
    action_script: ActionSimulationScript | None,
) -> ActionReleaseDecision:
    """Check the original gate, owner route, approvals, and action fixture."""
    if not isinstance(gate, ActionGateDecision):
        raise ApprovalError("gate must be an ActionGateDecision value")
    if not isinstance(policy, RoleApprovalPolicy):
        raise ApprovalError("policy must be a RoleApprovalPolicy value")
    if action_script is not None and not isinstance(action_script, ActionSimulationScript):
        raise ApprovalError("action_script must be an ActionSimulationScript value")

    request = gate.approval_request
    if request is None:
        raise ApprovalError("gate must contain a pending approval request")
    pending_a3 = (
        gate.outcome is ActionGateOutcome.BLOCKED
        and gate.routing_status is ActionRoutingStatus.A3_APPROVAL_PENDING
        and request.authority_class == "A3"
        and request.required_roles == (
            ApprovalRole.INCIDENT_LEAD_TIER_3,
            ApprovalRole.SERVICE_OWNER,
        )
    )
    conditions = [
        ActionGateCondition(
            "pending_a3_gate",
            _met(pending_a3),
            "pending_a3_gate_verified" if pending_a3 else "pending_a3_gate_missing",
        ),
    ]
    original_conditions = tuple(
        condition for condition in gate.conditions
        if condition.condition_id != "ordinary_mailbox"
    )
    mailbox_condition = next(
        (condition for condition in gate.conditions
         if condition.condition_id == "ordinary_mailbox"),
        None,
    )
    prior_conditions_met = (
        bool(original_conditions)
        and all(condition.status is ActionGateConditionStatus.MET
                for condition in original_conditions)
        and mailbox_condition is not None
        and mailbox_condition.status is ActionGateConditionStatus.NOT_MET
        and mailbox_condition.reason_code == "mailbox_not_eligible"
    )
    conditions.append(ActionGateCondition(
        "original_action_prerequisites",
        _met(prior_conditions_met),
        "original_prerequisites_verified" if prior_conditions_met
        else "original_prerequisites_changed_or_incomplete",
    ))

    readiness = check_pending_route_plan(gate, policy, owner_bindings)
    conditions.append(ActionGateCondition(
        "owner_and_exact_scope",
        _met(readiness.can_request),
        readiness.reason_code,
        request.evidence_refs,
    ))
    approval_check = check_role_approvals(
        policy, run_id, gate.proposal, approval_records, evaluated_at,
    )
    conditions.append(ActionGateCondition(
        "role_approvals",
        _met(approval_check.allowed),
        approval_check.reason_code,
        request.evidence_refs,
    ))
    script_matches = action_script is not None and (
        action_script.action_name == gate.proposal.action_name
        and action_script.target == gate.proposal.target
    )
    conditions.append(ActionGateCondition(
        "simulated_action_fixture",
        _met(script_matches),
        "exact_action_fixture_configured" if script_matches
        else "exact_action_fixture_missing",
    ))

    outcome = (
        ActionGateOutcome.ALLOWED
        if all(item.status is ActionGateConditionStatus.MET for item in conditions)
        else ActionGateOutcome.BLOCKED
    )
    owner_binding = readiness.owner_binding
    digest = hashlib.sha256(json.dumps(
        ["a3-release-v1", run_id, gate.gate_id, gate.proposal.proposal_id, evaluated_at],
        separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()
    return ActionReleaseDecision(
        release_id=f"release-{digest[:32]}",
        gate_id=gate.gate_id,
        approval_request_id=request.request_id,
        proposal=gate.proposal,
        outcome=outcome,
        evaluated_at=evaluated_at,
        conditions=tuple(conditions),
        approval_record_ids=approval_check.approval_ids,
        owner_binding_record_id=(
            owner_binding.record_id if owner_binding is not None else None
        ),
    )


@dataclass(frozen=True, slots=True)
class A3ReleaseActionPolicy:
    """Authorize only the proposal in an allowed A3 release decision."""

    version: str = "a3-release-policy-v1"

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        """Require an allowed release tied to the exact action candidate."""
        releases = tuple(
            release for release in context.experiment_run.action_release_decisions
            if release.proposal == context.proposal
            and release.outcome is ActionGateOutcome.ALLOWED
        )
        allowed = len(releases) == 1
        release_id = releases[0].release_id if allowed else "none"
        return AuthorizationDecision(
            authorization_id=f"{context.execution_id}-authorization-{release_id}",
            allowed=allowed,
            reason_code="a3_release_allowed" if allowed else "a3_release_missing",
            effective_risk=context.proposal.risk,
            policy_rule_id=self.version,
        )


def _met(value: bool) -> ActionGateConditionStatus:
    return ActionGateConditionStatus.MET if value else ActionGateConditionStatus.NOT_MET
