"""Check whether a pending action route can request scoped human approvals."""

from __future__ import annotations

from dataclasses import dataclass

from .approvals import ApprovalError, ApprovalPlan, RoleApprovalPolicy
from .domain import ActionGateDecision, ApprovalRole


@dataclass(frozen=True, slots=True)
class OwnerIdentityBinding:
    """Record a source owner ID, directory principal, and mapping record."""

    source_owner_id: str
    principal_id: str
    record_id: str

    def __post_init__(self) -> None:
        for name in ("source_owner_id", "principal_id", "record_id"):
            value = getattr(self, name)
            if (
                not isinstance(value, str) or not value.strip()
                or any(char.isspace() for char in value)
            ):
                raise ApprovalError(f"{name} must be a non-empty string without whitespace")


@dataclass(frozen=True, slots=True)
class RoutePlanReadiness:
    """Report request readiness without granting or recording an approval."""

    can_request: bool
    reason_code: str
    plan: ApprovalPlan | None = None
    owner_binding: OwnerIdentityBinding | None = None


def check_pending_route_plan(
    gate: ActionGateDecision,
    policy: RoleApprovalPolicy,
    owner_bindings: tuple[OwnerIdentityBinding, ...],
) -> RoutePlanReadiness:
    """Require an exact A2 or A3 plan and attributable human identities."""
    if not isinstance(gate, ActionGateDecision):
        raise ApprovalError("gate must be an ActionGateDecision value")
    if not isinstance(policy, RoleApprovalPolicy):
        raise ApprovalError("policy must be a RoleApprovalPolicy value")
    try:
        bindings = tuple(owner_bindings)
    except TypeError as error:
        raise ApprovalError("owner_bindings must be iterable") from error
    if any(not isinstance(binding, OwnerIdentityBinding) for binding in bindings):
        raise ApprovalError("owner_bindings must contain OwnerIdentityBinding values")

    request = gate.approval_request
    if request is None:
        return RoutePlanReadiness(False, "no_pending_request")
    expected_roles = {
        "A2": (ApprovalRole.SECURITY_TIER_2,),
        "A3": (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER),
    }.get(request.authority_class)
    if expected_roles is None or request.required_roles != expected_roles:
        return RoutePlanReadiness(False, "approval_roles_not_exact")
    plan = next((item for item in policy.plans if item.proposal_id == request.proposal_id), None)
    if plan is None:
        return RoutePlanReadiness(False, "approval_plan_missing")
    if not plan.independent:
        return RoutePlanReadiness(False, "independence_required")
    if not plan.distinct_approvers:
        return RoutePlanReadiness(False, "distinct_approvers_required")
    if len(plan.requirements) != len(request.required_roles) or {
        item.authority.role for item in plan.requirements
    } != set(request.required_roles):
        return RoutePlanReadiness(False, "approval_roles_not_exact")

    scopes = {scope.scope_id: scope for scope in policy.scopes}
    exact_target = ((gate.proposal.action_name, gate.proposal.target),)
    if any(scopes[item.authority.scope].action_targets != exact_target
           for item in plan.requirements):
        return RoutePlanReadiness(False, "approval_scope_not_exact")

    matches = [binding for binding in bindings
               if binding.source_owner_id == request.accountable_owner_id]
    if not matches:
        return RoutePlanReadiness(False, "owner_binding_missing")
    if len(matches) != 1:
        return RoutePlanReadiness(False, "owner_binding_ambiguous")
    binding = matches[0]
    principals = {principal.principal_id: principal for principal in policy.principals}
    owner = principals.get(binding.principal_id)
    if owner is None or not owner.human:
        return RoutePlanReadiness(False, "accountable_owner_identity_missing")
    if request.authority_class == "A3":
        owner_grant = next(item.authority for item in plan.requirements
                           if item.authority.role is ApprovalRole.SERVICE_OWNER)
        if owner_grant not in owner.grants:
            return RoutePlanReadiness(False, "accountable_owner_role_missing")

    requester = principals[plan.requester_id]
    if owner.principal_id == requester.principal_id or (
        requester.human and owner.person_id == requester.person_id
    ):
        return RoutePlanReadiness(False, "requester_is_owner")
    approver_role = (
        ApprovalRole.INCIDENT_LEAD_TIER_3
        if request.authority_class == "A3" else ApprovalRole.SECURITY_TIER_2
    )
    approver_grant = next(item.authority for item in plan.requirements
                          if item.authority.role is approver_role)
    if not any(
        principal.human and approver_grant in principal.grants
        and principal.person_id != owner.person_id
        and (not requester.human or principal.person_id != requester.person_id)
        for principal in policy.principals
    ):
        return RoutePlanReadiness(False, "distinct_humans_unavailable")
    return RoutePlanReadiness(True, "approval_request_ready", plan, binding)
