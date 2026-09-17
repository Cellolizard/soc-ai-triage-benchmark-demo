"""Check scoped human authority for explicitly configured response proposals."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from .domain import ActionProposal, ReviewOutcome, to_dict
from .errors import WorkflowError


class ApprovalError(WorkflowError):
    """Raised when approval configuration or supplied records are ambiguous."""


class ApprovalRole(str, Enum):
    """Identify human authority without inferring it from an analyst tier."""

    SECURITY_TIER_2 = "security_tier_2"
    INCIDENT_LEAD_TIER_3 = "incident_lead_tier_3"
    SERVICE_OWNER = "service_owner"
    LEGAL = "legal"
    PAYMENT_AUTHORITY = "payment_authority"


@dataclass(frozen=True, slots=True)
class RoleGrant:
    """Grant one role within an exact, caller-defined authority scope."""

    role: ApprovalRole
    scope: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, ApprovalRole):
            raise ApprovalError("role must be an ApprovalRole value")
        _identifier(self.scope, "scope")


@dataclass(frozen=True, slots=True)
class AuthorityScope:
    """Bind an authority scope to enumerated action-name and target pairs."""

    scope_id: str
    action_targets: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _identifier(self.scope_id, "scope_id")
        try:
            values = tuple(self.action_targets)
            if any(isinstance(pair, (str, bytes)) for pair in values):
                raise TypeError("an action and target pair must not be a string")
            pairs = tuple(tuple(pair) for pair in values)
        except TypeError as error:
            raise ApprovalError("action_targets must contain action and target pairs") from error
        if not pairs or any(len(pair) != 2 for pair in pairs):
            raise ApprovalError("action_targets must contain action and target pairs")
        for action, target in pairs:
            _identifier(action, "action name")
            _identifier(target, "target")
        _unique(pairs, "scoped action targets")
        object.__setattr__(self, "action_targets", pairs)


@dataclass(frozen=True, slots=True)
class ApprovalPrincipal:
    """Record a trusted synthetic identity and its scoped role assignments."""

    principal_id: str
    human: bool
    person_id: str | None
    grants: tuple[RoleGrant, ...]

    def __post_init__(self) -> None:
        _identifier(self.principal_id, "principal_id")
        _boolean(self.human, "human")
        if self.human:
            _identifier(self.person_id, "person_id")
        elif self.person_id is not None:
            raise ApprovalError("a service principal must not identify a human person")
        grants = _items(self.grants, RoleGrant, "grants")
        if len(grants) != len(set(grants)):
            raise ApprovalError("grants must not repeat a role and scope")
        object.__setattr__(self, "grants", grants)


@dataclass(frozen=True, slots=True)
class ApprovalRequirement:
    """Require a human holding one scoped role to approve a proposal."""

    requirement_id: str
    authority: RoleGrant

    def __post_init__(self) -> None:
        _identifier(self.requirement_id, "requirement_id")
        if not isinstance(self.authority, RoleGrant):
            raise ApprovalError("authority must be a RoleGrant value")


@dataclass(frozen=True, slots=True)
class ApprovalPlan:
    """Pin the requester and conjunctive authority requirements for one proposal.

    An empty requirement tuple waives only this per-action approval check. It
    does not establish standing authority or override the action policy.
    """

    proposal_id: str
    requester_id: str
    requirements: tuple[ApprovalRequirement, ...]
    independent: bool
    distinct_approvers: bool

    def __post_init__(self) -> None:
        _identifier(self.proposal_id, "proposal_id")
        _identifier(self.requester_id, "requester_id")
        _boolean(self.independent, "independent")
        _boolean(self.distinct_approvers, "distinct_approvers")
        requirements = _items(self.requirements, ApprovalRequirement, "requirements")
        _unique((item.requirement_id for item in requirements), "requirement IDs")
        object.__setattr__(self, "requirements", requirements)


@dataclass(frozen=True, slots=True)
class RoleApprovalPolicy:
    """Pin a trusted principal directory and proposal-specific approval plans."""

    version: str
    principals: tuple[ApprovalPrincipal, ...]
    scopes: tuple[AuthorityScope, ...]
    plans: tuple[ApprovalPlan, ...]

    def __post_init__(self) -> None:
        _identifier(self.version, "version")
        principals = _items(self.principals, ApprovalPrincipal, "principals")
        scopes = _items(self.scopes, AuthorityScope, "scopes")
        plans = _items(self.plans, ApprovalPlan, "plans")
        _unique((item.principal_id for item in principals), "principal IDs")
        _unique((item.proposal_id for item in plans), "planned proposal IDs")
        _unique((item.scope_id for item in scopes), "scope IDs")
        known = {item.principal_id for item in principals}
        if any(plan.requester_id not in known for plan in plans):
            raise ApprovalError("every requester must exist in the principal directory")
        known_scopes = {scope.scope_id for scope in scopes}
        grants = [grant for principal in principals for grant in principal.grants]
        grants.extend(requirement.authority for plan in plans for requirement in plan.requirements)
        if any(grant.scope not in known_scopes for grant in grants):
            raise ApprovalError("every authority scope must exist in the scope catalog")
        object.__setattr__(self, "principals", principals)
        object.__setattr__(self, "scopes", scopes)
        object.__setattr__(self, "plans", plans)


@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    """Record one synthetic human decision about an exact proposal and plan."""

    approval_id: str
    run_id: str
    proposal_id: str
    requirement_id: str
    approver_id: str
    binding_hash: str
    outcome: ReviewOutcome
    decided_at: str
    expires_at: str
    reason: str

    def __post_init__(self) -> None:
        for name in ("approval_id", "run_id", "proposal_id", "requirement_id", "approver_id"):
            _identifier(getattr(self, name), name)
        if (
            not isinstance(self.binding_hash, str) or len(self.binding_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.binding_hash)
        ):
            raise ApprovalError("binding_hash must be a lowercase SHA-256 digest")
        if not isinstance(self.outcome, ReviewOutcome):
            raise ApprovalError("outcome must be a ReviewOutcome value")
        if _timestamp(self.expires_at) <= _timestamp(self.decided_at):
            raise ApprovalError("expires_at must follow decided_at")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ApprovalError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ApprovalCheck:
    """Contain a gate result and the records inspected for that proposal."""

    allowed: bool
    reason_code: str
    approval_ids: tuple[str, ...] = ()


def approval_binding_hash(run_id: str, proposal: ActionProposal, plan: ApprovalPlan) -> str:
    """Bind approval to the run, complete proposal, requester, and required authority.

    This hash detects changes; it is not a signature or identity authentication.
    It does not capture external state changes behind unchanged evidence IDs.
    """
    _identifier(run_id, "run_id")
    if not isinstance(proposal, ActionProposal) or not isinstance(plan, ApprovalPlan):
        raise ApprovalError("binding requires an ActionProposal and ApprovalPlan")
    if proposal.proposal_id != plan.proposal_id:
        raise ApprovalError("plan must identify the proposal")
    value = {
        "version": "approval-binding-v1", "run_id": run_id,
        "proposal": to_dict(proposal), "plan": to_dict(plan),
    }
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_approval_records(value: object) -> tuple[ApprovalRecord, ...]:
    """Reject duplicate records or ambiguous decisions for one requirement."""
    records = _items(value, ApprovalRecord, "approval records")
    _unique((record.approval_id for record in records), "approval IDs")
    _unique(((record.run_id, record.proposal_id, record.requirement_id) for record in records),
            "approval requirement decisions")
    return records


def check_role_approvals(
    policy: RoleApprovalPolicy,
    run_id: str,
    proposal: ActionProposal,
    records: tuple[ApprovalRecord, ...],
    logical_time: str,
) -> ApprovalCheck:
    """Require every configured authority at the current simulated invocation time."""
    if not isinstance(policy, RoleApprovalPolicy):
        raise ApprovalError("policy must be a RoleApprovalPolicy value")
    if not isinstance(proposal, ActionProposal):
        raise ApprovalError("proposal must be an ActionProposal value")
    records = validate_approval_records(records)
    now = _timestamp(logical_time)
    plan = next((item for item in policy.plans if item.proposal_id == proposal.proposal_id), None)
    if plan is None:
        return ApprovalCheck(False, "approval_plan_missing")
    expected_hash = approval_binding_hash(run_id, proposal, plan)
    principals = {principal.principal_id: principal for principal in policy.principals}
    scopes = {scope.scope_id: scope for scope in policy.scopes}
    requester = principals[plan.requester_id]
    by_requirement = {
        record.requirement_id: record for record in records
        if record.run_id == run_id and record.proposal_id == proposal.proposal_id
    }
    inspected = []
    approvers = set()
    for requirement in plan.requirements:
        if (proposal.action_name, proposal.target) not in (
            scopes[requirement.authority.scope].action_targets
        ):
            return ApprovalCheck(False, "approval_scope_does_not_cover_action", tuple(inspected))
        record = by_requirement.get(requirement.requirement_id)
        if record is None:
            return ApprovalCheck(False, "role_approval_missing", tuple(inspected))
        inspected.append(record.approval_id)
        reason = None
        principal = principals.get(record.approver_id)
        if record.binding_hash != expected_hash:
            reason = "approval_binding_changed"
        elif record.outcome is not ReviewOutcome.APPROVED:
            reason = "role_approval_not_granted"
        elif _timestamp(record.decided_at) > now:
            reason = "role_approval_future_dated"
        elif _timestamp(record.expires_at) <= now:
            reason = "role_approval_expired"
        elif _timestamp(record.decided_at) < _timestamp(proposal.created_at):
            reason = "approval_precedes_proposal"
        elif principal is None or not principal.human:
            reason = "human_approver_required"
        elif requirement.authority not in principal.grants:
            reason = "approver_authority_missing"
        elif plan.independent and (
            principal.principal_id == plan.requester_id
            or principal.person_id == requester.person_id
        ):
            reason = "requester_cannot_approve"
        elif plan.distinct_approvers and principal.person_id in approvers:
            reason = "distinct_approvers_required"
        if reason is not None:
            return ApprovalCheck(False, reason, tuple(inspected))
        approvers.add(principal.person_id)
    return ApprovalCheck(True, "role_approvals_satisfied", tuple(inspected))


def _items(value: object, record_type: type, name: str) -> tuple:
    try:
        items = tuple(value)
    except TypeError as error:
        raise ApprovalError(f"{name} must be iterable") from error
    if any(not isinstance(item, record_type) for item in items):
        raise ApprovalError(f"{name} must contain {record_type.__name__} values")
    return items


def _unique(values, name: str) -> None:
    values = tuple(values)
    if len(values) != len(set(values)):
        raise ApprovalError(f"{name} must be unique")


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise ApprovalError(f"{name} must be a non-empty string without whitespace")


def _boolean(value: object, name: str) -> None:
    if not isinstance(value, bool):
        raise ApprovalError(f"{name} must be a boolean")


def _timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ApprovalError("approval timestamps must be ISO 8601 values") from error
    if result.tzinfo is None:
        raise ApprovalError("approval timestamps must include a timezone")
    return result
