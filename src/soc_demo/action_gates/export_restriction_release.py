"""Verify approvals and current scope before releasing an export restriction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ..action_scripts import ActionSimulationScript
from ..actions import AuthorizationContext, AuthorizationDecision
from ..approval_routing import OwnerIdentityBinding, check_pending_route_plan
from ..approvals import ApprovalError, ApprovalRecord, RoleApprovalPolicy, check_role_approvals
from ..domain import (
    ActionGateCondition, ActionGateConditionStatus, ActionGateDecision,
    ActionGateOutcome, ActionReleaseDecision, ActionRoutingStatus, ApprovalRole,
    Case, DecisionRecord, EnrichmentAttempt, EvidenceRef,
)
from ..sops import ResolvedSopBundle
from .export_restriction import (
    routing_matches_gate, verified_export_plan, latest_export_record,
    export_proposal_id, export_plan_digest, _time,
)


EXPORT_RESTRICTION_RELEASE_POLICY_VERSION = "export-restriction-release-v1"


def evaluate_export_restriction_release(
    run_id: str,
    gate: ActionGateDecision,
    policy: RoleApprovalPolicy,
    owner_bindings: tuple[OwnerIdentityBinding, ...],
    approval_records: tuple[ApprovalRecord, ...],
    evaluated_at: str,
    action_script: ActionSimulationScript | None,
    case: Case,
    decision: DecisionRecord,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
    *,
    approval_completed_at: str | None = None,
) -> ActionReleaseDecision:
    """Release an exact restriction after owner approval and current scope checks."""
    if not isinstance(gate, ActionGateDecision):
        raise ApprovalError("gate must be an ActionGateDecision value")
    if not isinstance(policy, RoleApprovalPolicy):
        raise ApprovalError("policy must be a RoleApprovalPolicy value")
    if not isinstance(case, Case) or not isinstance(decision, DecisionRecord):
        raise ApprovalError("release requires the original case and decision")
    if not isinstance(attempts, tuple) or any(
        not isinstance(item, EnrichmentAttempt) for item in attempts
    ):
        raise ApprovalError("attempts must contain EnrichmentAttempt values")
    if sop_bundle is not None and not isinstance(sop_bundle, ResolvedSopBundle):
        raise ApprovalError("sop_bundle must be a ResolvedSopBundle value")
    if action_script is not None and not isinstance(action_script, ActionSimulationScript):
        raise ApprovalError("action_script must be an ActionSimulationScript value")
    if approval_completed_at is not None and (
        not isinstance(approval_completed_at, str) or not approval_completed_at.strip()
    ):
        raise ApprovalError("approval_completed_at must be a timestamp")

    request = gate.approval_request
    authority_roles = {
        "A3": (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER),
    }
    authority_class = request.authority_class if request is not None else None
    expected_status = {
        "A3": ActionRoutingStatus.A3_APPROVAL_PENDING,
    }.get(authority_class)
    pending_route = (
        gate.outcome is ActionGateOutcome.BLOCKED
        and gate.routing_status is expected_status
        and request is not None
        and request.required_roles == authority_roles.get(authority_class)
        and gate.proposal.action_name == "restrict_data_export"
    )
    gate_condition_id = f"pending_{(authority_class or 'unknown').lower()}_gate"
    conditions = [ActionGateCondition(
        gate_condition_id,
        _met(pending_route),
        f"{gate_condition_id}_verified" if pending_route else f"{gate_condition_id}_missing",
    )]
    evidence_matches = routing_matches_gate(gate, case, decision, attempts, sop_bundle)
    conditions.append(ActionGateCondition(
        "original_action_prerequisites",
        _met(evidence_matches),
        "original_prerequisites_verified"
        if evidence_matches else "original_prerequisites_changed_or_incomplete",
    ))
    current = approval_completed_at is not None and export_release_state_matches(
        gate, case, attempts, approval_completed_at, evaluated_at,
    )
    conditions.append(ActionGateCondition(
        "current_export_scope", _met(current),
        "export_scope_unchanged" if current else "export_scope_unverified_or_changed",
        tuple(EvidenceRef("enrichment", item.attempt_id) for item in attempts
              if item.provider == "Frontier Data Access Registry"
              and item.operation == "export_scope_release_check"
              and item.target == gate.proposal.target
              and _time(item.observed_at) <= _time(evaluated_at)),
    ))
    readiness = check_pending_route_plan(gate, policy, owner_bindings)
    evidence_refs = request.evidence_refs if request is not None else ()
    conditions.append(ActionGateCondition(
        "owner_and_exact_scope",
        _met(readiness.can_request),
        readiness.reason_code,
        evidence_refs,
    ))
    approval_check = check_role_approvals(
        policy, run_id, gate.proposal, approval_records, evaluated_at,
    )
    conditions.append(ActionGateCondition(
        "role_approvals",
        _met(approval_check.allowed),
        approval_check.reason_code,
        evidence_refs,
    ))
    owner_requirements = () if readiness.plan is None else tuple(
        item.requirement_id for item in readiness.plan.requirements
        if item.authority.role is ApprovalRole.SERVICE_OWNER
    )
    owner_approved = readiness.owner_binding is not None and len(owner_requirements) == 1 and any(
        record.approval_id in approval_check.approval_ids
        and record.requirement_id == owner_requirements[0]
        and record.approver_id == readiness.owner_binding.principal_id
        for record in approval_records
    )
    conditions.append(ActionGateCondition(
        "accountable_owner_approval", _met(owner_approved),
        "accountable_owner_approved" if owner_approved else "accountable_owner_approval_missing",
        evidence_refs,
    ))
    script_matches = action_script is not None and (
        action_script.action_name == gate.proposal.action_name
        and action_script.target == gate.proposal.target
    )
    conditions.append(ActionGateCondition(
        "simulated_action_fixture",
        _met(script_matches),
        "exact_action_fixture_configured"
        if script_matches else "exact_action_fixture_missing",
    ))

    outcome = (
        ActionGateOutcome.ALLOWED
        if all(item.status is ActionGateConditionStatus.MET for item in conditions)
        else ActionGateOutcome.BLOCKED
    )
    digest = hashlib.sha256(json.dumps(
        [EXPORT_RESTRICTION_RELEASE_POLICY_VERSION, run_id, gate.gate_id,
         gate.proposal.proposal_id, evaluated_at],
        separators=(",", ":"), ensure_ascii=True,
    ).encode("utf-8")).hexdigest()
    owner_binding = readiness.owner_binding
    return ActionReleaseDecision(
        release_id=f"release-{digest[:32]}",
        gate_id=gate.gate_id,
        approval_request_id=request.request_id if request is not None else "none",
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
class ExportRestrictionReleaseActionPolicy:
    """Authorize only a proposal with one allowed export release decision."""

    version: str = EXPORT_RESTRICTION_RELEASE_POLICY_VERSION

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        """Require a matching allowed release before simulated restriction."""
        releases = tuple(
            release for release in context.experiment_run.action_release_decisions
            if release.proposal == context.proposal
            and release.outcome is ActionGateOutcome.ALLOWED
        )
        allowed = (len(releases) == 1
                   and context.proposal.action_name == "restrict_data_export"
                   and all(item.status is ActionGateConditionStatus.MET
                           for item in releases[0].conditions))
        release_id = releases[0].release_id if allowed else "none"
        return AuthorizationDecision(
            authorization_id=f"{context.execution_id}-authorization-{release_id}",
            allowed=allowed,
            reason_code=("export_restriction_release_allowed"
                         if allowed else "export_restriction_release_missing"),
            effective_risk=context.proposal.risk,
            policy_rule_id=self.version,
        )


def _met(value: bool) -> ActionGateConditionStatus:
    return ActionGateConditionStatus.MET if value else ActionGateConditionStatus.NOT_MET


def export_release_state_matches(
    gate: ActionGateDecision, case: Case, attempts: tuple[EnrichmentAttempt, ...],
    approval_completed_at: str, evaluated_at: str,
) -> bool:
    """Require a fresh release observation for the complete approved plan."""
    event = verified_export_plan(case, attempts, evaluated_at)
    if event is None or export_proposal_id(case.case_id, event.payload) != gate.proposal.proposal_id:
        return False
    record = latest_export_record(attempts, gate.proposal.target,
                                  "export_scope_release_check", evaluated_at)
    if record is None or record.cache_hit or (
        _time(record.attempted_at) < _time(approval_completed_at)
        or _time(record.observed_at) < _time(approval_completed_at)
    ):
        return False
    response = record.response
    if response.get("scope_state") != "active" or any(
        key not in response or response[key] != value for key, value in event.payload.items()
    ):
        return False
    # Registry metadata is outside the approved plan's digest boundary.
    current_plan = {key: response[key] for key in event.payload}
    return export_plan_digest(current_plan) == event.payload["plan_digest"]
