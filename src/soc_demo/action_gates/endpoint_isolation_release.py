"""Release endpoint isolation after its exact approval route is verified."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ..action_scripts import ActionSimulationScript
from ..actions import AuthorizationContext, AuthorizationDecision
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
    Case,
    DecisionRecord,
    EnrichmentAttempt,
)
from ..sops import ResolvedSopBundle
from .endpoint_isolation import (
    evaluate_endpoint_release_rechecks,
    routing_matches_gate,
)


ENDPOINT_ISOLATION_RELEASE_POLICY_VERSION = "endpoint-isolation-release-v1"


def evaluate_endpoint_isolation_release(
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
    """Evaluate a release gate for one blocked endpoint-isolation candidate.

    Args:
        run_id: Experiment run bound to the approval records.
        gate: Original blocked endpoint-isolation approval gate.
        policy: Role policy used to validate the approval records.
        owner_bindings: Auditable ServiceNow owner-to-principal mappings.
        approval_records: Decisions recorded for the exact pending request.
        evaluated_at: Logical time when the release check runs.
        action_script: Exact simulated isolation result, if configured.
        case: Original case whose host and events support the proposal.
        decision: Shared assessment record used by the original gate.
        attempts: Enrichment records used to establish current endpoint state.
        sop_bundle: Resolved requirements that authorize the pending route.
        approval_completed_at: Time when every required approval completed.

    Returns:
        An allowed or blocked release decision tied to the exact approval gate.

    Raises:
        ApprovalError: An input is invalid or cannot be evaluated.
    """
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
        "A2": (ApprovalRole.SECURITY_TIER_2,),
        "A3": (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER),
    }
    authority_class = request.authority_class if request is not None else None
    expected_status = {
        "A2": ActionRoutingStatus.A2_APPROVAL_PENDING,
        "A3": ActionRoutingStatus.A3_APPROVAL_PENDING,
    }.get(authority_class)
    pending_route = (
        gate.outcome is ActionGateOutcome.BLOCKED
        and gate.routing_status is expected_status
        and request is not None
        and request.required_roles == authority_roles.get(authority_class)
        and gate.proposal.action_name == "isolate_endpoint"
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
    if approval_completed_at is not None:
        conditions.extend(evaluate_endpoint_release_rechecks(
            gate, attempts, approval_completed_at, evaluated_at,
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
        [ENDPOINT_ISOLATION_RELEASE_POLICY_VERSION, run_id, gate.gate_id,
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
class EndpointIsolationReleaseActionPolicy:
    """Authorize only a proposal with one allowed endpoint release decision."""

    version: str = ENDPOINT_ISOLATION_RELEASE_POLICY_VERSION

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        """Require a matching allowed release before simulated isolation."""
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
            reason_code=("endpoint_isolation_release_allowed"
                         if allowed else "endpoint_isolation_release_missing"),
            effective_risk=context.proposal.risk,
            policy_rule_id=self.version,
        )


def _met(value: bool) -> ActionGateConditionStatus:
    return ActionGateConditionStatus.MET if value else ActionGateConditionStatus.NOT_MET
