"""Require a verified export scope before requesting containment authority."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import datetime, timedelta

from ..domain import (
    ActionGateCondition, ActionGateConditionStatus, ActionGateDecision,
    ActionGateOutcome, ActionProposal, ActionRisk, ActionRoutingStatus,
    ApprovalRole, Case, DecisionRecord, EnrichmentAttempt, Event, EvidenceRef,
    EvidenceStatus, PendingApprovalRequest,
)
from ..sops import ResolvedSopBundle, sop_requirement_ref


PROVIDER = "Frontier Data Access Registry"
RESPONSE_VERSION = "data-handling-response-v1"
_SCOPE_FIELDS = (
    "record_id", "record_version", "principal_id", "resource_name", "permission",
    "owner_identity", "continuity_record_id", "preservation_record_id",
    "binding_id", "policy_version", "effective_permission", "restriction_enforceable",
    "continuity_status", "preservation_status", "scope_review_status",
)
_BOOLEAN_SCOPE_FIELDS = ("effective_permission", "restriction_enforceable")
_VERIFIED_SCOPE_FIELDS = ("continuity_status", "preservation_status", "scope_review_status")


def export_plan_digest(payload: Mapping[str, object]) -> str:
    """Hash every plan field except the digest itself."""
    content = {key: value for key, value in payload.items() if key != "plan_digest"}
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def export_proposal_id(case_id: str, payload: Mapping[str, object]) -> str:
    """Bind a proposal to its case and complete export plan."""
    digest = hashlib.sha256(f"{case_id}\0{export_plan_digest(payload)}".encode()).hexdigest()
    return f"proposal-restrict-data-export-{digest[:32]}"


def _time(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamps must include a time zone")
    return result


def latest_export_record(
    attempts: tuple[EnrichmentAttempt, ...], target: str, operation: str, evaluated_at: str,
) -> EnrichmentAttempt | None:
    """Return the latest unambiguous available observation within the time bound."""
    cutoff = _time(evaluated_at)
    candidates = [item for item in attempts if
                  (item.provider, item.operation, item.target) == (PROVIDER, operation, target)
                  and _time(item.attempted_at) <= cutoff
                  and _time(item.observed_at) <= cutoff
                  and _time(item.attempted_at) + timedelta(milliseconds=item.simulated_latency_ms) <= cutoff]
    if not candidates:
        return None
    latest = max(_time(item.observed_at) for item in candidates)
    matches = [item for item in candidates if _time(item.observed_at) == latest]
    if any(item.evidence_status is not EvidenceStatus.AVAILABLE or
           not isinstance(item.response, Mapping) for item in matches):
        return None
    if any(item.response != matches[0].response for item in matches):
        return None
    return min(matches, key=lambda item: item.attempt_id)


def _verified_controls(payload: Mapping[str, object]) -> bool:
    return (
        all(payload.get(key) is True for key in _BOOLEAN_SCOPE_FIELDS)
        and all(payload.get(key) == "verified" for key in _VERIFIED_SCOPE_FIELDS)
    )


def _valid_payload(payload: Mapping[str, object], evaluated_at: str) -> bool:
    text_fields = tuple(key for key in _SCOPE_FIELDS if key not in _BOOLEAN_SCOPE_FIELDS)
    if not _verified_controls(payload) or any(not isinstance(payload.get(key), str) or not payload[key].strip()
           for key in (*text_fields, "plan_id", "reversal_method", "plan_digest")):
        return False
    try:
        return (
            re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]*[a-z0-9]", payload["resource_name"]) is not None
            and payload["permission"] == "storage.objects.create"
            and type(payload.get("duration_ms")) is int and payload["duration_ms"] > 0
            and _time(payload["valid_until"]) > _time(evaluated_at)
            and payload["plan_digest"] == export_plan_digest(payload)
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def verified_export_plan(
    case: Case, attempts: tuple[EnrichmentAttempt, ...], evaluated_at: str,
) -> Event | None:
    """Return one current plan whose exact scope matches the authoritative registry."""
    events = [event for event in case.events
              if event.event_type == "data_export_restriction_plan"
              and _time(event.occurred_at) <= _time(evaluated_at)]
    if len(events) != 1:
        return None
    event = events[0]
    payload = event.payload
    if not _valid_payload(payload, evaluated_at):
        return None
    scopes = [item for item in case.events if item.event_type == "data_investigation_scope"]
    if len(scopes) != 1 or _time(scopes[0].occurred_at) > _time(evaluated_at):
        return None
    if (scopes[0].payload.get("principal_id") != payload["principal_id"]
            or scopes[0].payload.get("bucket") != payload["resource_name"]):
        return None
    record = latest_export_record(attempts, payload["resource_name"],
                                  "export_scope_lookup", evaluated_at)
    if record is None or record.response.get("scope_state") != "active":
        return None
    if not _verified_controls(record.response) or any(
        record.response.get(key) != payload[key] for key in _SCOPE_FIELDS
    ):
        return None
    return event


def evaluate_export_restriction(
    proposal: ActionProposal, decision: DecisionRecord, case: Case,
    attempts: tuple[EnrichmentAttempt, ...], sop_bundle: ResolvedSopBundle | None,
    evaluated_at: str,
) -> ActionGateDecision:
    """Block execution and request two scoped approvals only after verification."""
    event = verified_export_plan(case, attempts, evaluated_at)
    required = {"containment_eligibility": {"propose_narrow_restriction"},
                "identity_attribution": {"matched"},
                "authorization_scope": {"unclear", "not_covered"}}
    judgments = {key: [j for j in decision.judgments if j.question_id == key]
                 for key in required}
    judged_refs = tuple(dict.fromkeys(ref for items in judgments.values()
                                     for j in items for ref in j.evidence_refs))
    findings = all(len(items) == 1 and items[0].value in required[key]
                   and _time(items[0].created_at) <= _time(evaluated_at)
                   for key, items in judgments.items())
    refs = list(judged_refs)
    if event is not None:
        record = latest_export_record(attempts, proposal.target, "export_scope_lookup", evaluated_at)
        refs.append(EvidenceRef("event", event.event_id))
        if record is not None:
            refs.append(EvidenceRef("enrichment", record.attempt_id))
    refs = tuple(dict.fromkeys(refs))
    canonical = event is not None and (
        proposal.proposal_id == export_proposal_id(case.case_id, event.payload)
        and proposal.action_name == "restrict_data_export"
        and proposal.target == event.payload["resource_name"]
        and proposal.proposed_by == RESPONSE_VERSION
        and proposal.risk is ActionRisk.HIGH and proposal.requires_approval
        and proposal.target_scope is None
        and proposal.created_at == decision.created_at
        and _time(decision.created_at) <= _time(evaluated_at)
        and set(refs).issubset(proposal.evidence_refs)
    )
    requirements = {} if sop_bundle is None else {
        item.requirement_id: sop_requirement_ref(item, sop_bundle.bundle)
        for item in sop_bundle.requirements if item.is_mandatory
        and item.requirement_id in {"AUTH-02", "AUTH-04", "IN-XP-03", "IN-XP-04"}
    }
    authority = len(requirements) == 4
    checks = (("export_plan", event is not None), ("canonical_proposal", canonical),
              ("supported_findings", findings), ("sop_authority", authority))
    conditions = tuple(ActionGateCondition(
        key, ActionGateConditionStatus.MET if met else ActionGateConditionStatus.NOT_MET,
        f"{key}_verified" if met else f"{key}_unresolved", refs,
    ) for key, met in checks)
    ready = all(met for _, met in checks)
    gate_id = f"export-restriction-{proposal.proposal_id}"
    request = PendingApprovalRequest(
        f"a3-approval-{proposal.proposal_id}", gate_id, proposal.proposal_id, "A3",
        proposal.proposed_by, event.payload["owner_identity"],
        (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER), evaluated_at,
        (requirements["AUTH-02"], requirements["AUTH-04"]), refs,
    ) if ready else None
    return ActionGateDecision(
        gate_id, "1", proposal, ActionGateOutcome.BLOCKED, evaluated_at,
        (*conditions, ActionGateCondition("required_approval", ActionGateConditionStatus.NOT_MET,
                                         "scoped_approvals_required" if ready else "route_unresolved", refs)),
        requirement_ref=requirements.get("IN-XP-03"), approval_request=request,
        routing_status=ActionRoutingStatus.A3_APPROVAL_PENDING if ready else ActionRoutingStatus.UNRESOLVED,
    )


def routing_matches_gate(
    gate: ActionGateDecision, case: Case, decision: DecisionRecord,
    attempts: tuple[EnrichmentAttempt, ...], sop_bundle: ResolvedSopBundle | None,
) -> bool:
    """Reconstruct the original route using evidence available at its decision time."""
    return gate == evaluate_export_restriction(gate.proposal, decision, case, attempts,
                                               sop_bundle, gate.evaluated_at)
