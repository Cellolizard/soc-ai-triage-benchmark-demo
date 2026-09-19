"""Gate endpoint isolation proposals against host evidence and SOP authority."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from ..domain import (
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    ActionRisk,
    ActionRoutingStatus,
    ArtifactRef,
    ApprovalRole,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EntityType,
    EvidenceRef,
    EvidenceStatus,
    PendingApprovalRequest,
)
from ..errors import WorkflowError
from ..sops import ResolvedSopBundle, sop_requirement_ref


GATE_ID = "endpoint-isolation-approval"
GATE_VERSION = "1"
_ASSET_PROVIDER = "ServiceNow CMDB"
_ASSET_OPERATION = "configuration_item_lookup"
_ASSET_RELEASE_OPERATION = "configuration_item_release_check"
_ENDPOINT_PROVIDER = "CrowdStrike"
_ENDPOINT_OPERATION = "host_lookup"
_ENDPOINT_RELEASE_OPERATION = "host_state_release_check"


def evaluate_endpoint_isolation(
    proposal: ActionProposal,
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
    evaluated_at: str,
) -> ActionGateDecision:
    """Return a blocked approval route or an unresolved isolation decision."""
    if not isinstance(proposal, ActionProposal):
        raise WorkflowError("proposal must be an ActionProposal value")
    if not isinstance(decision, DecisionRecord):
        raise WorkflowError("decision must be a DecisionRecord value")
    if not isinstance(case, Case):
        raise WorkflowError("case must be a Case value")
    if not isinstance(attempts, tuple) or any(
        not isinstance(item, EnrichmentAttempt) for item in attempts
    ):
        raise WorkflowError("attempts must contain EnrichmentAttempt values")
    if sop_bundle is not None and not isinstance(sop_bundle, ResolvedSopBundle):
        raise WorkflowError("sop_bundle must be a ResolvedSopBundle value")
    _timestamp(evaluated_at)

    host_entities = tuple(
        entity for entity in case.entities if entity.entity_type is EntityType.HOST
    )
    target_matches = tuple(
        entity for entity in host_entities
        if entity.normalized_value == proposal.target
    )
    host = target_matches[0] if len(target_matches) == 1 else None
    target_ref = (
        EvidenceRef("entity", host.entity_id) if host is not None else None
    )
    asset = _unique_attempt(
        attempts, _ASSET_PROVIDER, _ASSET_OPERATION, proposal.target, evaluated_at,
    )
    endpoint = _unique_attempt(
        attempts, _ENDPOINT_PROVIDER, _ENDPOINT_OPERATION, proposal.target, evaluated_at,
    )
    asset_ref = _attempt_ref(asset)
    endpoint_ref = _attempt_ref(endpoint)
    execution_events = _confirmed_execution_events(
        case,
        proposal.target,
        host.source_namespace if host is not None else None,
        evaluated_at,
    )
    execution_refs = tuple(EvidenceRef("event", event.event_id) for event in execution_events)
    required_evidence = tuple(
        reference for reference in (target_ref, asset_ref, endpoint_ref)
        if reference is not None
    ) + execution_refs

    target_condition = _condition(
        "exact_host_target",
        ActionGateConditionStatus.MET if host is not None else ActionGateConditionStatus.UNKNOWN,
        "exact_host_target_verified" if host is not None else "host_target_not_unique",
        (target_ref,) if target_ref is not None else (),
    )
    asset_condition, asset_classification, owner_id, legal_restriction = _asset_condition(
        asset, proposal.target, evaluated_at,
    )
    endpoint_condition, _ = _endpoint_condition(
        endpoint, proposal.target, evaluated_at,
    )
    execution_condition = _condition(
        "observed_execution",
        ActionGateConditionStatus.MET
        if execution_events else ActionGateConditionStatus.UNKNOWN,
        "host_execution_evidence_verified"
        if execution_events else "host_execution_evidence_missing",
        execution_refs,
    )
    judgment_condition = _judgment_condition(decision, required_evidence)
    proposal_condition = _proposal_condition(
        proposal, asset_classification, required_evidence,
    )
    legal_condition = _condition(
        "legal_direction",
        ActionGateConditionStatus.NOT_MET
        if legal_restriction is True
        else ActionGateConditionStatus.MET
        if legal_restriction is False
        else ActionGateConditionStatus.UNKNOWN,
        "legal_direction_required"
        if legal_restriction is True
        else "no_legal_restriction_recorded"
        if legal_restriction is False
        else "legal_restriction_unknown",
        (asset_ref,) if asset_ref is not None else (),
    )
    sop_refs = _authority_refs(sop_bundle, asset_classification)
    authority_condition = _condition(
        "sop_authority",
        ActionGateConditionStatus.MET
        if sop_refs is not None else ActionGateConditionStatus.UNKNOWN,
        "endpoint_authority_requirements_verified"
        if sop_refs is not None else "endpoint_authority_requirements_missing",
    )
    base_conditions = (
        target_condition,
        asset_condition,
        endpoint_condition,
        execution_condition,
        judgment_condition,
        proposal_condition,
        authority_condition,
    )
    gate_id = f"{GATE_ID}-{proposal.proposal_id}"
    requirement_ref = (
        sop_refs["EM-HI-03"] if sop_refs is not None else None
    )
    pending_request = None
    routing_status = ActionRoutingStatus.UNRESOLVED
    approval_condition = _condition(
        "required_approval",
        ActionGateConditionStatus.UNKNOWN,
        "approval_route_not_established",
    )
    all_base_met = all(
        item.status is ActionGateConditionStatus.MET for item in base_conditions
    )
    if all_base_met and legal_restriction is True:
        routing_status = ActionRoutingStatus.LEGAL_DIRECTION_PENDING
    elif all_base_met and legal_restriction is False and sop_refs is not None:
        pending_request, routing_status, approval_condition = _pending_request(
            gate_id,
            proposal,
            owner_id,
            required_evidence,
            sop_refs,
            evaluated_at,
            asset_classification,
        )
    conditions = (*base_conditions, legal_condition, approval_condition)
    return ActionGateDecision(
        gate_id,
        GATE_VERSION,
        proposal,
        ActionGateOutcome.BLOCKED,
        evaluated_at,
        conditions,
        requirement_ref=requirement_ref,
        approval_request=pending_request,
        routing_status=routing_status,
    )


def routing_matches_gate(
    gate: ActionGateDecision,
    case: Case,
    decision: DecisionRecord,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
) -> bool:
    """Check that a recorded isolation gate matches its case evidence and SOP."""
    expected = evaluate_endpoint_isolation(
        gate.proposal,
        decision,
        case,
        attempts,
        sop_bundle,
        gate.evaluated_at,
    )
    return expected == gate


def evaluate_endpoint_release_rechecks(
    gate: ActionGateDecision,
    attempts: tuple[EnrichmentAttempt, ...],
    approval_completed_at: str,
    evaluated_at: str,
) -> tuple[ActionGateCondition, ActionGateCondition]:
    """Evaluate release-time CMDB and endpoint evidence.

    Args:
        gate: Original blocked isolation proposal and approval route.
        attempts: Original evidence and post-approval release lookups.
        approval_completed_at: Time when all required approvals completed.
        evaluated_at: Time when the release check runs.

    Returns:
        Two conditions for current asset ownership and endpoint state.
    """
    target = gate.proposal.target
    request = gate.approval_request
    initial_asset = _unique_attempt(
        attempts, _ASSET_PROVIDER, _ASSET_OPERATION, target, gate.evaluated_at,
    )
    current_asset, asset_error = _release_attempt(
        attempts, _ASSET_PROVIDER, _ASSET_RELEASE_OPERATION, target,
        approval_completed_at, evaluated_at,
    )
    asset_condition = _recheck_asset_condition(
        current_asset,
        asset_error,
        initial_asset,
        request.accountable_owner_id if request is not None else None,
        "ordinary" if request is not None and request.authority_class == "A2" else "protected",
        target,
        evaluated_at,
    )

    initial_endpoint = _unique_attempt(
        attempts, _ENDPOINT_PROVIDER, _ENDPOINT_OPERATION, target, gate.evaluated_at,
    )
    current_endpoint, endpoint_error = _release_attempt(
        attempts, _ENDPOINT_PROVIDER, _ENDPOINT_RELEASE_OPERATION, target,
        approval_completed_at, evaluated_at,
    )
    endpoint_condition = _recheck_endpoint_condition(
        current_endpoint,
        endpoint_error,
        initial_endpoint,
        target,
        evaluated_at,
    )
    return asset_condition, endpoint_condition


def _release_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str,
    approval_completed_at: str,
    evaluated_at: str,
) -> tuple[EnrichmentAttempt | None, str | None]:
    matches = tuple(
        attempt for attempt in attempts
        if (attempt.provider, attempt.operation, attempt.target)
        == (provider, operation, target)
    )
    if len(matches) != 1:
        return None, "release_check_missing_or_ambiguous"
    attempt = matches[0]
    if (
        _timestamp(attempt.attempted_at) < _timestamp(approval_completed_at)
        or _timestamp(attempt.attempted_at) > _timestamp(evaluated_at)
        or _timestamp(attempt.observed_at) < _timestamp(approval_completed_at)
        or _timestamp(attempt.observed_at) > _timestamp(evaluated_at)
    ):
        return attempt, "release_check_not_current"
    return attempt, None


def _recheck_asset_condition(
    attempt: EnrichmentAttempt | None,
    attempt_error: str | None,
    initial_attempt: EnrichmentAttempt | None,
    accountable_owner_id: str | None,
    expected_classification: str,
    target: str,
    evaluated_at: str,
) -> ActionGateCondition:
    reference = _attempt_ref(attempt)
    refs = (reference,) if reference is not None else ()
    if attempt is None:
        return _condition(
            "post_approval_cmdb_state", ActionGateConditionStatus.UNKNOWN,
            f"cmdb_{attempt_error}", refs,
        )
    if attempt_error is not None:
        return _condition(
            "post_approval_cmdb_state", ActionGateConditionStatus.UNKNOWN,
            f"cmdb_{attempt_error}", refs,
        )
    if (
        attempt.evidence_status is not EvidenceStatus.AVAILABLE
        or not isinstance(attempt.response, Mapping)
    ):
        return _condition(
            "post_approval_cmdb_state", ActionGateConditionStatus.UNKNOWN,
            "cmdb_release_check_unavailable", refs,
        )
    state, classification, owner_id, legal_restriction = _asset_condition(
        attempt, target, evaluated_at,
    )
    if state.status is not ActionGateConditionStatus.MET:
        return _condition(
            "post_approval_cmdb_state", ActionGateConditionStatus.UNKNOWN,
            state.reason_code, refs,
        )
    unchanged = (
        initial_attempt is not None
        and isinstance(initial_attempt.response, Mapping)
        and dict(attempt.response) == dict(initial_attempt.response)
        and owner_id == accountable_owner_id
        and classification == expected_classification
        and legal_restriction is False
    )
    if not unchanged:
        return _condition(
            "post_approval_cmdb_state", ActionGateConditionStatus.NOT_MET,
            "cmdb_record_changed_since_approval", refs,
        )
    return _condition(
        "post_approval_cmdb_state", ActionGateConditionStatus.MET,
        "cmdb_record_unchanged_after_approval", refs,
    )


def _recheck_endpoint_condition(
    attempt: EnrichmentAttempt | None,
    attempt_error: str | None,
    initial_attempt: EnrichmentAttempt | None,
    target: str,
    evaluated_at: str,
) -> ActionGateCondition:
    reference = _attempt_ref(attempt)
    refs = (reference,) if reference is not None else ()
    if attempt is None:
        return _condition(
            "post_approval_endpoint_state", ActionGateConditionStatus.UNKNOWN,
            f"crowdstrike_{attempt_error}", refs,
        )
    if attempt_error is not None:
        return _condition(
            "post_approval_endpoint_state", ActionGateConditionStatus.UNKNOWN,
            f"crowdstrike_{attempt_error}", refs,
        )
    current, _ = _endpoint_condition(attempt, target, evaluated_at)
    if current.status is not ActionGateConditionStatus.MET:
        reason_code = (
            "endpoint_state_changed_since_approval"
            if current.status is ActionGateConditionStatus.NOT_MET
            else current.reason_code
        )
        return _condition(
            "post_approval_endpoint_state", current.status, reason_code, refs,
        )
    initial_response = (
        initial_attempt.response if initial_attempt is not None else None
    )
    current_response = attempt.response
    unchanged = (
        isinstance(initial_response, Mapping)
        and isinstance(current_response, Mapping)
        and all(
            initial_response.get(name) == current_response.get(name)
            for name in ("host_id", "agent_online", "isolation_status")
        )
    )
    if not unchanged:
        return _condition(
            "post_approval_endpoint_state", ActionGateConditionStatus.NOT_MET,
            "endpoint_state_changed_since_approval", refs,
        )
    return _condition(
        "post_approval_endpoint_state", ActionGateConditionStatus.MET,
        "endpoint_state_unchanged_after_approval", refs,
    )


def _pending_request(
    gate_id: str,
    proposal: ActionProposal,
    owner_id: str | None,
    evidence_refs: tuple[EvidenceRef, ...],
    requirement_refs: Mapping[str, ArtifactRef],
    evaluated_at: str,
    classification: str,
) -> tuple[PendingApprovalRequest | None, ActionRoutingStatus, ActionGateCondition]:
    if owner_id is None:
        return None, ActionRoutingStatus.UNRESOLVED, _condition(
            "required_approval", ActionGateConditionStatus.UNKNOWN,
            "accountable_owner_identity_missing",
        )
    if classification == "ordinary":
        authority_class = "A2"
        required_roles = (ApprovalRole.SECURITY_TIER_2,)
        routing_status = ActionRoutingStatus.A2_APPROVAL_PENDING
        reason_code = "tier_two_approval_required"
        required_ids = ("AUTH-02", "EM-HI-03")
    elif classification == "protected":
        authority_class = "A3"
        required_roles = (
            ApprovalRole.INCIDENT_LEAD_TIER_3,
            ApprovalRole.SERVICE_OWNER,
        )
        routing_status = ActionRoutingStatus.A3_APPROVAL_PENDING
        reason_code = "tier_three_and_service_owner_approval_required"
        required_ids = ("AUTH-02", "AUTH-04")
    else:
        return None, ActionRoutingStatus.UNRESOLVED, _condition(
            "required_approval", ActionGateConditionStatus.UNKNOWN,
            "asset_classification_unresolved",
        )
    request_refs = tuple(requirement_refs[item] for item in required_ids)
    request = PendingApprovalRequest(
        f"{authority_class.lower()}-approval-{proposal.proposal_id}",
        gate_id,
        proposal.proposal_id,
        authority_class,
        proposal.proposed_by,
        owner_id,
        required_roles,
        evaluated_at,
        request_refs,
        evidence_refs,
    )
    return request, routing_status, _condition(
        "required_approval",
        ActionGateConditionStatus.NOT_MET,
        reason_code,
        evidence_refs,
    )


def _authority_refs(
    sop_bundle: ResolvedSopBundle | None,
    classification: str,
) -> dict[str, ArtifactRef] | None:
    if sop_bundle is None or classification not in {"ordinary", "protected"}:
        return None
    required_ids = {"AUTH-02", "EM-HI-03"}
    if classification == "protected":
        required_ids.add("AUTH-04")
    requirements = {
        requirement.requirement_id: requirement
        for requirement in sop_bundle.requirements
        if requirement.requirement_id in required_ids and requirement.is_mandatory
    }
    if set(requirements) != required_ids:
        return None
    return {
        requirement_id: sop_requirement_ref(requirement, sop_bundle.bundle)
        for requirement_id, requirement in requirements.items()
    }


def _asset_condition(
    attempt: EnrichmentAttempt | None,
    host_id: str,
    evaluated_at: str,
) -> tuple[ActionGateCondition, str, str | None, bool | None]:
    reference = _attempt_ref(attempt)
    refs = (reference,) if reference is not None else ()
    response = attempt.response if attempt is not None else None
    if (
        attempt is None
        or attempt.evidence_status is not EvidenceStatus.AVAILABLE
        or _timestamp(attempt.observed_at) > _timestamp(evaluated_at)
        or not isinstance(response, Mapping)
    ):
        return _condition(
            "current_asset_record", ActionGateConditionStatus.UNKNOWN,
            "current_cmdb_record_unavailable", refs,
        ), "unknown", None, None
    mapped = (
        response.get("host_id") == host_id
        and _identifier(response.get("configuration_item_id"))
        and _identifier(response.get("record_version"))
        and _identifier(response.get("owner_identity"))
        and _nonempty_text(response.get("business_service"))
    )
    classification = response.get("classification")
    legal_restriction = response.get("legal_restriction")
    criticality = response.get("criticality")
    if not mapped or type(legal_restriction) is not bool or not _identifier(criticality):
        return _condition(
            "current_asset_record", ActionGateConditionStatus.UNKNOWN,
            "cmdb_identity_or_impact_fields_incomplete", refs,
        ), "unknown", None, legal_restriction if type(legal_restriction) is bool else None
    if classification not in {"ordinary", "protected"}:
        return _condition(
            "current_asset_record", ActionGateConditionStatus.UNKNOWN,
            "cmdb_classification_unresolved", refs,
        ), "unknown", None, legal_restriction
    if criticality == "critical":
        classification = "protected"
    elif criticality != "standard" and classification != "protected":
        return _condition(
            "current_asset_record", ActionGateConditionStatus.UNKNOWN,
            "cmdb_criticality_unresolved", refs,
        ), "unknown", None, legal_restriction
    owner_id = response["owner_identity"]
    return _condition(
        "current_asset_record", ActionGateConditionStatus.MET,
        "current_cmdb_owner_and_impact_verified", refs,
    ), classification, owner_id, legal_restriction


def _endpoint_condition(
    attempt: EnrichmentAttempt | None,
    host_id: str,
    evaluated_at: str,
) -> tuple[ActionGateCondition, str]:
    reference = _attempt_ref(attempt)
    refs = (reference,) if reference is not None else ()
    response = attempt.response if attempt is not None else None
    if (
        attempt is None
        or attempt.evidence_status is not EvidenceStatus.AVAILABLE
        or _timestamp(attempt.observed_at) > _timestamp(evaluated_at)
        or not isinstance(response, Mapping)
        or response.get("host_id") != host_id
        or response.get("agent_online") is not True
    ):
        return _condition(
            "current_endpoint_state", ActionGateConditionStatus.UNKNOWN,
            "current_crowdstrike_state_unavailable", refs,
        ), "unknown"
    try:
        last_seen = _timestamp(response.get("last_seen_at"))
    except (TypeError, ValueError):
        return _condition(
            "current_endpoint_state", ActionGateConditionStatus.UNKNOWN,
            "crowdstrike_last_seen_missing", refs,
        ), "unknown"
    if last_seen > _timestamp(evaluated_at):
        return _condition(
            "current_endpoint_state", ActionGateConditionStatus.UNKNOWN,
            "crowdstrike_last_seen_in_future", refs,
        ), "unknown"
    isolation_state = response.get("isolation_status")
    if isolation_state != "not_contained":
        return _condition(
            "current_endpoint_state", ActionGateConditionStatus.NOT_MET,
            "host_already_contained_or_state_unresolved", refs,
        ), isolation_state if isinstance(isolation_state, str) else "unknown"
    return _condition(
        "current_endpoint_state", ActionGateConditionStatus.MET,
        "host_online_and_not_contained", refs,
    ), isolation_state


def _judgment_condition(
    decision: DecisionRecord,
    required_evidence: tuple[EvidenceRef, ...],
) -> ActionGateCondition:
    judgments = {item.question_id: item for item in decision.judgments}
    execution = judgments.get("process_execution")
    eligibility = judgments.get("containment_eligibility")
    if (
        execution is None or execution.value != "confirmed"
        or eligibility is None or eligibility.value != "supported"
    ):
        return _condition(
            "decision_support", ActionGateConditionStatus.NOT_MET,
            "decision_does_not_support_isolation",
        )
    cited = set(execution.evidence_refs) | set(eligibility.evidence_refs)
    if (
        not set(required_evidence).issubset(cited)
        or not set(required_evidence).issubset(decision.evidence_refs)
    ):
        return _condition(
            "decision_support", ActionGateConditionStatus.UNKNOWN,
            "decision_evidence_does_not_cover_isolation_basis",
            tuple(reference for reference in required_evidence if reference in cited),
        )
    return _condition(
        "decision_support", ActionGateConditionStatus.MET,
        "decision_and_evidence_support_isolation",
        required_evidence,
    )


def _proposal_condition(
    proposal: ActionProposal,
    classification: str,
    required_evidence: tuple[EvidenceRef, ...],
) -> ActionGateCondition:
    expected_risk = {
        "ordinary": ActionRisk.MEDIUM,
        "protected": ActionRisk.HIGH,
    }.get(classification)
    matches = (
        proposal.action_name == "isolate_endpoint"
        and proposal.requires_approval
        and expected_risk is not None
        and proposal.risk is expected_risk
        and set(required_evidence).issubset(proposal.evidence_refs)
    )
    return _condition(
        "proposal_scope_and_risk",
        ActionGateConditionStatus.MET if matches else ActionGateConditionStatus.NOT_MET,
        "exact_host_action_and_risk_verified"
        if matches else "action_scope_risk_or_evidence_mismatch",
        required_evidence,
    )


def _confirmed_execution_events(
    case: Case,
    host_id: str,
    host_source_namespace: str | None,
    evaluated_at: str,
):
    file_hashes = {
        entity.normalized_value for entity in case.entities
        if entity.entity_type is EntityType.FILE_HASH
    }
    return tuple(
        event for event in case.events
        if event.event_type == "process_execution"
        and event.source_namespace == host_source_namespace
        and event.payload.get("device_id") == host_id
        and event.payload.get("execution_status") == "observed"
        and event.payload.get("file_hash") in file_hashes
        and _timestamp(event.occurred_at) <= _timestamp(evaluated_at)
    )


def _unique_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str,
    evaluated_at: str,
) -> EnrichmentAttempt | None:
    matches = tuple(
        attempt for attempt in attempts
        if (attempt.provider, attempt.operation, attempt.target)
        == (provider, operation, target)
        and _timestamp(attempt.observed_at) <= _timestamp(evaluated_at)
    )
    return matches[0] if len(matches) == 1 else None


def _attempt_ref(attempt: EnrichmentAttempt | None) -> EvidenceRef | None:
    return (
        EvidenceRef("enrichment", attempt.attempt_id) if attempt is not None else None
    )


def _condition(
    condition_id: str,
    status: ActionGateConditionStatus,
    reason_code: str,
    evidence_refs: tuple[EvidenceRef, ...] = (),
) -> ActionGateCondition:
    return ActionGateCondition(
        condition_id, status, reason_code,
        tuple(dict.fromkeys(evidence_refs)),
    )


def _identifier(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not any(character.isspace() for character in value)
    )


def _nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include a UTC offset")
    return parsed
