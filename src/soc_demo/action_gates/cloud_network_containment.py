"""Gate cloud workload network restrictions on exact scope and A3 authority."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from ..cloud_workload_actions import (
    CLOUD_WORKLOAD_RESPONSE_VERSION,
    cloud_network_plan_digest,
    cloud_workload_proposal_id,
)
from ..cloud_resource_names import cloud_lookup_target_matches
from ..domain import (
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    ActionRisk,
    ActionRoutingStatus,
    ApprovalRole,
    ArtifactRef,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    Entity,
    EntityType,
    EvidenceRef,
    EvidenceStatus,
    Event,
    PendingApprovalRequest,
)
from ..errors import WorkflowError
from ..sops import ResolvedSopBundle, sop_requirement_ref


GATE_ID = "cloud-network-containment-approval"
GATE_VERSION = "1"
_GOOGLE_CLOUD = "Google Cloud"
_SERVICE_NOW = "ServiceNow CMDB"
_PLAN_EVENT_TYPE = "cloud_network_containment_plan"


def evaluate_cloud_network_containment(
    proposal: ActionProposal,
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
    evaluated_at: str,
) -> ActionGateDecision:
    """Return a blocked A3 route only when current scope and plan are verified."""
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
    _time(evaluated_at)

    resource = _exact_resource(case, proposal.target)
    instance = _latest_attempt(
        attempts, _GOOGLE_CLOUD, "instance_lookup", proposal.target, evaluated_at,
    )
    asset = _latest_attempt(
        attempts, _SERVICE_NOW, "configuration_item_lookup",
        _host_id(case, resource), evaluated_at,
    )
    network = _latest_attempt(
        attempts, _GOOGLE_CLOUD, "network_policy_lookup", proposal.target, evaluated_at,
    )
    resource_record = _latest_attempt(
        attempts, _GOOGLE_CLOUD, "resource_lookup", proposal.target, evaluated_at,
    )
    resource_ref = _entity_ref(resource)
    instance_ref = _attempt_ref(instance)
    asset_ref = _attempt_ref(asset)
    network_ref = _attempt_ref(network)
    resource_record_ref = _attempt_ref(resource_record)

    identity_status, identity_reason = _identity_state(
        resource, instance, asset, resource_record,
    )
    identity_condition = _condition(
        "exact_workload_identity", identity_status, identity_reason,
        _refs((*resource_ref, instance_ref, asset_ref, resource_record_ref)),
    )
    owner_id, legal_restriction = _asset_fields(asset)
    judgment_condition = _judgment_condition(decision)
    asset_condition = _asset_classification_condition(asset, resource)
    network_condition = _network_condition(network, instance, proposal.target, evaluated_at)
    plan, plan_condition = _plan_condition(
        case, proposal, decision, attempts, resource, instance, asset, network, evaluated_at,
    )
    continuity_condition = _continuity_condition(asset, plan)
    preservation_condition = _preservation_condition(plan)
    owner_condition = _owner_condition(owner_id, plan, asset_ref)
    sop_refs = _sop_refs(sop_bundle)
    authority_condition = _condition(
        "sop_authority",
        ActionGateConditionStatus.MET if sop_refs is not None
        else ActionGateConditionStatus.UNKNOWN,
        "cloud_authority_requirements_verified"
        if sop_refs is not None else "cloud_authority_requirements_missing",
    )
    if legal_restriction is False:
        legal_condition = _condition(
            "legal_direction", ActionGateConditionStatus.MET,
            "no_legal_restriction_recorded", (asset_ref,) if asset_ref else (),
        )
    elif legal_restriction is True:
        legal_condition = _condition(
            "legal_direction", ActionGateConditionStatus.NOT_MET,
            "legal_direction_required", (asset_ref,) if asset_ref else (),
        )
    else:
        legal_condition = _condition(
            "legal_direction", ActionGateConditionStatus.UNKNOWN,
            "legal_restriction_unknown", (asset_ref,) if asset_ref else (),
        )

    base_conditions = (
        identity_condition,
        asset_condition,
        judgment_condition,
        network_condition,
        plan_condition,
        continuity_condition,
        preservation_condition,
        owner_condition,
        authority_condition,
        legal_condition,
    )
    gate_id = f"{GATE_ID}-{proposal.proposal_id}"
    requirement_ref = sop_refs.get("CW-VM-03") if sop_refs is not None else None
    approval_request = None
    routing_status = ActionRoutingStatus.UNRESOLVED
    approval_condition = _condition(
        "required_approval", ActionGateConditionStatus.UNKNOWN,
        "approval_route_not_established",
    )
    all_met = all(item.status is ActionGateConditionStatus.MET for item in base_conditions)
    if legal_restriction is True and all(
        item.status is ActionGateConditionStatus.MET
        for item in base_conditions if item.condition_id != "legal_direction"
    ):
        routing_status = ActionRoutingStatus.LEGAL_DIRECTION_PENDING
    elif all_met and owner_id is not None and sop_refs is not None and plan is not None:
        evidence_refs = _refs((
            *proposal.evidence_refs,
            *resource_ref,
            instance_ref,
            asset_ref,
            network_ref,
            resource_record_ref,
            EvidenceRef("event", plan.event_id),
        ))
        approval_request = PendingApprovalRequest(
            f"a3-approval-{proposal.proposal_id}",
            gate_id,
            proposal.proposal_id,
            "A3",
            proposal.proposed_by,
            owner_id,
            (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER),
            evaluated_at,
            (sop_refs["AUTH-02"], sop_refs["AUTH-04"]),
            evidence_refs,
        )
        routing_status = ActionRoutingStatus.A3_APPROVAL_PENDING
        approval_condition = _condition(
            "required_approval", ActionGateConditionStatus.NOT_MET,
            "tier_three_and_service_owner_approval_required", evidence_refs,
        )
    conditions = (*base_conditions, approval_condition)
    return ActionGateDecision(
        gate_id,
        GATE_VERSION,
        proposal,
        ActionGateOutcome.BLOCKED,
        evaluated_at,
        conditions,
        requirement_ref=requirement_ref,
        approval_request=approval_request,
        routing_status=routing_status,
    )


def routing_matches_gate(
    gate: ActionGateDecision,
    case: Case,
    decision: DecisionRecord,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
) -> bool:
    """Check that a saved cloud route still matches its plan and evidence."""
    expected = evaluate_cloud_network_containment(
        gate.proposal, decision, case, attempts, sop_bundle, gate.evaluated_at,
    )
    return expected == gate


def _identity_state(
    resource: Entity | None,
    instance: EnrichmentAttempt | None,
    asset: EnrichmentAttempt | None,
    resource_record: EnrichmentAttempt | None,
) -> tuple[ActionGateConditionStatus, str]:
    if resource is None or not all(_available(item) for item in (
        instance, asset, resource_record,
    )):
        return ActionGateConditionStatus.UNKNOWN, "workload_identity_evidence_missing"
    instance_response = instance.response
    asset_response = asset.response
    resource_response = resource_record.response
    if not all(isinstance(item, Mapping) for item in (
        instance_response, asset_response, resource_response,
    )):
        return ActionGateConditionStatus.UNKNOWN, "workload_identity_evidence_incomplete"
    host_id = instance_response.get("name")
    instance_id = instance_response.get("id")
    resource_path = _resource_path(resource.normalized_value)
    mappings_match = (
        resource_response.get("resource_name") == resource.normalized_value
        and _resource_path(instance_response.get("resource_name")) == resource_path
        and _resource_path(asset_response.get("resource_name")) == resource_path
        and asset_response.get("host_id") == host_id
        and asset_response.get("instance_id") == instance_id
        and _identifier(instance_id)
        and _identifier(asset_response.get("configuration_item_id"))
        and _identifier(asset_response.get("record_version"))
    )
    if mappings_match:
        return ActionGateConditionStatus.MET, "exact_workload_identity_verified"
    return ActionGateConditionStatus.NOT_MET, "workload_records_conflict"


def _judgment_condition(decision: DecisionRecord) -> ActionGateCondition:
    required = {
        "workload_identity": "resolved",
        "asset_classification": "protected",
        "configuration_integrity": "unauthorized_change",
        "containment_eligibility": "supported",
    }
    by_id: dict[str, list] = {}
    for judgment in decision.judgments:
        by_id.setdefault(judgment.question_id, []).append(judgment)
    if any(len(by_id.get(question, ())) != 1 for question in required):
        return _condition(
            "supported_findings", ActionGateConditionStatus.UNKNOWN,
            "required_judgment_missing_or_ambiguous",
        )
    if any(by_id[question][0].value != expected
           for question, expected in required.items()):
        return _condition(
            "supported_findings", ActionGateConditionStatus.NOT_MET,
            "containment_findings_not_supported",
        )
    refs = _refs(
        reference for question in required
        for reference in by_id[question][0].evidence_refs
    )
    return _condition(
        "supported_findings", ActionGateConditionStatus.MET,
        "containment_findings_supported", refs,
    )


def _network_condition(
    network: EnrichmentAttempt | None,
    instance: EnrichmentAttempt | None,
    target: str,
    evaluated_at: str,
) -> ActionGateCondition:
    reference = _attempt_ref(network)
    refs = (reference,) if reference else ()
    if not _available(network) or not _available(instance):
        return _condition(
            "effective_network_policy", ActionGateConditionStatus.UNKNOWN,
            "network_policy_evidence_missing", refs,
        )
    response = network.response
    instance_response = instance.response
    if not isinstance(response, Mapping) or not isinstance(instance_response, Mapping):
        return _condition(
            "effective_network_policy", ActionGateConditionStatus.UNKNOWN,
            "network_policy_response_incomplete", refs,
        )
    if (
        _resource_path(response.get("resource_name")) != _resource_path(target)
        or response.get("instance_id") != instance_response.get("id")
        or response.get("effective_policy_coverage") != "complete"
        or not _identifier(response.get("policy_fingerprint"))
    ):
        return _condition(
            "effective_network_policy", ActionGateConditionStatus.UNKNOWN,
            "network_policy_coverage_unknown", refs,
        )
    state = response.get("network_containment_state")
    if state == "not_contained":
        return _condition(
            "effective_network_policy", ActionGateConditionStatus.MET,
            "workload_not_currently_contained", refs,
        )
    if state == "contained":
        return _condition(
            "effective_network_policy", ActionGateConditionStatus.NOT_MET,
            "workload_already_contained", refs,
        )
    return _condition(
        "effective_network_policy", ActionGateConditionStatus.UNKNOWN,
        "network_containment_state_unresolved", refs,
    )


def _plan_condition(
    case: Case,
    proposal: ActionProposal,
    decision: DecisionRecord,
    attempts: tuple[EnrichmentAttempt, ...],
    resource: Entity | None,
    instance: EnrichmentAttempt | None,
    asset: EnrichmentAttempt | None,
    network: EnrichmentAttempt | None,
    evaluated_at: str,
) -> tuple[Event | None, ActionGateCondition]:
    if resource is None or not _available(instance):
        return None, _condition(
            "containment_plan", ActionGateConditionStatus.UNKNOWN,
            "network_plan_scope_unavailable",
        )
    instance_response = instance.response
    instance_id = (
        instance_response.get("id") if isinstance(instance_response, Mapping) else None
    )
    events = tuple(
        event for event in case.events
        if event.event_type == _PLAN_EVENT_TYPE
        and _time(event.occurred_at) <= _time(evaluated_at)
        and event.payload.get("resource_name") == resource.normalized_value
        and event.payload.get("instance_id") == instance_id
    )
    if len(events) != 1:
        return None, _condition(
            "containment_plan", ActionGateConditionStatus.UNKNOWN,
            "network_plan_missing_or_ambiguous",
        )
    plan, = events
    ref = EvidenceRef("event", plan.event_id)
    payload = plan.payload
    plan_valid = _valid_plan(payload, resource, instance_id, asset, network, evaluated_at)
    if not plan_valid or not _proposal_matches(
        proposal, decision, case, resource, instance_id, payload,
    ):
        return plan, _condition(
            "containment_plan", ActionGateConditionStatus.NOT_MET,
            "network_plan_scope_or_digest_mismatch", (ref,),
        )
    return plan, _condition(
        "containment_plan", ActionGateConditionStatus.MET,
        "network_plan_verified", (ref,),
    )


def _valid_plan(
    payload: Mapping,
    resource: Entity,
    instance_id: str,
    asset: EnrichmentAttempt | None,
    network: EnrichmentAttempt | None,
    evaluated_at: str,
) -> bool:
    if not _available(asset) or not _available(network):
        return False
    asset_response = asset.response
    network_response = network.response
    if not isinstance(asset_response, Mapping) or not isinstance(network_response, Mapping):
        return False
    required_ids = (
        "record_id", "record_version", "plan_id", "owner_identity",
        "restriction_owner", "operator_identity", "plan_digest",
    )
    required_text = (
        "retained_investigation_access", "implementation_scope", "reversal_method",
    )
    if (
        any(not _identifier(payload.get(field)) for field in required_ids)
        or any(not _text(payload.get(field)) for field in required_text)
    ):
        return False
    if (
        payload.get("resource_name") != resource.normalized_value
        or payload.get("instance_id") != instance_id
        or payload.get("owner_identity") != asset_response.get("owner_identity")
        or payload.get("policy_fingerprint") != network_response.get("policy_fingerprint")
        or cloud_network_plan_digest(payload) != payload.get("plan_digest")
    ):
        return False
    affected_resources = payload.get("affected_resources")
    restrictions = payload.get("traffic_restrictions")
    verification = payload.get("verification_criteria")
    continuity = payload.get("continuity_assessment")
    preservation = payload.get("preservation_review")
    deadline = payload.get("review_deadline")
    if (
        affected_resources != [resource.normalized_value]
        or not isinstance(restrictions, list) or not restrictions
        or not all(_valid_restriction(item) for item in restrictions)
        or not _text_list(verification)
        or not isinstance(continuity, Mapping)
        or continuity.get("status") != "verified"
        or continuity.get("failover_readiness") != "ready"
        or not _identifier(continuity.get("record_id"))
        or not isinstance(preservation, Mapping)
        or preservation.get("status") != "verified"
        or not _identifier(preservation.get("record_id"))
    ):
        return False
    try:
        return isinstance(deadline, str) and _time(deadline) > _time(evaluated_at)
    except (AttributeError, TypeError, ValueError):
        return False


def _continuity_condition(
    asset: EnrichmentAttempt | None,
    plan: Event | None,
) -> ActionGateCondition:
    refs = tuple(ref for ref in (_attempt_ref(asset),
                                  EvidenceRef("event", plan.event_id) if plan else None)
                 if ref is not None)
    response = asset.response if asset is not None else None
    continuity = plan.payload.get("continuity_assessment") if plan else None
    if not isinstance(response, Mapping) or not isinstance(continuity, Mapping):
        return _condition(
            "service_continuity", ActionGateConditionStatus.UNKNOWN,
            "failover_readiness_unverified", refs,
        )
    verified = (
        response.get("failover_readiness") == "ready"
        and continuity.get("status") == "verified"
        and continuity.get("failover_readiness") == "ready"
        and _identifier(continuity.get("record_id"))
    )
    return _condition(
        "service_continuity",
        ActionGateConditionStatus.MET if verified else ActionGateConditionStatus.UNKNOWN,
        "service_continuity_verified" if verified else "failover_readiness_unverified",
        refs,
    )


def _preservation_condition(plan: Event | None) -> ActionGateCondition:
    if plan is None:
        return _condition(
            "evidence_preservation", ActionGateConditionStatus.UNKNOWN,
            "preservation_review_missing",
        )
    preservation = plan.payload.get("preservation_review")
    ref = EvidenceRef("event", plan.event_id)
    verified = (
        isinstance(preservation, Mapping)
        and preservation.get("status") == "verified"
        and _identifier(preservation.get("record_id"))
    )
    return _condition(
        "evidence_preservation",
        ActionGateConditionStatus.MET if verified else ActionGateConditionStatus.UNKNOWN,
        "preservation_review_verified" if verified else "preservation_review_unverified",
        (ref,),
    )


def _owner_condition(
    owner_id: str | None,
    plan: Event | None,
    asset_ref: EvidenceRef | None,
) -> ActionGateCondition:
    event_ref = EvidenceRef("event", plan.event_id) if plan is not None else None
    refs = tuple(ref for ref in (asset_ref, event_ref) if ref is not None)
    if owner_id is None or plan is None:
        return _condition(
            "accountable_owner", ActionGateConditionStatus.UNKNOWN,
            "accountable_owner_mapping_missing", refs,
        )
    if plan.payload.get("owner_identity") != owner_id:
        return _condition(
            "accountable_owner", ActionGateConditionStatus.NOT_MET,
            "plan_owner_does_not_match_asset_record", refs,
        )
    return _condition(
        "accountable_owner", ActionGateConditionStatus.MET,
        "accountable_owner_verified", refs,
    )


def _sop_refs(sop_bundle: ResolvedSopBundle | None) -> dict[str, ArtifactRef] | None:
    if sop_bundle is None:
        return None
    required_ids = ("AUTH-02", "AUTH-04", "CW-VM-03")
    requirements = {
        item.requirement_id: item
        for item in sop_bundle.requirements
        if item.requirement_id in required_ids and item.is_mandatory
    }
    if set(requirements) != set(required_ids):
        return None
    return {
        requirement_id: sop_requirement_ref(requirement, sop_bundle.bundle)
        for requirement_id, requirement in requirements.items()
    }


def _proposal_matches(
    proposal: ActionProposal,
    decision: DecisionRecord,
    case: Case,
    resource: Entity,
    instance_id: str,
    plan_payload: Mapping,
) -> bool:
    expected_id = cloud_workload_proposal_id(
        case.case_id, resource.normalized_value, instance_id, plan_payload,
    )
    questions = {
        "workload_identity",
        "asset_classification",
        "configuration_integrity",
        "workload_containment_state",
        "containment_eligibility",
    }
    judgments = tuple(item for item in decision.judgments if item.question_id in questions)
    refs = {ref for item in judgments for ref in item.evidence_refs}
    if len(judgments) != len(questions) or {
        item.question_id for item in judgments
    } != questions:
        return False
    refs.add(EvidenceRef("entity", resource.entity_id))
    refs.add(EvidenceRef("event", next(
        event.event_id for event in case.events
        if event.event_type == _PLAN_EVENT_TYPE
        and event.payload.get("resource_name") == resource.normalized_value
        and event.payload.get("instance_id") == instance_id
    )))
    return (
        proposal.proposal_id == expected_id
        and proposal.action_name == "restrict_cloud_workload_network"
        and proposal.target == resource.normalized_value
        and proposal.risk is ActionRisk.HIGH
        and proposal.requires_approval
        and proposal.proposed_by == CLOUD_WORKLOAD_RESPONSE_VERSION
        and proposal.created_at == decision.created_at
        and refs.issubset(set(proposal.evidence_refs))
    )
    if set(requirements) != set(required_ids):
        return None
    return {
        requirement_id: sop_requirement_ref(requirement, sop_bundle.bundle)
        for requirement_id, requirement in requirements.items()
    }


def _asset_fields(attempt: EnrichmentAttempt | None) -> tuple[str | None, bool | None]:
    if not _available(attempt) or not isinstance(attempt.response, Mapping):
        return None, None
    response = attempt.response
    owner_id = response.get("owner_identity")
    legal = response.get("legal_restriction")
    return (owner_id if _identifier(owner_id) else None,
            legal if type(legal) is bool else None)


def _asset_classification_condition(
    attempt: EnrichmentAttempt | None,
    resource: Entity | None,
) -> ActionGateCondition:
    reference = _attempt_ref(attempt)
    refs = (reference,) if reference else ()
    if not _available(attempt) or not isinstance(attempt.response, Mapping):
        return _condition(
            "protected_asset", ActionGateConditionStatus.UNKNOWN,
            "asset_classification_unavailable", refs,
        )
    response = attempt.response
    if (
        resource is None
        or _resource_path(response.get("resource_name"))
        != _resource_path(resource.normalized_value)
    ):
        return _condition(
            "protected_asset", ActionGateConditionStatus.NOT_MET,
            "asset_resource_scope_mismatch", refs,
        )
    if response.get("classification") != "protected":
        return _condition(
            "protected_asset", ActionGateConditionStatus.NOT_MET,
            "asset_not_classified_protected", refs,
        )
    return _condition(
        "protected_asset", ActionGateConditionStatus.MET,
        "protected_asset_verified", refs,
    )


def _exact_resource(case: Case, target: str) -> Entity | None:
    matches = tuple(
        item for item in case.entities
        if item.entity_type is EntityType.CLOUD_RESOURCE
        and item.normalized_value == target
    )
    return matches[0] if len(matches) == 1 else None


def _host_id(case: Case, resource: Entity | None) -> str | None:
    hosts = tuple(item for item in case.entities if item.entity_type is EntityType.HOST)
    return hosts[0].normalized_value if resource is not None and len(hosts) == 1 else None


def _latest_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str | None,
    evaluated_at: str,
) -> EnrichmentAttempt | None:
    if target is None:
        return None
    matches = tuple(
        item for item in attempts
        if (item.provider, item.operation) == (provider, operation)
        and cloud_lookup_target_matches(provider, operation, item.target, target)
        and _time(item.observed_at) <= _time(evaluated_at)
    )
    return max(matches, key=lambda item: _time(item.observed_at), default=None)


def _available(attempt: EnrichmentAttempt | None) -> bool:
    return attempt is not None and attempt.evidence_status is EvidenceStatus.AVAILABLE


def _attempt_ref(attempt: EnrichmentAttempt | None) -> EvidenceRef | None:
    return EvidenceRef("enrichment", attempt.attempt_id) if attempt is not None else None


def _entity_ref(entity: Entity | None) -> tuple[EvidenceRef, ...]:
    return () if entity is None else (EvidenceRef("entity", entity.entity_id),)


def _condition(
    condition_id: str,
    status: ActionGateConditionStatus,
    reason_code: str,
    refs: tuple[EvidenceRef, ...] = (),
) -> ActionGateCondition:
    return ActionGateCondition(condition_id, status, reason_code, _refs(refs))


def _valid_restriction(value: object) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("direction") in {"ingress", "egress"}
        and value.get("action") == "deny"
        and _identifier(value.get("peer"))
    )


def _text_list(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(
        _text(item) for item in value
    )


def _resource_path(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    prefix = "//compute.googleapis.com/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    return value if value.startswith("projects/") and not any(
        character.isspace() for character in value
    ) else None


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(
        character.isspace() for character in value
    )


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _refs(values) -> tuple[EvidenceRef, ...]:
    return tuple(dict.fromkeys(item for item in values if item is not None))


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
