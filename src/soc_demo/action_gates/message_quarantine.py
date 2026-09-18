"""Check the synthetic AUTH-03 prerequisites for message quarantine proposals."""

from __future__ import annotations

from collections.abc import Mapping

from ..domain import (
    ActionGateCondition,
    ActionGateConditionStatus,
    ActionGateDecision,
    ActionGateOutcome,
    ActionProposal,
    ActionTargetScope,
    ArtifactRef,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EntityType,
    EvidenceRef,
    EvidenceStatus,
    SopRequirement,
)
from ..sops import ResolvedSopBundle, sop_requirement_ref


GATE_ID = "auth-03-a1-message-quarantine"
GATE_VERSION = "1"
_PROFILE_PROVIDER = "Frontier Messaging Directory"
_PROFILE_OPERATION = "mailbox_profile_lookup"
_SCOPE_OPERATION = "message_containment_scope_lookup"
_MALICIOUS_VERDICTS = {"malicious", "phishing", "malware"}


def evaluate_message_quarantine(
    proposal: ActionProposal,
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
    evaluated_at: str,
) -> ActionGateDecision:
    """Return an auditable allow-or-block result for one A1 proposal."""
    requirement, requirement_ref = _auth03_requirement(sop_bundle)
    conditions = (
        _requirement_condition(requirement),
        _malicious_basis_condition(proposal, decision, case, attempts),
        _exact_target_condition(proposal, case, attempts),
        _mailbox_condition(proposal, attempts),
        _preservation_condition(proposal, attempts),
        _bounded_effect_condition(proposal, attempts),
        _incident_owner_condition(proposal, case, attempts),
        _verification_condition(proposal, attempts),
    )
    outcome = (
        ActionGateOutcome.ALLOWED
        if all(condition.status is ActionGateConditionStatus.MET for condition in conditions)
        else ActionGateOutcome.BLOCKED
    )
    return ActionGateDecision(
        gate_id=f"{GATE_ID}-{proposal.proposal_id}",
        gate_version=GATE_VERSION,
        proposal=proposal,
        outcome=outcome,
        evaluated_at=evaluated_at,
        conditions=conditions,
        requirement_ref=requirement_ref,
    )


def _auth03_requirement(
    sop_bundle: ResolvedSopBundle | None,
) -> tuple[SopRequirement | None, ArtifactRef | None]:
    if sop_bundle is None:
        return None, None
    matches = [
        item for item in sop_bundle.requirements
        if item.requirement_id == "AUTH-03"
    ]
    if len(matches) != 1:
        return None, None
    requirement = matches[0]
    if not requirement.is_mandatory or "A1" not in requirement.statement:
        return None, None
    return requirement, sop_requirement_ref(requirement, sop_bundle.bundle)


def _requirement_condition(
    requirement: SopRequirement | None,
) -> ActionGateCondition:
    status = (
        ActionGateConditionStatus.MET
        if requirement is not None
        else ActionGateConditionStatus.UNKNOWN
    )
    reason = "auth03_requirement_present" if requirement else "auth03_requirement_missing"
    return ActionGateCondition("auth03_requirement", status, reason)


def _exact_target_condition(
    proposal: ActionProposal,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("exact_message_recipient", "unknown", "target_scope_missing")
    if proposal.target != scope.message_id:
        return _condition("exact_message_recipient", "not_met", "proposal_target_mismatch")
    events = [
        event for event in case.events
        if event.event_type == "message_received"
        and event.payload.get("message_id") == scope.message_id
        and event.payload.get("recipient") == scope.recipient_id
    ]
    if len(events) != 1:
        return _condition("exact_message_recipient", "unknown", "message_recipient_not_unique")
    event = events[0]
    attempt = _find_attempt(
        attempts, _PROFILE_PROVIDER, _SCOPE_OPERATION, scope.message_id,
    )
    if attempt is None:
        return _condition("exact_message_recipient", "unknown", "message_scope_record_missing")
    ref = EvidenceRef("enrichment", attempt.attempt_id)
    refs = (EvidenceRef("event", event.event_id), ref)
    if attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition("exact_message_recipient", "unknown", "message_scope_unavailable", refs)
    if ref not in proposal.evidence_refs:
        return _condition("exact_message_recipient", "unknown", "message_scope_not_cited", refs)
    response = attempt.response
    if not isinstance(response, Mapping):
        return _condition(
            "exact_message_recipient", "unknown", "message_scope_record_missing", refs
        )
    if attempt.target != scope.message_id or response.get("message_id") != scope.message_id:
        return _condition(
            "exact_message_recipient", "not_met", "message_scope_record_mismatch", refs
        )
    if not _has_record_id(response):
        return _condition(
            "exact_message_recipient", "unknown", "message_scope_record_id_missing", refs
        )
    matched = response.get("matched_targets")
    count = response.get("match_count")
    preview = response.get("preview_performed")
    if preview is False:
        return _condition("exact_message_recipient", "not_met", "message_scope_not_previewed", refs)
    if preview is not True or not isinstance(count, int) or isinstance(count, bool):
        return _condition("exact_message_recipient", "unknown", "message_scope_not_previewed", refs)
    if count != 1:
        return _condition("exact_message_recipient", "not_met", "message_scope_not_exact", refs)
    if not isinstance(matched, list) or len(matched) != 1:
        return _condition(
            "exact_message_recipient", "unknown", "message_scope_match_list_invalid", refs
        )
    if matched[0] != {"message_id": scope.message_id, "recipient_id": scope.recipient_id}:
        return _condition(
            "exact_message_recipient", "not_met", "message_scope_target_mismatch", refs
        )
    return _condition("exact_message_recipient", "met", "message_scope_exact", refs)


def _mailbox_condition(
    proposal: ActionProposal,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("ordinary_mailbox", "unknown", "target_scope_missing")
    attempt = _find_attempt(attempts, _PROFILE_PROVIDER, _PROFILE_OPERATION, scope.recipient_id)
    if attempt is None:
        return _condition("ordinary_mailbox", "unknown", "mailbox_profile_missing")
    ref = EvidenceRef("enrichment", attempt.attempt_id)
    if attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition("ordinary_mailbox", "unknown", "mailbox_profile_unavailable", (ref,))
    response = attempt.response
    if not isinstance(response, Mapping):
        return _condition("ordinary_mailbox", "unknown", "mailbox_profile_record_missing", (ref,))
    required = (
        "mailbox_id", "mailbox_type", "business_function", "vip_status",
        "privilege_status", "protection_status", "handling_restrictions",
    )
    if any(key not in response for key in required) or not _has_record_id(response):
        return _condition("ordinary_mailbox", "unknown", "mailbox_profile_incomplete", (ref,))
    if not _nonempty(response.get("accountable_owner_id")):
        return _condition("ordinary_mailbox", "unknown", "mailbox_owner_missing", (ref,))
    if ref not in proposal.evidence_refs:
        return _condition("ordinary_mailbox", "unknown", "mailbox_profile_not_cited", (ref,))
    if response.get("mailbox_id") != scope.recipient_id or attempt.target != scope.recipient_id:
        return _condition("ordinary_mailbox", "not_met", "mailbox_identity_mismatch", (ref,))
    statuses = (
        response.get("mailbox_type"), response.get("business_function"),
        response.get("vip_status"), response.get("privilege_status"),
        response.get("protection_status"),
    )
    if any(value in (None, "unknown", "") for value in statuses):
        return _condition("ordinary_mailbox", "unknown", "mailbox_classification_unknown", (ref,))
    if not isinstance(response.get("handling_restrictions"), list):
        return _condition("ordinary_mailbox", "unknown", "mailbox_restrictions_invalid", (ref,))
    if (
        response.get("mailbox_type") != "user"
        or response.get("business_function") != "ordinary_workforce"
        or response.get("vip_status") != "not_vip"
        or response.get("privilege_status") != "not_privileged"
        or response.get("protection_status") != "unrestricted"
        or response.get("handling_restrictions") != []
    ):
        return _condition("ordinary_mailbox", "not_met", "mailbox_not_eligible", (ref,))
    return _condition("ordinary_mailbox", "met", "mailbox_eligible", (ref,))


def _preservation_condition(
    proposal: ActionProposal,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("preservation_and_restoration", "unknown", "target_scope_missing")
    attempt = _find_attempt(attempts, _PROFILE_PROVIDER, _SCOPE_OPERATION, scope.message_id)
    ref = EvidenceRef("enrichment", attempt.attempt_id) if attempt else None
    refs = (ref,) if ref else ()
    if attempt is None or attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition(
            "preservation_and_restoration", "unknown", "message_scope_unavailable", refs
        )
    response = attempt.response
    if not isinstance(response, Mapping):
        return _condition(
            "preservation_and_restoration", "unknown", "message_scope_record_missing", refs
        )
    required = (
        response.get("preservation_status"), response.get("preservation_record_id"),
        response.get("restoration_status"), response.get("restoration_method"),
    )
    if not all(_nonempty(value) for value in required):
        return _condition(
            "preservation_and_restoration", "unknown", "preservation_or_restore_unknown", refs
        )
    if (
        response.get("preservation_status") != "available"
        or response.get("restoration_status") != "available"
    ):
        return _condition(
            "preservation_and_restoration", "not_met",
            "preservation_or_restore_unavailable", refs,
        )
    return _condition(
        "preservation_and_restoration", "met", "preservation_and_restore_available", refs
    )


def _bounded_effect_condition(
    proposal: ActionProposal,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("bounded_effect", "unknown", "target_scope_missing")
    attempt = _find_attempt(attempts, _PROFILE_PROVIDER, _SCOPE_OPERATION, scope.message_id)
    ref = EvidenceRef("enrichment", attempt.attempt_id) if attempt else None
    refs = (ref,) if ref else ()
    if attempt is None or attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition("bounded_effect", "unknown", "message_scope_unavailable", refs)
    response = attempt.response
    if (
        not isinstance(response, Mapping)
        or response.get("effect_scope") in (None, "unknown", "")
    ):
        return _condition("bounded_effect", "unknown", "effect_scope_unknown", refs)
    if response.get("effect_scope") != "exact_message_recipient_only":
        return _condition("bounded_effect", "not_met", "effect_scope_broader_than_target", refs)
    return _condition("bounded_effect", "met", "effect_scope_exact", refs)


def _incident_owner_condition(
    proposal: ActionProposal,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("incident_owner", "unknown", "target_scope_missing")
    attempt = _find_attempt(attempts, _PROFILE_PROVIDER, _SCOPE_OPERATION, scope.message_id)
    ref = EvidenceRef("enrichment", attempt.attempt_id) if attempt else None
    refs = (ref,) if ref else ()
    if attempt is None or attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition("incident_owner", "unknown", "message_scope_unavailable", refs)
    response = attempt.response
    if not isinstance(response, Mapping):
        return _condition("incident_owner", "unknown", "message_scope_record_missing", refs)
    if not _nonempty(response.get("incident_id")):
        return _condition("incident_owner", "unknown", "incident_record_missing", refs)
    if response.get("incident_id") != case.case_id:
        return _condition("incident_owner", "not_met", "incident_case_mismatch", refs)
    if not _nonempty(response.get("incident_owner_id")) or not _nonempty(
        response.get("incident_record_id")
    ):
        return _condition("incident_owner", "unknown", "incident_owner_or_record_missing", refs)
    return _condition("incident_owner", "met", "incident_owner_recorded", refs)


def _verification_condition(
    proposal: ActionProposal,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    scope = proposal.target_scope
    if not isinstance(scope, ActionTargetScope):
        return _condition("outcome_verification", "unknown", "target_scope_missing")
    attempt = _find_attempt(attempts, _PROFILE_PROVIDER, _SCOPE_OPERATION, scope.message_id)
    ref = EvidenceRef("enrichment", attempt.attempt_id) if attempt else None
    refs = (ref,) if ref else ()
    if attempt is None or attempt.evidence_status is not EvidenceStatus.AVAILABLE:
        return _condition("outcome_verification", "unknown", "message_scope_unavailable", refs)
    response = attempt.response
    if not isinstance(response, Mapping):
        return _condition("outcome_verification", "unknown", "message_scope_record_missing", refs)
    verification_scope = response.get("verification_scope")
    verification_method = response.get("verification_method")
    if verification_scope in (None, "unknown", "") or not _nonempty(verification_method):
        return _condition("outcome_verification", "unknown", "verification_method_missing", refs)
    if verification_scope != "exact_message_recipient":
        return _condition("outcome_verification", "not_met", "verification_scope_mismatch", refs)
    return _condition("outcome_verification", "met", "outcome_verifiable", refs)


def _malicious_basis_condition(
    proposal: ActionProposal,
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
) -> ActionGateCondition:
    target_scope = proposal.target_scope
    if not isinstance(target_scope, ActionTargetScope):
        return _condition("malicious_basis", "unknown", "target_scope_missing")
    events = [
        event for event in case.events
        if event.event_type == "message_received"
        and event.payload.get("message_id") == target_scope.message_id
        and event.payload.get("recipient") == target_scope.recipient_id
    ]
    if len(events) != 1:
        return _condition("malicious_basis", "unknown", "message_recipient_not_unique")
    message_ref = EvidenceRef("event", events[0].event_id)
    judgments = [
        item for item in decision.judgments
        if item.question_id == "message_assessment"
    ]
    if len(judgments) != 1 or judgments[0].value != "malicious":
        return _condition(
            "malicious_basis", "not_met", "message_not_assessed_malicious", (message_ref,)
        )
    judgment = judgments[0]
    if message_ref not in judgment.evidence_refs or message_ref not in proposal.evidence_refs:
        return _condition(
            "malicious_basis", "unknown", "message_evidence_not_cited", (message_ref,)
        )

    related_entities = {
        (entity.source_namespace, entity.normalized_value)
        for alert in case.alerts
        if (alert.source_namespace, events[0].event_id) in {
            (alert.source_namespace, event_id) for event_id in alert.event_ids
        }
        for entity in case.entities
        if entity.source_namespace == alert.source_namespace
        and entity.entity_id in alert.entity_ids
        and entity.entity_type in {EntityType.URL, EntityType.FILE_HASH}
    }
    linked_attempts = [
        attempt for attempt in attempts
        if attempt.provider in {"Google Threat Intelligence", "VirusTotal"}
        and attempt.operation in {"url_lookup", "domain_lookup", "file_hash_lookup"}
        and any(value == attempt.target for _, value in related_entities)
    ]
    if not linked_attempts:
        return _condition(
            "malicious_basis", "unknown", "content_or_destination_evidence_missing",
            (message_ref,),
        )
    attempt = max(linked_attempts, key=lambda item: (item.attempt_number, item.attempted_at))
    reputation_ref = EvidenceRef("enrichment", attempt.attempt_id)
    refs = (message_ref, reputation_ref)
    if (
        attempt.evidence_status is not EvidenceStatus.AVAILABLE
        or not isinstance(attempt.response, Mapping)
    ):
        return _condition("malicious_basis", "unknown", "reputation_evidence_unavailable", refs)
    if reputation_ref not in judgment.evidence_refs or reputation_ref not in proposal.evidence_refs:
        return _condition("malicious_basis", "unknown", "reputation_evidence_not_cited", refs)
    verdict = attempt.response.get("verdict")
    if verdict in (None, "unknown", "undetermined", ""):
        return _condition("malicious_basis", "unknown", "reputation_verdict_unknown", refs)
    if verdict not in _MALICIOUS_VERDICTS:
        return _condition("malicious_basis", "not_met", "malicious_basis_not_supported", refs)
    return _condition("malicious_basis", "met", "malicious_basis_supported", refs)


def _find_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str,
) -> EnrichmentAttempt | None:
    matches = [
        item for item in attempts
        if item.provider == provider and item.operation == operation and item.target == target
    ]
    if not matches:
        return None
    selected = max(matches, key=lambda item: (item.attempt_number, item.attempted_at))
    if sum(
        (item.attempt_number, item.attempted_at)
        == (selected.attempt_number, selected.attempted_at)
        for item in matches
    ) != 1:
        return None
    return selected


def _condition(
    condition_id: str,
    status: str,
    reason_code: str,
    refs: tuple[EvidenceRef, ...] = (),
) -> ActionGateCondition:
    return ActionGateCondition(
        condition_id,
        ActionGateConditionStatus(status),
        reason_code,
        refs,
    )


def _has_record_id(response: Mapping[str, object]) -> bool:
    return _nonempty(response.get("record_id"))


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())
