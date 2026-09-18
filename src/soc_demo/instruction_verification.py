"""Assess business instructions using scoped, recorded attestations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from .attestations import AuditRecordRef, AttestationResponse, load_recorded_attestation
from .domain import (
    ArtifactRef, Event, EventFinding, EvidenceRef, SchemaError,
    _parse_timestamp, _require_id, to_dict,
)
from .human_tasks import _fingerprint, subject_from_event


INSTRUCTION_EVENTS = frozenset({"beneficiary_change_request", "payment_instruction_sent"})
INSTRUCTION_VERIFICATION_TASK = "verify_payment_instruction"
INSTRUCTION_AUTHORIZATION_CLAIM = "business_instruction_authorized"


@dataclass(frozen=True, slots=True)
class InstructionAuthorityScope:
    """Declare eligible signers and required terms for one business relationship."""

    scope_id: str
    source_namespace: str
    relationship_id: str
    instruction_type: str
    required_terms: tuple[str, ...]
    signer_ids: tuple[str, ...]
    authority_record: AuditRecordRef
    valid_from: str
    valid_until: str | None = None

    def __post_init__(self) -> None:
        for name in ("scope_id", "source_namespace", "relationship_id", "instruction_type"):
            _require_id(getattr(self, name), name)
        if self.instruction_type not in INSTRUCTION_EVENTS:
            raise SchemaError("scope requires a supported instruction type")
        for name in ("required_terms", "signer_ids"):
            object.__setattr__(self, name, _identifiers(getattr(self, name), name))
        if not isinstance(self.authority_record, AuditRecordRef):
            raise SchemaError("authority_record must identify the scope's source record")
        start = _parse_timestamp(self.valid_from, "valid_from")
        if self.valid_until is not None and _parse_timestamp(
            self.valid_until, "valid_until"
        ) <= start:
            raise SchemaError("scope validity must end after it starts")


@dataclass(frozen=True, slots=True)
class InstructionVerificationPolicy:
    """Pin accepted audit sources, authority scopes, and scope-review identities.

    Required terms name nonempty string fields in normalized instructions.
    Authority records describe business mandates, not expected case outcomes.
    """

    version: str
    record_sources: tuple[str, ...]
    scopes: tuple[InstructionAuthorityScope, ...]
    scope_reviewers: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id(self.version, "version")
        for name in ("record_sources", "scope_reviewers"):
            object.__setattr__(self, name, _identifiers(getattr(self, name), name))
        try:
            scopes = tuple(self.scopes)
        except TypeError as error:
            raise SchemaError("scopes must contain InstructionAuthorityScope values") from error
        if not scopes or any(not isinstance(item, InstructionAuthorityScope) for item in scopes):
            raise SchemaError("scopes must contain InstructionAuthorityScope values")
        keys = [(item.source_namespace, item.relationship_id, item.instruction_type)
                for item in scopes]
        if len(set(keys)) != len(keys):
            raise SchemaError("instruction authority scopes must not overlap")
        object.__setattr__(self, "scopes", scopes)

    @property
    def reference(self) -> ArtifactRef:
        """Bind authority and source configuration without including scenario answers."""
        return ArtifactRef("instruction-verification-policy", self.version, _fingerprint(self))


@dataclass(frozen=True, slots=True)
class InstructionVerificationResult:
    """Retain instruction findings and reviewed-scope coverage beside the summary."""

    value: str
    findings: tuple[EventFinding, ...]
    evidence_refs: tuple[EvidenceRef, ...]
    scope_complete: bool

    @property
    def unresolved(self) -> bool:
        """Keep unresolved instructions and scope visible even after a conclusive denial."""
        return not self.scope_complete or any(item.value == "unknown" for item in self.findings)


def assess_instruction_verification(
    events: tuple[Event, ...], now: datetime, policy: InstructionVerificationPolicy | None,
) -> InstructionVerificationResult:
    """Assess delivered observations without authenticating signers or approving payments."""
    visible = tuple(event for event in events if _time(event.occurred_at) <= now)
    instructions = tuple(sorted(
        (event for event in visible if event.event_type in INSTRUCTION_EVENTS),
        key=lambda item: (item.source_namespace, item.event_id),
    ))
    observations = tuple(_observations(visible))
    findings = tuple(_assess_instruction(event, observations, now, policy)
                     for event in instructions)
    complete, scope_refs = _scope_review(instructions, visible, policy)
    values = {item.value for item in findings}
    value = "failed" if "failed" in values else (
        "verified" if complete and values == {"verified"} else "unknown"
    )
    refs = {ref for finding in findings for ref in finding.evidence_refs}
    return InstructionVerificationResult(value, findings, _refs(refs | set(scope_refs)), complete)


def _assess_instruction(event, observations, now, policy):
    subject = subject_from_event(event)
    refs = {EvidenceRef("event", event.event_id)}

    def finding(value, reason):
        return EventFinding(event.event_id, event.source_namespace, subject.content_hash,
                            value, reason, _refs(refs))

    if policy is None:
        return finding("unknown", "verification_policy_not_configured")
    scopes = [item for item in policy.scopes if (
        item.source_namespace, item.relationship_id, item.instruction_type
    ) == (event.source_namespace, event.payload.get("relationship_id"), event.event_type)]
    if not scopes:
        return finding("unknown", "authority_scope_missing")
    scope = scopes[0]
    if any(not isinstance(event.payload.get(term), str) or not event.payload[term].strip()
           for term in scope.required_terms):
        return finding("unknown", "instruction_terms_incomplete")
    history_refs, problems = _record_history(subject, observations, policy)
    refs.update(history_refs)
    if problems:
        return finding("unknown", ",".join(sorted(problems)))
    qualified = []
    rejected = set()
    for carrier, raw, envelope in observations:
        if not isinstance(raw, Mapping) or raw.get("subject") != to_dict(subject):
            continue
        refs.add(EvidenceRef("event", carrier.event_id))
        try:
            record = load_recorded_attestation(raw)
        except SchemaError:
            rejected.add("invalid_attestation_record")
            continue
        if envelope is not None and envelope != to_dict(subject):
            rejected.add("collection_subject_mismatch")
            continue
        if (record.record.source_namespace not in policy.record_sources or (
            carrier.event_type == "recorded_attestation"
            and carrier.source_namespace != record.record.source_namespace
        )):
            rejected.add("unapproved_record_source")
            continue
        if (record.claim != INSTRUCTION_AUTHORIZATION_CLAIM
                or record.authority_scope != scope.scope_id
                or record.signer_id not in scope.signer_ids):
            rejected.add("attestation_outside_authority")
            continue
        signed = _time(record.signed_at)
        if signed < _time(event.occurred_at) or _time(record.observed_at) > _time(
            carrier.occurred_at
        ):
            rejected.add("attestation_chronology_invalid")
            continue
        if signed < _time(scope.valid_from) or (scope.valid_until is not None
                                               and now >= _time(scope.valid_until)):
            rejected.add("authority_not_current")
            continue
        qualified.append(record)
    if not qualified:
        return finding("unknown", ",".join(sorted(rejected)) or "recorded_signoff_missing")
    responses = {record.response for record in qualified}
    if len(responses) != 1 or AttestationResponse.UNRESOLVED in responses:
        return finding("unknown", "attestations_incomplete_or_conflicting")
    if responses == {AttestationResponse.DENIED}:
        return finding("failed", "recorded_instruction_denial")
    return finding("verified", "recorded_instruction_confirmation")


def _record_history(subject, observations, policy):
    trusted = []
    for carrier, raw, _ in observations:
        if not isinstance(raw, Mapping):
            continue
        try:
            ref = AuditRecordRef(**raw["record"])
        except (SchemaError, KeyError, TypeError):
            continue
        if ref.source_namespace in policy.record_sources and (
            carrier.event_type != "recorded_attestation"
            or carrier.source_namespace == ref.source_namespace
        ):
            trusted.append((carrier, raw, ref))
    identity = to_dict(subject)
    related = {(ref.source_namespace, ref.record_id) for _, raw, ref in trusted
               if raw.get("subject") == identity}
    versions, refs, problems = {}, set(), set()
    for carrier, raw, ref in trusted:
        if (ref.source_namespace, ref.record_id) not in related:
            continue
        refs.add(EvidenceRef("event", carrier.event_id))
        content = {key: value for key, value in raw.items() if key != "observed_at"}
        if versions.setdefault(ref, content) != content:
            problems.add("conflicting_record_revision")
        if raw.get("subject") != identity:
            problems.add("record_subject_conflict")
        try:
            record = load_recorded_attestation(raw)
        except SchemaError:
            problems.add("invalid_attestation_record")
            continue
        if _time(record.observed_at) > _time(carrier.occurred_at):
            problems.add("attestation_chronology_invalid")
        if record.withdrawn_at is not None:
            problems.add("signoff_withdrawn")
    return refs, problems


def _observations(events):
    for event in events:
        if event.event_type == "recorded_attestation":
            yield event, event.payload.get("attestation"), None
        elif (event.source_namespace == "human-task-simulator"
              and event.event_type == "human_evidence_collected"
              and event.payload.get("task_type") == INSTRUCTION_VERIFICATION_TASK):
            observation = event.payload.get("observation")
            if isinstance(observation, Mapping):
                yield event, observation.get("attestation"), event.payload.get("subject", {})


def _scope_review(instructions, events, policy):
    if policy is None or not instructions:
        return False, ()
    expected = {subject_from_event(event) for event in instructions}
    refs = []
    reviews, versions = [], {}
    conflict = False
    for event in events:
        if (event.event_type != "instruction_scope_reviewed"
                or event.source_namespace not in policy.record_sources):
            continue
        refs.append(EvidenceRef("event", event.event_id))
        payload = event.payload
        try:
            record = AuditRecordRef(**payload["record"])
            reviewed = _parse_timestamp(payload["reviewed_at"], "reviewed_at")
            subjects = payload["instruction_subjects"]
            if record.source_namespace != event.source_namespace:
                continue
            if versions.setdefault(record, payload) != payload:
                conflict = True
            if payload["reviewer_id"] not in policy.scope_reviewers:
                continue
            if reviewed < max(_time(item.occurred_at) for item in instructions):
                continue
            valid = (
                reviewed <= _time(event.occurred_at)
                and isinstance(subjects, list) and len(subjects) == len(expected)
                and all(to_dict(subject) in subjects for subject in expected)
            )
        except (SchemaError, KeyError, TypeError):
            valid = False
        reviews.append(valid)
    return bool(reviews) and all(reviews) and not conflict, tuple(refs)


def _identifiers(values, name):
    if isinstance(values, (str, bytes)):
        raise SchemaError(f"{name} must be a sequence of identifiers")
    try:
        items = tuple(values)
    except TypeError as error:
        raise SchemaError(f"{name} must be a sequence of identifiers") from error
    for item in items:
        _require_id(item, name)
    if not items or len(set(items)) != len(items):
        raise SchemaError(f"{name} must contain distinct identifiers")
    return items


def _time(value):
    return _parse_timestamp(value, "timestamp")


def _refs(values):
    return tuple(sorted(set(values), key=lambda item: (item.source_type, item.reference_id)))
