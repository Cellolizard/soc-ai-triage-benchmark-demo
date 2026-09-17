"""Describe attributable sign-offs preserved in a system of record."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .domain import SchemaError, _parse_timestamp, _require_id, _require_text
from .human_tasks import HumanTaskError, HumanTaskSubject


ATTESTATION_SCHEMA_VERSION = "recorded-attestation-v1"


class AttestationResponse(str, Enum):
    """Describe the signer's statement, not the SOC's assessment or action authority."""

    CONFIRMED = "confirmed"
    DENIED = "denied"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class AuditRecordRef:
    """Identify an exact record revision in a named source system."""

    source_namespace: str
    record_id: str
    version: str

    def __post_init__(self) -> None:
        _require_id(self.source_namespace, "source_namespace")
        _require_id(self.record_id, "record_id")
        _require_id(self.version, "version")


@dataclass(frozen=True, slots=True)
class RecordedAttestation:
    """Preserve a scoped statement and its audit trail.

    The source record attributes the statement to the signer. Source trust and
    signer authority are policy checks, not guarantees of this schema. A record
    can be collected without a human task and is not required for every finding.
    """

    record: AuditRecordRef
    subject: HumanTaskSubject
    signer_id: str
    authority_scope: str
    claim: str
    response: AttestationResponse
    statement: str
    signed_at: str
    recorded_at: str
    observed_at: str
    supporting_records: tuple[AuditRecordRef, ...] = ()
    withdrawn_at: str | None = None
    schema_version: str = ATTESTATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ATTESTATION_SCHEMA_VERSION:
            raise SchemaError("unsupported attestation schema version")
        if not isinstance(self.record, AuditRecordRef):
            raise SchemaError("record must be an AuditRecordRef value")
        if not isinstance(self.subject, HumanTaskSubject):
            raise SchemaError("subject must be a HumanTaskSubject value")
        for name in ("signer_id", "authority_scope", "claim"):
            _require_id(getattr(self, name), name)
        if not isinstance(self.response, AttestationResponse):
            raise SchemaError("response must be an AttestationResponse value")
        _require_text(self.statement, "statement")
        signed = _parse_timestamp(self.signed_at, "signed_at")
        recorded = _parse_timestamp(self.recorded_at, "recorded_at")
        observed = _parse_timestamp(self.observed_at, "observed_at")
        if not signed <= recorded <= observed:
            raise SchemaError("attestation times must follow signing, recording, and observation")
        if self.withdrawn_at is not None:
            withdrawn = _parse_timestamp(self.withdrawn_at, "withdrawn_at")
            if not signed <= withdrawn <= observed:
                raise SchemaError("withdrawal must fall between signing and observation")
        try:
            supporting = tuple(self.supporting_records)
        except TypeError as error:
            raise SchemaError("supporting_records must contain AuditRecordRef values") from error
        if any(not isinstance(item, AuditRecordRef) for item in supporting):
            raise SchemaError("supporting_records must contain AuditRecordRef values")
        if len(set(supporting)) != len(supporting) or self.record in supporting:
            raise SchemaError("supporting records must be distinct from each other and the sign-off")
        object.__setattr__(self, "supporting_records", supporting)


def load_recorded_attestation(value: Mapping[str, Any]) -> RecordedAttestation:
    """Parse a collected record without accepting it as verification or approval."""
    required = {
        "record", "subject", "signer_id", "authority_scope", "claim", "response",
        "statement", "signed_at", "recorded_at", "observed_at", "schema_version",
    }
    _fields(value, required, {"supporting_records", "withdrawn_at"})
    supporting = value.get("supporting_records", ())
    if not isinstance(supporting, (list, tuple)):
        raise SchemaError("supporting_records must be an array")
    _fields(value["subject"], {"source_namespace", "record_id", "content_hash"})
    try:
        subject = HumanTaskSubject(**value["subject"])
        response = AttestationResponse(value["response"])
    except (HumanTaskError, ValueError, TypeError) as error:
        raise SchemaError("invalid attestation subject or response") from error
    return RecordedAttestation(
        record=_record_ref(value["record"]), subject=subject,
        signer_id=value["signer_id"], authority_scope=value["authority_scope"],
        claim=value["claim"], response=response, statement=value["statement"],
        signed_at=value["signed_at"], recorded_at=value["recorded_at"],
        observed_at=value["observed_at"],
        supporting_records=tuple(_record_ref(item) for item in supporting),
        withdrawn_at=value.get("withdrawn_at"), schema_version=value["schema_version"],
    )


def _record_ref(value: Mapping[str, Any]) -> AuditRecordRef:
    _fields(value, {"source_namespace", "record_id", "version"})
    return AuditRecordRef(**value)


def _fields(value, required, optional=frozenset()):
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise SchemaError("attestation fields must be an object with string keys")
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing or unknown:
        raise SchemaError(
            f"invalid attestation fields: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
