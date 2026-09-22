"""Correlate normalized source records without inferring employee intent."""

from collections.abc import Mapping
from typing import Any
from datetime import datetime

from .api_contracts import PolicyContext
from .domain import Case, EvidenceRef, EvidenceStatus, ScenarioFamily
from .errors import WorkflowError


Finding = tuple[str, tuple[EvidenceRef, ...]]


def investigation_scope(case: Case) -> Mapping[str, Any]:
    """Return one explicit investigation scope, or no scope if it is ambiguous."""
    events = [event for event in case.events if event.event_type == "data_investigation_scope"]
    return events[0].payload if len(events) == 1 else {}


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def assess_data_handling(
    context: PolicyContext, family: ScenarioFamily,
) -> dict[str, Finding]:
    """Return findings and citations from exact, available source records.

    Source adapters return normalized records. These are not vendor response
    schemas. Equal-time conflicts and unavailable records remain unresolved.
    """
    if family not in (ScenarioFamily.INSIDER_RISK, ScenarioFamily.DLP_EXFILTRATION):
        raise WorkflowError("unsupported data-handling family")
    scope = investigation_scope(context.case)
    now = _time(context.logical_time)

    def source(provider, operation, target):
        matches = [item for item in context.evidence_by_step.values()
                   if (item.provider, item.operation, item.target) == (provider, operation, target)
                   and _time(item.observed_at) <= now]
        latest = max((_time(item.observed_at) for item in matches), default=None)
        selected = [item for item in matches if _time(item.observed_at) == latest]
        refs = tuple(EvidenceRef("enrichment", item.attempt_id) for item in selected)
        if (not selected or any(item.evidence_status is not EvidenceStatus.AVAILABLE
                                for item in selected)
                or any(item.response != selected[0].response for item in selected)
                or not isinstance(selected[0].response, Mapping)):
            return {}, refs
        return selected[0].response, refs

    principal = scope.get("principal_id")
    dataset = scope.get("dataset")
    identity, identity_refs = source("Frontier Identity Directory", "user_lookup", principal)
    profile, profile_refs = source("Google Sensitive Data Protection", "data_profile_lookup", dataset)
    audit, audit_refs = source("Google Cloud", "audit_log_lookup", principal)
    change, change_refs = source("ServiceNow", "change_record_lookup", scope.get("change_id"))
    identity_value = "matched" if (principal and identity.get("principal_id") == principal
                                   and identity.get("identity_id")) else "ambiguous"
    data_value = "unknown"
    if dataset and profile.get("resource_name") == dataset and profile.get("record_id"):
        classification = profile.get("classification")
        if classification == "restricted":
            data_value = "restricted_data"
        elif classification in {"public", "internal"}:
            data_value = "other_data"
    entries = audit.get("entries", []) if audit.get("principal_id") == principal else []
    entries = [row for row in entries if isinstance(row, Mapping) and row.get("record_id")
               and row.get("principal_id") == principal and row.get("dataset") == dataset
               and row.get("outcome") == "success" and _valid_time(row.get("occurred_at"), now)]
    queries = [row for row in entries if row.get("action") == "query"]
    exports = [row for row in entries if row.get("action") == "object_create"
               and row.get("destination") == scope.get("bucket") and row.get("logging") == "DATA_WRITE"
               and any(row.get("job_id") == query.get("record_id")
                       and _time(query["occurred_at"]) <= _time(row["occurred_at"]) for query in queries)]
    sequence = "query_export_internal" if queries and exports else "partial_sequence" if entries else "unknown"
    insider = family is ScenarioFamily.INSIDER_RISK
    expected_destination = scope.get("bucket") if insider else scope.get("destination")
    required_actions = {"query", "export"} if insider else {"query", "export", "external_upload"}
    authorization = "unclear"
    if change.get("lookup_complete") is True and change.get("record_found") is False:
        authorization = "no_record"
    elif (change.get("record_id") == scope.get("change_id") and change.get("record_version")
          and change.get("signer_identity") and change.get("principal_id") == principal
          and change.get("dataset") == dataset and _window_covers(change, entries)):
        status = change.get("export_authorization")
        if status == "excluded":
            authorization = "not_covered"
        elif (status == "approved" and required_actions.issubset(change.get("approved_actions", []))
              and expected_destination and change.get("destination") == expected_destination):
            authorization = "covered"
    transfer = "unknown"
    transfer_refs = audit_refs
    lineage_value = "unknown"
    lineage_refs = ()
    if family is ScenarioFamily.DLP_EXFILTRATION:
        dlp, transfer_refs = source("Microsoft Purview Endpoint DLP", "dlp_activity_lookup", scope.get("attempt_id"))
        if (all(dlp.get(key) == scope.get(key) and scope.get(key)
                for key in ("principal_id", "device_id", "file_hash", "attempt_id", "destination"))
            and all(dlp.get(key) for key in ("record_id", "control_event_id", "policy_id", "policy_version"))
            and dlp.get("override_used") is False
            and _valid_time(dlp.get("occurred_at"), now)
            and dlp.get("outcome") == "blocked" and dlp.get("policy_action") == "block"
            and all(dlp.get(key) is True for key in ("onboarded", "user_in_scope", "device_in_scope", "destination_restricted"))
            and dlp.get("os") == "Windows 11" and dlp.get("browser") == "Edge"):
            transfer = "blocked"
        lineage, lineage_refs = source("Frontier File Registry", "file_lineage_lookup", scope.get("file_hash"))
        if (lineage.get("record_id") and all(lineage.get(key) == scope.get(key) and scope.get(key)
                for key in ("principal_id", "device_id", "file_hash", "dataset"))):
            lineage_value = "matched"
    all_refs = tuple(dict.fromkeys((*identity_refs, *profile_refs, *audit_refs,
                                   *change_refs, *transfer_refs, *lineage_refs)))
    assessment = "authorized_activity_supported" if authorization == "covered" else "suspicious_unresolved"
    if identity_value != "matched" or data_value == "unknown" or (not queries and transfer == "unknown"):
        assessment = "insufficient_evidence"
    eligibility = "no_restriction_supported" if authorization == "covered" else "hold_for_review"
    if family is ScenarioFamily.DLP_EXFILTRATION and transfer == "blocked" and lineage_value == "matched":
        eligibility = "no_restriction_supported"
    findings = {
        "identity_attribution": (identity_value, identity_refs), "data_scope": (data_value, profile_refs),
        "authorization_scope": (authorization, change_refs), "transfer_outcome": (transfer, transfer_refs),
        "incident_assessment": (assessment, all_refs), "containment_eligibility": (eligibility, all_refs),
    }
    findings["activity_sequence" if family is ScenarioFamily.INSIDER_RISK else "file_lineage"] = (
        (sequence, audit_refs) if family is ScenarioFamily.INSIDER_RISK else (lineage_value, lineage_refs))
    return findings


def _valid_time(value: object, now: datetime) -> bool:
    try:
        return isinstance(value, str) and _time(value) <= now
    except (TypeError, ValueError):
        return False


def _window_covers(change: Mapping, entries: list[Mapping]) -> bool:
    try:
        return bool(entries) and all(_time(change["window_start"]) <= _time(row["occurred_at"])
                                     <= _time(change["window_end"]) for row in entries)
    except (KeyError, TypeError, ValueError):
        return False
