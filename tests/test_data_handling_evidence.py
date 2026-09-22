"""Verify bounded findings from scoped data activity and authorization records."""

import unittest
from dataclasses import replace

from soc_demo.api_contracts import PolicyContext
from soc_demo.domain import Alert, Case, CaseStatus, EnrichmentAttempt, EvidenceStatus, Event, ScenarioFamily, Severity
from soc_demo.data_handling_evidence import assess_data_handling


NOW = "2026-11-01T10:10:00+00:00"
SCOPE = {"principal_id": "user-042", "dataset": "projects/bank/datasets/restricted",
         "bucket": "gs://staging", "change_id": "CHG-042", "file_hash": "a" * 64,
         "device_id": "device-042", "attempt_id": "upload-042", "destination": "https://upload.example"}


def attempt(operation, response, provider="Google Cloud", target=None):
    return EnrichmentAttempt(operation, operation, provider, operation, target or "user-042",
                             NOW, NOW, EvidenceStatus.AVAILABLE, 1, 5, response=response)


class DataHandlingEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.case = Case("case-data", CaseStatus.OPEN, NOW,
                         (Alert("alert-data", "synthetic", "Google SecOps", "data_activity",
                                Severity.HIGH, NOW, ("scope",), ()),),
                         (Event("scope", "synthetic", "data_investigation_scope", NOW, SCOPE),), ())
        self.records = [
            attempt("user_lookup", {"principal_id": "user-042", "identity_id": "identity-042"},
                    "Frontier Identity Directory"),
            attempt("data_profile_lookup", {"resource_name": SCOPE["dataset"],
                    "classification": "restricted", "record_id": "profile-1"},
                    "Google Sensitive Data Protection", SCOPE["dataset"]),
            attempt("audit_log_lookup", {"principal_id": "user-042", "entries": [
                {"record_id": "query-1", "principal_id": "user-042", "dataset": SCOPE["dataset"],
                 "action": "query", "outcome": "success", "occurred_at": NOW},
                {"record_id": "export-1", "principal_id": "user-042", "dataset": SCOPE["dataset"],
                 "destination": SCOPE["bucket"], "action": "object_create", "outcome": "success",
                 "occurred_at": NOW, "job_id": "query-1", "logging": "DATA_WRITE"}],
                "external_transfer_coverage": "unverified"}),
            attempt("change_record_lookup", {"record_id": "CHG-042", "record_version": "1",
                    "signer_identity": "owner-042", "principal_id": "user-042",
                    "dataset": SCOPE["dataset"], "approved_actions": ["query"],
                    "export_authorization": "unclear", "window_start": "2026-11-01T09:00:00+00:00",
                    "window_end": "2026-11-01T11:00:00+00:00"}, "ServiceNow", "CHG-042"),
        ]

    def assess(self, family=ScenarioFamily.INSIDER_RISK):
        return assess_data_handling(PolicyContext(self.case,
            {str(i): value for i, value in enumerate(self.records)}, logical_time=NOW), family)

    def test_internal_export_and_query_approval_do_not_establish_external_transfer_or_motive(self):
        findings = self.assess()
        self.assertEqual(findings["activity_sequence"][0], "query_export_internal")
        self.assertEqual(findings["authorization_scope"][0], "unclear")
        self.assertEqual(findings["transfer_outcome"][0], "unknown")
        self.assertEqual(findings["incident_assessment"][0], "suspicious_unresolved")
        self.assertEqual(findings["containment_eligibility"][0], "hold_for_review")

    def test_unrelated_or_unsigned_change_does_not_authorize_export(self):
        for update in ({"principal_id": "someone-else"}, {"signer_identity": ""},
                       {"window_end": "2026-11-01T08:00:00+00:00"}):
            with self.subTest(update=update):
                original = self.records[-1]
                self.records[-1] = replace(original, response={**original.response, **update})
                self.assertEqual(self.assess()["authorization_scope"][0], "unclear")
                self.records[-1] = original

    def test_unlinked_or_unlogged_object_write_cannot_establish_export_sequence(self):
        original = self.records[2]
        for update in ({"job_id": "other-query"}, {"logging": "unverified"},
                       {"destination": "gs://other"}):
            response = dict(original.response)
            response["entries"] = [response["entries"][0], {**response["entries"][1], **update}]
            self.records[2] = replace(original, response=response)
            self.assertEqual(self.assess()["activity_sequence"][0], "partial_sequence")

    def test_dlp_block_requires_matching_attempt_and_enforced_policy_scope(self):
        response = {**SCOPE, "record_id": "dlp-1", "outcome": "blocked", "policy_action": "block",
                    "user_in_scope": True, "device_in_scope": True, "onboarded": True,
                    "os": "Windows 11", "browser": "Edge", "destination_restricted": True,
                    "destination": "https://upload.example", "occurred_at": NOW,
                    "control_event_id": "block-042", "policy_id": "policy-042",
                    "policy_version": "1", "override_used": False}
        original = attempt("dlp_activity_lookup", response, "Microsoft Purview Endpoint DLP", "upload-042")
        self.records.append(original)
        self.assertEqual(self.assess(ScenarioFamily.DLP_EXFILTRATION)["transfer_outcome"][0], "blocked")
        for update in ({"policy_action": "audit"}, {"device_in_scope": False},
                       {"attempt_id": "other"}, {"outcome": "attempted"},
                       {"override_used": True}, {"control_event_id": ""},
                       {"destination": "https://other.example"}):
            self.records[-1] = replace(original, response={**response, **update})
            self.assertEqual(self.assess(ScenarioFamily.DLP_EXFILTRATION)["transfer_outcome"][0], "unknown")

    def test_missing_core_evidence_does_not_produce_an_incident_finding(self):
        self.records = []
        self.assertEqual(self.assess()["incident_assessment"][0], "insufficient_evidence")

    def test_staging_approval_does_not_authorize_external_dlp_upload(self):
        original = self.records[-1]
        self.records[-1] = replace(original, response={**original.response,
            "approved_actions": ["query", "export"], "export_authorization": "approved",
            "destination": SCOPE["bucket"]})
        self.assertEqual(self.assess()["authorization_scope"][0], "covered")
        self.assertEqual(self.assess(ScenarioFamily.DLP_EXFILTRATION)["authorization_scope"][0], "unclear")

    def test_missing_stale_or_conflicting_profile_remains_unknown(self):
        original = self.records[1]
        for status in (EvidenceStatus.MISSING, EvidenceStatus.STALE):
            self.records[1] = replace(original, evidence_status=status)
            self.assertEqual(self.assess()["data_scope"][0], "unknown")
        self.records[1] = original
        self.records.append(replace(original, attempt_id="conflict", response={
            **original.response, "classification": "public"}))
        self.assertEqual(self.assess()["data_scope"][0], "unknown")
