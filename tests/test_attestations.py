"""Verify attributable records survive collection without granting response authority."""

import json
import unittest
from dataclasses import replace

from soc_demo.attestations import (
    AttestationResponse,
    AuditRecordRef,
    RecordedAttestation,
    load_recorded_attestation,
)
from soc_demo.domain import SchemaError, to_dict
from soc_demo.human_task_service import HumanTaskService
from test_human_tasks import at, example
from test_workflow import TIMESTAMP


def attestation(subject):
    return RecordedAttestation(
        record=AuditRecordRef("bank-itsm", "FRAUD-1042/signoff-1", "3"),
        subject=subject, signer_id="supplier-finance-contact",
        authority_scope="supplier-42/payment-instructions",
        claim="business_instruction_authorized", response=AttestationResponse.CONFIRMED,
        statement="The supplier authorizes the payment instruction and its recorded terms.",
        signed_at=at(6000), recorded_at=at(6100), observed_at=at(6500),
        supporting_records=(AuditRecordRef("bank-itsm", "FRAUD-1042/email-1", "1"),),
    )


class RecordedAttestationTest(unittest.TestCase):
    def test_collected_signoff_preserves_signer_record_subject_and_source_times(self):
        _, request, script = example()
        record = attestation(request.subject)
        observation = {"attestation": json.loads(json.dumps(to_dict(record)))}
        service = HumanTaskService("run", TIMESTAMP, (replace(
            script, observation=observation,
        ),))
        receipt = service.submit(request)
        result = service.collect(receipt.task_id, at(10_500))
        collected = load_recorded_attestation(result.evidence_event.payload
                                            ["observation"]["attestation"])
        self.assertEqual(collected, record)
        self.assertNotEqual(collected.signer_id, result.worker_id)
        self.assertEqual(collected.subject, result.request.subject)
        self.assertNotEqual(collected.observed_at, result.evidence_event.occurred_at)

    def test_rejects_missing_accountability_and_ambiguous_record_shapes(self):
        _, request, _ = example()
        value = to_dict(attestation(request.subject))
        changes = (
            {"record": "call completed"}, {"signer_id": ""}, {"authority_scope": None},
            {"record": {"source_namespace": "bank-itsm", "record_id": "FRAUD-1042"}},
            {"subject": {"record_id": "instruction", "content_hash": "0" * 64}},
            {"response": "verified"}, {"authenticated": True}, {"schema_version": "future"},
            {"supporting_records": "attached-email"},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(SchemaError):
                load_recorded_attestation({**value, **change})
        missing_record = {key: item for key, item in value.items() if key != "record"}
        with self.assertRaises(SchemaError):
            load_recorded_attestation(missing_record)

    def test_source_chronology_retains_denials_and_withdrawals_without_invented_expiry(self):
        _, request, _ = example()
        record = attestation(request.subject)
        denied = replace(record, response=AttestationResponse.DENIED,
                         statement="The supplier did not authorize the destination account.")
        withdrawn = replace(record, withdrawn_at=at(6400))
        withdrawn_before_recording = replace(record, withdrawn_at=at(6050))
        historical = replace(record, observed_at=at(86_400_000))
        for value in (denied, withdrawn, withdrawn_before_recording, historical):
            with self.subTest(response=value.response, withdrawn=value.withdrawn_at):
                self.assertEqual(load_recorded_attestation(to_dict(value)), value)
        for change in (
            {"recorded_at": at(5999)}, {"observed_at": at(6099)},
            {"withdrawn_at": at(5999)}, {"withdrawn_at": at(6501)},
            {"signed_at": "2026-09-22T12:00:00"},
        ):
            with self.subTest(change=change), self.assertRaises(SchemaError):
                replace(record, **change)


if __name__ == "__main__":
    unittest.main()
