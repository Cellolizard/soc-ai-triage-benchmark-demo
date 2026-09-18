"""Verify scoped sign-offs, contradictory evidence, and instruction coverage."""

import unittest
from dataclasses import replace
from datetime import datetime

from soc_demo.attestations import AttestationResponse, AuditRecordRef, RecordedAttestation
from soc_demo.domain import Event, SchemaError, to_dict
from soc_demo.human_tasks import subject_from_event
from soc_demo.instruction_verification import (
    InstructionAuthorityScope, InstructionVerificationPolicy, assess_instruction_verification,
)
from test_human_tasks import at


def verification_policy():
    scope = InstructionAuthorityScope(
        "supplier-payments", "synthetic", "supplier-42", "payment_instruction_sent",
        ("beneficiary", "amount", "currency"), ("supplier-finance",),
        AuditRecordRef("supplier-records", "supplier-42/mandate", "1"), at(-1000),
    )
    return InstructionVerificationPolicy("1", ("bank-itsm",), (scope,), ("fraud-reviewer",))


def instruction(name="instruction", milliseconds=0):
    return Event(name, "synthetic", "payment_instruction_sent", at(milliseconds), {
        "relationship_id": "supplier-42", "beneficiary": "account-1",
        "amount": "1000", "currency": "USD",
    })


def signoff(event, response=AttestationResponse.CONFIRMED, *, record_id="record-1"):
    return RecordedAttestation(
        AuditRecordRef("bank-itsm", record_id, "1"), subject_from_event(event),
        "supplier-finance", "supplier-payments", "business_instruction_authorized",
        response, "The signer's recorded response concerns authorization of the exact terms.",
        at(200), at(210), at(250),
    )


def collected(record, event_id="collected", milliseconds=300):
    return Event(event_id, "bank-itsm", "recorded_attestation", at(milliseconds),
                 {"attestation": to_dict(record)})


def scope_review(instructions, milliseconds=400):
    return Event("scope", "bank-itsm", "instruction_scope_reviewed", at(milliseconds), {
        "record": to_dict(AuditRecordRef("bank-itsm", "reviewed-instructions", "1")),
        "reviewer_id": "fraud-reviewer", "reviewed_at": at(milliseconds),
        "instruction_subjects": [to_dict(subject_from_event(event)) for event in instructions],
    })


def assess(events, policy=None, milliseconds=1000):
    return assess_instruction_verification(
        tuple(events), datetime.fromisoformat(at(milliseconds)), policy or verification_policy(),
    )


class InstructionVerificationTest(unittest.TestCase):
    def test_recorded_responses_require_reviewed_scope_for_case_confirmation(self):
        event = instruction()
        for response, expected in ((AttestationResponse.CONFIRMED, "verified"),
                                   (AttestationResponse.DENIED, "failed")):
            observation = collected(signoff(event, response))
            scoped = assess((event, observation, scope_review((event,))))
            self.assertEqual(scoped.value, expected)
            self.assertEqual(scoped.findings[0].value, expected)
            self.assertFalse(scoped.unresolved)
            unscoped = assess((event, observation))
            self.assertEqual(unscoped.value, "failed" if expected == "failed" else "unknown")
            self.assertTrue(unscoped.unresolved)
        self.assertEqual(assess(()).value, "unknown")
        self.assertEqual(assess((scope_review(()),)).value, "unknown")

    def test_acceptance_binds_source_authority_terms_and_available_record_times(self):
        event = instruction()
        record = signoff(event)
        observation = collected(record)
        policy = verification_policy()
        variants = (
            ((event, collected(replace(record, signer_id="soc-collector"))), policy),
            ((event, collected(replace(record, authority_scope="other-relationship"))), policy),
            ((event, collected(replace(record, claim="authored_email"))), policy),
            ((event, replace(observation, source_namespace="message-source")), policy),
            ((event, collected(replace(record, record=replace(record.record,
                                                            source_namespace="unapproved")))), policy),
            ((event, collected(replace(record, signed_at=at(-1)))), policy),
            ((event, collected(replace(record, observed_at=at(301)))), policy),
            ((event, replace(observation, occurred_at=at(1001))), policy),
            ((replace(event, payload={**event.payload, "beneficiary": "changed"}), observation), policy),
            ((replace(event, source_namespace="other"), observation), policy),
            ((replace(event, payload={**event.payload, "amount": ""}), observation), policy),
            ((event, observation), replace(policy, scopes=(replace(policy.scopes[0],
                                                                  valid_until=at(1000)),))),
            ((event, observation), replace(policy, scopes=(replace(policy.scopes[0],
                                                                  valid_from=at(201)),))),
        )
        for events, configured in variants:
            with self.subTest(events=events, configured=configured.reference):
                result = assess(events, configured)
                self.assertEqual(result.findings[0].value, "unknown")
        result = assess_instruction_verification(
            (event, observation), datetime.fromisoformat(at(1000)), None,
        )
        self.assertEqual(result.findings[0].value, "unknown")
        self.assertNotEqual(policy.reference, replace(policy, record_sources=("other",)).reference)
        with self.assertRaises(SchemaError):
            replace(policy, scopes=(policy.scopes[0], policy.scopes[0]))

    def test_conflicts_withdrawals_and_collection_failures_do_not_become_denials(self):
        event = instruction()
        record = signoff(event)
        base = (event, collected(record), scope_review((event,)))
        for other in (
            signoff(event, AttestationResponse.DENIED, record_id="record-2"),
            replace(record, withdrawn_at=at(240), record=replace(record.record, version="2")),
            signoff(event, AttestationResponse.UNRESOLVED, record_id="record-2"),
            replace(record, response=AttestationResponse.DENIED),
            replace(record, subject=subject_from_event(instruction("other-instruction"))),
            replace(record, withdrawn_at=at(240), signer_id="corrected-signer",
                    record=replace(record.record, version="2")),
        ):
            with self.subTest(other=other):
                result = assess((*base, collected(other, "other")))
                self.assertEqual(result.value, "unknown")
        refreshed = collected(replace(record, observed_at=at(290)), "refreshed")
        self.assertEqual(assess((*base, refreshed)).value, "verified")
        failed_task = Event("task", "human-task-simulator", "human_evidence_collected", at(300), {
            "task_type": "verify_payment_instruction", "subject": to_dict(record.subject),
            "observation": {"claim": "call_failed"},
        })
        self.assertEqual(assess((event, failed_task)).findings[0].value, "unknown")
        wrapped = replace(failed_task, payload={**failed_task.payload,
                          "observation": {"attestation": to_dict(record)}})
        self.assertEqual(assess((event, wrapped, scope_review((event,)))).value, "verified")
        wrong_envelope = replace(wrapped, payload={**wrapped.payload, "subject": {}})
        self.assertEqual(assess((event, wrong_envelope)).findings[0].value, "unknown")

    def test_mixed_cases_retain_unresolved_instructions_and_changed_scope(self):
        first, second = instruction(), instruction("second", 100)
        denied = collected(signoff(first, AttestationResponse.DENIED))
        result = assess((first, second, denied, scope_review((first,))))
        self.assertEqual(result.value, "failed")
        self.assertEqual([item.value for item in result.findings], ["failed", "unknown"])
        self.assertTrue(result.unresolved)
        self.assertFalse(result.scope_complete)
        confirmed = collected(signoff(second, record_id="record-2"), "second-signoff")
        result = assess((first, second, denied, confirmed, scope_review((first, second))))
        self.assertEqual(result.value, "failed")
        self.assertFalse(result.unresolved)
        bad_review = replace(scope_review((first, second)), payload={
            **scope_review((first, second)).payload, "reviewer_id": "unassigned",
        })
        self.assertFalse(assess((first, second, denied, confirmed, bad_review)).scope_complete)
        review = scope_review((first, second))
        conflicting = replace(review, event_id="conflicting-review", payload={
            **review.payload, "instruction_subjects": [to_dict(subject_from_event(first))],
        })
        self.assertFalse(assess((first, second, review, conflicting)).scope_complete)


if __name__ == "__main__":
    unittest.main()
