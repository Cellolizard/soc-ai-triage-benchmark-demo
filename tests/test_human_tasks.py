"""Verify delayed evidence release, bounded work, and reproducible labor cost."""

import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import ROUND_DOWN, Decimal, localcontext

from soc_demo.domain import Event, to_dict
from soc_demo.human_task_service import HumanTaskService
from soc_demo.human_tasks import (
    HumanLaborRate,
    HumanTaskError,
    HumanTaskPhase,
    HumanTaskPhaseKind,
    HumanTaskRequest,
    HumanTaskScript,
    HumanTaskStatus,
    subject_from_event,
)
from test_workflow import TIMESTAMP


def at(milliseconds):
    return (datetime.fromisoformat(TIMESTAMP) + timedelta(milliseconds=milliseconds)).isoformat()


def example():
    instruction = Event("instruction", "treasury", "payment_instruction", TIMESTAMP, {
        "payment_id": "P", "beneficiary": "B", "amount": "1000", "currency": "USD",
    })
    subject = subject_from_event(instruction)
    request = HumanTaskRequest(
        "request", "run", "verify_payment_instruction", subject, "soc-investigator", at(500),
        20_000, "Obtain independent confirmation of the bound instruction.",
    )
    script = HumanTaskScript(
        "response-script", "1", request.task_type, subject, "fraud-operator",
        HumanLaborRate("fraud_operations", "120000", "2000"), (
            HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 1000),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 2000),
            HumanTaskPhase(HumanTaskPhaseKind.EXTERNAL_WAIT, 3000),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 4000),
        ), HumanTaskStatus.COMPLETED, {
            "contact_result": {"contact_id": "contact-1", "statement": "did_not_authorize"},
        },
    )
    return instruction, request, script


class HumanTaskServiceTest(unittest.TestCase):
    def test_receipt_hides_response_and_collection_waits_for_follow_up_work(self):
        _, request, script = example()
        service = HumanTaskService("run", TIMESTAMP, (script,))
        receipt = service.submit(request)
        self.assertEqual(set(to_dict(receipt)), {"task_id", "request", "deadline_at"})
        self.assertEqual(receipt.deadline_at, at(20_500))
        encoded = json.dumps(to_dict(receipt))
        self.assertNotIn("did_not_authorize", encoded)
        self.assertNotIn("response-script", encoded)
        for cutoff in (500, 1500, 3500, 6500, 10_499):
            with self.subTest(cutoff=cutoff):
                self.assertIsNone(service.collect(receipt.task_id, at(cutoff)))
        result = service.collect(receipt.task_id, at(10_500))
        self.assertEqual(result.status, HumanTaskStatus.COMPLETED)
        self.assertEqual(result.completed_at, at(10_500))
        self.assertEqual(result.evidence_event.occurred_at, result.completed_at)
        self.assertEqual(result.evidence_event.payload["subject"], to_dict(request.subject))
        self.assertEqual(result.evidence_event.payload["observation"], script.observation)
        self.assertEqual([(span.start_offset_ms, span.duration_ms) for span in result.stage_spans],
                         [(500, 1000), (1500, 2000), (3500, 3000), (6500, 4000)])
        self.assertEqual(result.handling_ms, 6000)
        self.assertEqual(Decimal(result.labor_cost_usd), Decimal("0.1"))
        self.assertEqual(service.collect(receipt.task_id, at(30_000)), result)
        self.assertIsNone(service.collect(receipt.task_id, at(6500)))

    def test_request_identity_subject_binding_and_copies_prevent_reuse_or_mutation(self):
        instruction, request, script = example()
        service = HumanTaskService("run", TIMESTAMP, (script,))
        receipt = service.submit(request)
        script.observation["contact_result"]["statement"] = "altered"
        self.assertEqual(service.submit(request), receipt)
        first = service.collect(receipt.task_id, at(10_500))
        first.evidence_event.payload["observation"]["contact_result"]["statement"] = "altered"
        self.assertEqual(service.collect(receipt.task_id, at(10_500)).evidence_event.payload
                         ["observation"]["contact_result"]["statement"], "did_not_authorize")
        changed_subject = subject_from_event(replace(instruction, payload={
            **instruction.payload, "beneficiary": "different-beneficiary",
        }))
        for change in (
            {"requested_at": at(600)}, {"timeout_ms": 10_000}, {"subject": changed_subject},
            {"reason": "Different requested work."}, {"requester_id": "different-person"},
        ):
            with self.subTest(change=change), self.assertRaisesRegex(HumanTaskError, "reused"):
                service.submit(replace(request, **change))
        with self.assertRaisesRegex(HumanTaskError, "no script matches"):
            service.submit(replace(request, request_id="changed-content", subject=changed_subject))
        with self.assertRaisesRegex(HumanTaskError, "different run"):
            service.submit(replace(request, run_id="another-run"))
        with self.assertRaisesRegex(HumanTaskError, "unknown"):
            HumanTaskService("other", TIMESTAMP, (script,)).collect(receipt.task_id, at(20_000))
        second = service.submit(replace(request, request_id="second", requested_at=at(11_000)))
        self.assertNotEqual(second.task_id, receipt.task_id)
        self.assertIsNone(service.collect(second.task_id, at(20_999)))
        self.assertEqual(service.collect(second.task_id, at(21_000)).labor_cost_usd,
                         first.labor_cost_usd)
        for changed in (
            replace(instruction, source_namespace="other"),
            replace(instruction, event_id="other"),
        ):
            self.assertNotEqual(subject_from_event(changed), request.subject)

    def test_deadline_truncates_labor_without_releasing_partial_or_late_evidence(self):
        _, request, script = example()
        for timeout, handling, cost in (
            (0, 0, "0"), (500, 0, "0"), (2000, 1000, "0.01666666666666666666666666667"),
            (5000, 2000, "0.03333333333333333333333333333"),
            (9000, 5000, "0.08333333333333333333333333333"),
        ):
            with self.subTest(timeout=timeout):
                service = HumanTaskService("run", TIMESTAMP, (script,))
                receipt = service.submit(replace(request, timeout_ms=timeout))
                result = service.collect(receipt.task_id, at(500 + timeout))
                self.assertEqual(result.status, HumanTaskStatus.TIMED_OUT)
                self.assertEqual(result.error_code, "timeout")
                self.assertEqual(result.handling_ms, handling)
                self.assertEqual(Decimal(result.labor_cost_usd), Decimal(cost))
                self.assertEqual(sum(span.duration_ms for span in result.stage_spans), timeout)
                self.assertIsNone(result.evidence_event)
                self.assertEqual(result, service.collect(receipt.task_id, at(100_000)))
        service = HumanTaskService("run", TIMESTAMP, (script,))
        receipt = service.submit(replace(request, timeout_ms=10_000))
        self.assertEqual(service.collect(receipt.task_id, at(10_500)).status,
                         HumanTaskStatus.COMPLETED)
        for outcome in (HumanTaskStatus.NO_RESPONSE, HumanTaskStatus.FAILED):
            service = HumanTaskService("run", TIMESTAMP, (replace(
                script, outcome=outcome, observation=None,
                error_code="contact_unavailable" if outcome is HumanTaskStatus.FAILED else None,
            ),))
            receipt = service.submit(request)
            result = service.collect(receipt.task_id, at(10_500))
            self.assertEqual(result.status, outcome)
            self.assertIsNone(result.evidence_event)
            self.assertEqual(Decimal(result.labor_cost_usd), Decimal("0.1"))

    def test_costs_are_explicit_reproducible_and_not_guessed_for_unknown_roles(self):
        _, request, script = example()
        expected = script.labor_rate.cost_for(1)
        with localcontext() as context:
            context.prec = 4
            context.rounding = ROUND_DOWN
            self.assertEqual(script.labor_rate.cost_for(1), expected)
        unknown = replace(script, labor_rate=HumanLaborRate("fraud_operations", None, None))
        service = HumanTaskService("run", TIMESTAMP, (unknown,))
        receipt = service.submit(request)
        result = service.collect(receipt.task_id, at(10_500))
        self.assertIsNone(result.labor_cost_usd)
        self.assertEqual(result.unknown_charge_count, 1)
        queued = service.submit(replace(request, request_id="queue-timeout", timeout_ms=500))
        result = service.collect(queued.task_id, at(1000))
        self.assertEqual(result.labor_cost_usd, "0")
        self.assertEqual(result.unknown_charge_count, 0)
        for observation in ({"nested": {1: "invalid"}}, {"value": float("nan")}):
            with self.subTest(observation=observation), self.assertRaises(HumanTaskError):
                replace(script, observation=observation)
        with self.assertRaises(HumanTaskError):
            replace(script, outcome=HumanTaskStatus.NO_RESPONSE)
        with self.assertRaises(HumanTaskError):
            HumanTaskService("run", TIMESTAMP, (script, replace(script, version="2")))
        with self.assertRaises(HumanTaskError):
            replace(request, requested_at="2026-09-16T12:00:00.000001+00:00")


if __name__ == "__main__":
    unittest.main()
