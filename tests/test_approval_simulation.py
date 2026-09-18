"""Verify timed A3 decisions without releasing blocked action candidates."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal

from soc_demo.approval_routing import OwnerIdentityBinding
from soc_demo.approval_simulation import (
    ApprovalResponseScript,
    simulate_pending_approvals,
)
from soc_demo.approvals import ApprovalError, check_role_approvals
from soc_demo.domain import ActionGateOutcome, ReviewOutcome
from soc_demo.human_tasks import (
    HumanLaborRate,
    HumanTaskPhase,
    HumanTaskPhaseKind,
    HumanTaskStatus,
)
from test_approval_routing import TIME, pending_gate, role_policy


def at(milliseconds):
    return (datetime.fromisoformat(TIME) + timedelta(milliseconds=milliseconds)).isoformat()


def scripts():
    return (
        ApprovalResponseScript(
            "lead-script", "1", "lead-approval", "lead-1", 0, 10_000,
            (HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 1000),
             HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 2000)),
            HumanLaborRate("incident_lead_tier_3", "208000", "2080"),
            ReviewOutcome.APPROVED, 60_000, "Approved the bounded request.",
        ),
        ApprovalResponseScript(
            "owner-script", "1", "owner-approval", "owner-1", 500, 10_000,
            (HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 2000),
             HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 1000)),
            HumanLaborRate("service_owner", "104000", "2080"),
            ReviewOutcome.APPROVED, 60_000, "Approved the mailbox change.",
        ),
    )


def binding():
    return OwnerIdentityBinding("mailbox-owner-1", "owner-1", "directory-owner-binding-1")


class ApprovalSimulationTest(unittest.TestCase):
    def test_releases_only_completed_decisions_and_accounts_for_each_role(self):
        gate = pending_gate()
        policy = role_policy()
        before_owner_request = simulate_pending_approvals(
            "run-1", gate, policy, (binding(),), scripts(), at(250),
        )
        self.assertEqual(len(before_owner_request.receipts), 1)
        self.assertEqual(before_owner_request.in_flight_requirement_ids,
                         ("lead-approval", "owner-approval"))
        early = simulate_pending_approvals(
            "run-1", gate, policy, (binding(),), scripts(), at(3200),
        )
        self.assertEqual(tuple(record.requirement_id for record in early.approval_records),
                         ("lead-approval",))
        self.assertEqual(early.in_flight_requirement_ids, ("owner-approval",))
        self.assertEqual(len(early.task_results), 1)
        self.assertEqual(early.task_results[0].completed_at, at(3000))

        final = simulate_pending_approvals(
            "run-1", gate, policy, (binding(),), scripts(), at(3500),
        )
        self.assertEqual(final.in_flight_requirement_ids, ())
        self.assertEqual(tuple(record.approver_id for record in final.approval_records),
                         ("lead-1", "owner-1"))
        self.assertEqual(final.approval_records[1].decided_at, at(3500))
        self.assertEqual(final.approval_records[1].expires_at, at(63_500))
        self.assertEqual(tuple(result.handling_ms for result in final.task_results),
                         (2000, 1000))
        self.assertEqual(
            [Decimal(result.labor_cost_usd) for result in final.task_results],
            [Decimal("208000") / Decimal("2080") * Decimal("2000") / Decimal("3600000"),
             Decimal("104000") / Decimal("2080") * Decimal("1000") / Decimal("3600000")],
        )
        self.assertEqual(
            [(span.kind, span.start_offset_ms, span.duration_ms)
             for result in final.task_results for span in result.stage_spans],
            [("human_task_queue", 0, 1000), ("human_task_handling", 1000, 2000),
             ("human_task_queue", 500, 2000), ("human_task_handling", 2500, 1000)],
        )
        self.assertTrue(check_role_approvals(
            policy, "run-1", gate.proposal, final.approval_records, at(3500),
        ).allowed)
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)

    def test_owner_identity_and_role_rates_must_match_before_scheduling(self):
        gate = pending_gate()
        policy = role_policy()
        lead, owner = scripts()
        variants = (
            ((lead, replace(owner, approver_id="lead-1")), "bound service owner"),
            ((replace(lead, approver_id="owner-1"), owner), "required role"),
            ((replace(lead, labor_rate=owner.labor_rate), owner), "labor rate role"),
        )
        for configured, reason in variants:
            with self.subTest(reason=reason), self.assertRaisesRegex(ApprovalError, reason):
                simulate_pending_approvals(
                    "run-1", gate, policy, (binding(),), configured, at(3500),
                )
        with self.assertRaisesRegex(ApprovalError, "decision must be"):
            replace(owner, decision="approved")

    def test_rejection_no_response_and_timeout_do_not_imply_approval(self):
        gate = pending_gate()
        policy = role_policy()
        lead, owner = scripts()
        for replacement, expected_status, expected_records, expected_handling in (
            (replace(owner, decision=ReviewOutcome.REJECTED, reason="Rejected the change."),
             HumanTaskStatus.COMPLETED, 2, 1000),
            (replace(owner, decision=None, valid_for_ms=None, reason=None),
             HumanTaskStatus.NO_RESPONSE, 1, 1000),
            (replace(owner, timeout_ms=2500), HumanTaskStatus.TIMED_OUT, 1, 500),
        ):
            with self.subTest(status=expected_status, decision=replacement.decision):
                result = simulate_pending_approvals(
                    "run-1", gate, policy, (binding(),), (lead, replacement), at(3500),
                )
                self.assertEqual(result.task_results[1].status, expected_status)
                self.assertEqual(result.task_results[1].handling_ms, expected_handling)
                self.assertEqual(len(result.approval_records), expected_records)
                self.assertFalse(check_role_approvals(
                    policy, "run-1", gate.proposal, result.approval_records, at(3500),
                ).allowed)
                self.assertGreater(Decimal(result.task_results[1].labor_cost_usd), 0)


if __name__ == "__main__":
    unittest.main()
