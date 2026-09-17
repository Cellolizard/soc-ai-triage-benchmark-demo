"""Verify scoped authority, separation of duties, and approval replay boundaries."""

import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.actions import (
    ActionExecutionError,
    ActionExecutionService,
    EffectState,
    SimulatedActionResult,
    execution_input_from_triage,
)
from soc_demo.approvals import (
    ApprovalError,
    ApprovalPlan,
    ApprovalPrincipal,
    ApprovalRecord,
    ApprovalRequirement,
    ApprovalRole,
    AuthorityScope,
    RoleApprovalPolicy,
    RoleGrant,
    approval_binding_hash,
)
from soc_demo.domain import ActionAttemptStatus, ActionRisk, ReviewOutcome, to_dict
from soc_demo.experiment import ExperimentInput
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.sqlite_runs import SqliteRunStore
from test_actions import (
    AllowPolicy,
    DenyPolicy,
    RecordingSimulator,
    make_spec_for_actions,
    make_triage_input,
    make_workflow_result,
)
from test_workflow import TIMESTAMP, make_scenario, make_spec


def at(offset_ms):
    return (datetime.fromisoformat(TIMESTAMP) + timedelta(milliseconds=offset_ms)).isoformat()


def make_authority(inputs, roles=(ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER)):
    proposal = inputs.experiment_run.action_proposals[0]
    grants = tuple(RoleGrant(role, "payment-service") for role in roles)
    principals = (
        ApprovalPrincipal("requester", True, "person-requester", ()),
        *(ApprovalPrincipal(f"approver-{index}", True, f"person-{index}", (grant,))
          for index, grant in enumerate(grants)),
    )
    plan = ApprovalPlan(
        proposal.proposal_id, "requester",
        tuple(ApprovalRequirement(f"required-{index}", grant)
              for index, grant in enumerate(grants)),
        independent=True, distinct_approvers=True,
    )
    policy = RoleApprovalPolicy(
        "role-policy-test-v1", principals,
        (AuthorityScope("payment-service", ((proposal.action_name, proposal.target),)),),
        (plan,),
    )
    records = tuple(ApprovalRecord(
        f"approval-{index}", inputs.experiment_run.run_id, proposal.proposal_id,
        requirement.requirement_id, f"approver-{index}",
        approval_binding_hash(inputs.experiment_run.run_id, proposal, plan),
        ReviewOutcome.APPROVED, at(50), at(5000), "Approve the enumerated synthetic change.",
    ) for index, requirement in enumerate(plan.requirements))
    return policy, records


class RoleApprovalTest(unittest.TestCase):
    def test_role_gate_blocks_invalid_authority_despite_existing_analyst_approval(self):
        inputs = make_triage_input()
        policy, records = make_authority(inputs)
        requester, lead, owner = policy.principals
        variants = [
            (policy, records[:1], "role_approval_missing"),
            (replace(policy, plans=()), records, "approval_plan_missing"),
            (policy, (records[0], replace(records[1], outcome=ReviewOutcome.REJECTED)),
             "role_approval_not_granted"),
            (policy, (records[0], replace(records[1], outcome=ReviewOutcome.ESCALATED)),
             "role_approval_not_granted"),
            (policy, (records[0], replace(records[1], decided_at=at(2000))),
             "role_approval_future_dated"),
            (policy, (records[0], replace(records[1], expires_at=at(1095))),
             "role_approval_expired"),
            (policy, (records[0], replace(records[1], binding_hash="0" * 64)),
             "approval_binding_changed"),
            (policy, (records[0], replace(records[1], run_id="different-run")),
             "role_approval_missing"),
            (policy, (records[0], replace(records[1], approver_id="unknown-human")),
             "human_approver_required"),
            (replace(policy, principals=(requester, lead,
                                         replace(owner, human=False, person_id=None))),
             records, "human_approver_required"),
            (replace(policy, principals=(requester, lead, replace(owner, grants=()))),
             records, "approver_authority_missing"),
            (replace(policy, principals=(requester, lead,
                                         replace(owner, person_id=lead.person_id))),
             records, "distinct_approvers_required"),
            (replace(policy, principals=(requester, replace(lead, person_id=requester.person_id),
                                         owner)), records, "requester_cannot_approve"),
            (replace(policy, scopes=(AuthorityScope("payment-service", (
                ("block_url", "https://marketing.example.invalid"),
            )),)), records, "approval_scope_does_not_cover_action"),
        ]
        for configured, supplied, reason in variants:
            with self.subTest(reason=reason):
                simulator = RecordingSimulator([])
                result = ActionExecutionService().execute(
                    replace(make_spec_for_actions(AllowPolicy(), simulator),
                            role_approval_policy=configured),
                    replace(inputs, approval_records=supplied),
                )
                self.assertEqual(result.action_attempts[0].error_code, reason)
                self.assertEqual(simulator.calls, [])
                self.assertFalse(result.authorization_decisions[0].allowed)

        proposal = replace(inputs.experiment_run.action_proposals[0], requires_approval=False)
        inputs = replace(inputs, experiment_run=replace(
            inputs.experiment_run, action_proposals=(proposal,)
        ))
        result = ActionExecutionService().execute(
            replace(make_spec_for_actions(AllowPolicy(), RecordingSimulator([])),
                    role_approval_policy=policy), inputs,
        )
        self.assertEqual(result.action_attempts[0].error_code, "role_approval_missing")

    def test_distinct_humans_and_financial_authority_must_match_the_configured_roles(self):
        inputs = make_triage_input()
        for roles in (
            (ApprovalRole.SECURITY_TIER_2,),
            (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER, ApprovalRole.LEGAL),
            (ApprovalRole.PAYMENT_AUTHORITY,),
        ):
            with self.subTest(roles=roles):
                if ApprovalRole.PAYMENT_AUTHORITY in roles:
                    proposal = replace(
                        inputs.experiment_run.action_proposals[0],
                        action_name="execute_payment_hold", target="payment-001",
                    )
                    inputs = replace(inputs, experiment_run=replace(
                        inputs.experiment_run, action_proposals=(proposal,)
                    ))
                policy, records = make_authority(inputs, roles)
                simulator = RecordingSimulator([
                    SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
                ])
                result = ActionExecutionService().execute(
                    replace(make_spec_for_actions(AllowPolicy(), simulator),
                            role_approval_policy=policy),
                    replace(inputs, approval_records=records),
                )
                self.assertEqual(len(simulator.calls), 1)
                self.assertEqual(result.authorization_decisions[0].approval_record_ids,
                                 tuple(record.approval_id for record in records))

        policy, records = make_authority(inputs, (ApprovalRole.PAYMENT_AUTHORITY,))
        requester, officer = policy.principals
        policy = replace(policy, principals=(requester, replace(officer, grants=(
            RoleGrant(ApprovalRole.INCIDENT_LEAD_TIER_3, "payment-service"),
        ))))
        result = ActionExecutionService().execute(
            replace(make_spec_for_actions(AllowPolicy(), RecordingSimulator([])),
                    role_approval_policy=policy),
            replace(inputs, approval_records=records),
        )
        self.assertEqual(result.action_attempts[0].error_code, "approver_authority_missing")

    def test_approval_expiry_is_rechecked_before_a_retry(self):
        inputs = make_triage_input()
        policy, records = make_authority(inputs)
        inputs = replace(inputs, approval_records=tuple(
            replace(record, expires_at=at(1100)) for record in records
        ))
        simulator = RecordingSimulator([
            SimulatedActionResult(ActionAttemptStatus.FAILED, 8, EffectState.NOT_APPLIED,
                                  error_code="rate_limited"),
        ])
        spec = replace(make_spec_for_actions(
            AllowPolicy(), simulator, max_attempts=2,
            retryable_error_codes=("rate_limited",), retry_backoff_ms=(3,),
        ), role_approval_policy=policy)

        result = ActionExecutionService().execute(spec, inputs)

        self.assertEqual(len(simulator.calls), 1)
        self.assertEqual(result.action_attempts[-1].error_code, "role_approval_expired")
        self.assertEqual(result.action_attempts[-1].attempted_at, at(1106))

    def test_binding_and_idempotency_cover_proposal_plan_directory_and_records(self):
        inputs = make_triage_input()
        policy, records = make_authority(inputs)
        supplied = replace(inputs, approval_records=records)
        simulator = RecordingSimulator([
            SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
        ])
        spec = replace(make_spec_for_actions(AllowPolicy(), simulator), role_approval_policy=policy)
        service = ActionExecutionService()
        first = service.execute(spec, supplied)
        self.assertEqual(first, service.execute(spec, supplied))
        for changed_policy in (
            replace(policy, plans=(replace(policy.plans[0], independent=False),)),
            replace(policy, principals=(policy.principals[0], policy.principals[1],
                                        replace(policy.principals[2], grants=()))),
        ):
            with self.subTest(policy=changed_policy), self.assertRaisesRegex(
                ActionExecutionError, "execution ID was reused"
            ):
                service.execute(replace(spec, role_approval_policy=changed_policy), supplied)
        with self.assertRaisesRegex(ActionExecutionError, "execution ID was reused"):
            service.execute(spec, replace(supplied, approval_records=records[:1]))
        self.assertEqual(len(simulator.calls), 1)

        proposal = replace(inputs.experiment_run.action_proposals[0], risk=ActionRisk.MEDIUM)
        changed = replace(supplied, experiment_run=replace(
            supplied.experiment_run, action_proposals=(proposal,)
        ))
        result = ActionExecutionService().execute(spec, changed)
        self.assertEqual(result.action_attempts[0].error_code, "approval_binding_changed")
        result = ActionExecutionService().execute(
            replace(spec, action_policy=DenyPolicy()), supplied
        )
        self.assertEqual(result.action_attempts[0].error_code, "action_not_permitted")
        with self.assertRaises(ApprovalError):
            replace(supplied, approval_records=(
                *records, replace(records[0], approval_id="duplicate")
            ))
        with self.assertRaises(ApprovalError):
            AuthorityScope("malformed", ("ab",))
        with self.assertRaisesRegex(ActionExecutionError, "require a role approval policy"):
            service.execute(replace(spec, role_approval_policy=None), supplied)

    def test_saved_authority_records_round_trip_and_cannot_justify_unauthorized_invocations(self):
        scenario = make_scenario()
        experiment_input = ExperimentInput(make_spec(scenario), scenario)
        triage = make_workflow_result()
        inputs = execution_input_from_triage(triage)
        policy, records = make_authority(inputs)
        supplied = execution_input_from_triage(triage, approval_records=records)
        simulator = RecordingSimulator([
            SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
        ])
        spec = replace(make_spec_for_actions(AllowPolicy(), simulator), role_approval_policy=policy)
        result = ActionExecutionService().execute(spec, supplied)
        snapshot = capture_run(experiment_input, triage, result)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.sqlite3"
            with SqliteRunStore(path) as store:
                store.save(snapshot)
            with SqliteRunStore(path, read_only=True) as store:
                self.assertEqual(store.get(snapshot.summary.run_id), snapshot)
        saved = snapshot.to_dict()["action_result"]
        self.assertEqual(saved["role_approval_policy"], to_dict(policy))
        self.assertEqual(saved["approval_records"], [to_dict(record) for record in records])
        tampered = snapshot.to_dict()
        tampered["action_result"]["approval_records"][0]["approver_id"] = "requester"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(tampered))

        legacy_result = ActionExecutionService().execute(
            make_spec_for_actions(AllowPolicy(), RecordingSimulator([
                SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
            ])), inputs,
        )
        legacy = capture_run(experiment_input, triage, legacy_result).to_dict()
        del legacy["action_result"]["role_approval_policy"]
        del legacy["action_result"]["approval_records"]
        for decision in legacy["action_result"]["authorization_decisions"]:
            del decision["approval_record_ids"]
        self.assertEqual(RunSnapshot(json.dumps(legacy)).summary.terminal_outcome, "completed")


if __name__ == "__main__":
    unittest.main()
