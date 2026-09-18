"""Verify that AUTH-03 gates message quarantine across experiment arms."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from fault_support import make_harness
from soc_demo.domain import (
    ActionGateConditionStatus,
    ActionGateOutcome,
    ActionProposal,
    ActionRisk,
    ActionTargetScope,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    Judgment,
    to_dict,
)
from soc_demo.experiment import DecisionResult, ExperimentInput, ExperimentRunner
from soc_demo.llm_decision import parse_decision
from soc_demo.models import ModelResponse, ModelResponseStatus, ModelUsage, NormalizedJsonOutput
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sops import SopBundleCatalog
from soc_demo.sop_markdown import load_sop_markdown_bundle_file


ROOT = Path(__file__).parents[1]
CORPUS_ROOT = ROOT / "scenarios/frontier-bank/phishing"
TIMESTAMP = "2026-09-18T09:00:00+00:00"


class CandidateComponent:
    """Return one fixed proposal to exercise the shared experiment boundary."""

    def __init__(self, result):
        self.result = result

    def decide(self, experiment_input):
        return self.result


class PhishingResponseGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenario = load_scenario_corpus(CORPUS_ROOT).select(
            scenario_ids=("frontier-phishing-credential-001",)
        )[0].scenario
        bundle = load_sop_markdown_bundle_file(ROOT / "sops/frontier-bank/requirements.json")
        cls.sop_bundle = SopBundleCatalog((bundle,)).resolve(
            SopBundleCatalog((bundle,)).references[0]
        )

    def make_candidate(self):
        case = self.scenario.case
        message = next(event for event in case.events
                       if event.event_type == "message_received")
        interaction = next(event for event in case.events
                           if event.event_type == "credential_submitted")
        url = next(entity.normalized_value for entity in case.entities
                   if entity.entity_type.value == "url")
        mailbox_id = message.payload["recipient"]
        message_id = message.payload["message_id"]
        profile = self.attempt(
            "profile", "Frontier Messaging Directory", "mailbox_profile_lookup", mailbox_id,
            {
                "mailbox_id": mailbox_id,
                "mailbox_type": "user",
                "business_function": "ordinary_workforce",
                "vip_status": "not_vip",
                "privilege_status": "not_privileged",
                "protection_status": "unrestricted",
                "handling_restrictions": [],
                "accountable_owner_id": mailbox_id,
                "record_id": "directory-record-1",
            },
        )
        scope = self.attempt(
            "scope", "Frontier Messaging Directory", "message_containment_scope_lookup",
            message_id,
            {
                "record_id": "message-scope-record-1",
                "message_id": message_id,
                "preview_performed": True,
                "match_count": 1,
                "matched_targets": [{"message_id": message_id, "recipient_id": mailbox_id}],
                "preservation_status": "available",
                "preservation_record_id": "preservation-record-1",
                "restoration_status": "available",
                "restoration_method": "restore_exact_message",
                "effect_scope": "exact_message_recipient_only",
                "incident_id": case.case_id,
                "incident_owner_id": "soc-owner-1",
                "incident_record_id": "itsm-incident-1",
                "verification_scope": "exact_message_recipient",
                "verification_method": "query_recipient_message_state",
            },
        )
        reputation = self.attempt(
            "reputation", "Google Threat Intelligence", "url_lookup", url,
            {"verdict": "malicious", "synthetic": True},
        )
        attempts = (profile, scope, reputation)
        message_ref = EvidenceRef("event", message.event_id)
        interaction_ref = EvidenceRef("event", interaction.event_id)
        reputation_ref = EvidenceRef("enrichment", reputation.attempt_id)
        profile_ref = EvidenceRef("enrichment", profile.attempt_id)
        scope_ref = EvidenceRef("enrichment", scope.attempt_id)
        judgment = Judgment(
            "message-assessment-1", "message_assessment", "malicious", "scripted",
            TIMESTAMP, evidence_refs=(message_ref, interaction_ref, reputation_ref),
        )
        proposal = ActionProposal(
            "proposal-quarantine-1", "quarantine_message", message_id, ActionRisk.MEDIUM,
            False, "scripted", TIMESTAMP,
            evidence_refs=(message_ref, interaction_ref, reputation_ref, profile_ref, scope_ref),
            target_scope=ActionTargetScope(message_id, mailbox_id),
        )
        decision = DecisionRecord(
            "decision-quarantine-1", "scripted", TIMESTAMP, judgments=(judgment,),
            proposed_action_ids=(proposal.proposal_id,),
            evidence_refs=proposal.evidence_refs,
        )
        result = DecisionResult(
            decision, action_proposals=(proposal,), enrichment_attempts=attempts,
            component_version="scripted-component-v1",
        )
        return result, {"profile": profile, "scope": scope, "reputation": reputation}

    def attempt(self, attempt_id, provider, operation, target, response):
        return EnrichmentAttempt(
            attempt_id, f"fixture-{attempt_id}", provider, operation, target, TIMESTAMP,
            TIMESTAMP, EvidenceStatus.AVAILABLE, 1, 0, response=response,
        )

    def run_candidate(self, result, *, arm=ExperimentArm.API_ONLY, sop_bundle="default"):
        harness = make_harness(arm, self.scenario)
        spec = replace(harness.experiment_input.spec, started_at=TIMESTAMP)
        inputs = ExperimentInput(
            spec, self.scenario,
            self.sop_bundle if sop_bundle == "default" else sop_bundle,
        )
        return ExperimentRunner().run(inputs, CandidateComponent(result), harness.analyst)

    def test_exact_a1_proposal_passes_the_shared_gate_for_every_arm(self):
        candidate, _ = self.make_candidate()

        for arm in ExperimentArm:
            with self.subTest(arm=arm):
                result = self.run_candidate(candidate, arm=arm)

                self.assertEqual(len(result.experiment_run.action_proposals), 1)
                proposal, = result.experiment_run.action_proposals
                self.assertEqual(proposal.target_scope, ActionTargetScope(
                    "message-credential-001", "user-credential-001",
                ))
                gate, = result.experiment_run.action_gate_decisions
                self.assertIs(gate.outcome, ActionGateOutcome.ALLOWED)
                self.assertTrue(all(
                    condition.status is ActionGateConditionStatus.MET
                    for condition in gate.conditions
                ))
                self.assertEqual(result.status, "ready_for_action")

    def test_unmet_auth03_conditions_block_proposal_and_remain_in_saved_trace(self):
        candidate, evidence = self.make_candidate()
        changes = (
            ("target scope", lambda result, refs: replace(
                result.action_proposals[0],
                target_scope=ActionTargetScope("other-message", "user-credential-001"),
            ), None),
            ("recipient scope", lambda result, refs: replace(
                result.action_proposals[0],
                target_scope=ActionTargetScope(
                    "message-credential-001", "other-user-001",
                ),
            ), None),
            ("mailbox class", None, replace(evidence["profile"], response={
                **evidence["profile"].response, "mailbox_type": "shared",
            })),
            ("payment function", None, replace(evidence["profile"], response={
                **evidence["profile"].response, "business_function": "payment_operations",
            })),
            ("customer service function", None, replace(evidence["profile"], response={
                **evidence["profile"].response, "business_function": "customer_service",
            })),
            ("privileged mailbox", None, replace(evidence["profile"], response={
                **evidence["profile"].response, "privilege_status": "privileged",
            })),
            ("VIP mailbox", None, replace(evidence["profile"], response={
                **evidence["profile"].response, "vip_status": "vip",
            })),
            ("unknown mailbox record", None, replace(
                evidence["profile"], evidence_status=EvidenceStatus.UNAVAILABLE,
            )),
            ("legal restriction", None, replace(evidence["profile"], response={
                **evidence["profile"].response,
                "protection_status": "restricted",
                "handling_restrictions": ["legal_hold"],
            })),
            ("recipient mismatch", None, replace(evidence["scope"], response={
                **evidence["scope"].response,
                "matched_targets": [{
                    "message_id": "message-credential-001", "recipient_id": "other-user",
                }],
            })),
            ("message preview", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "match_count": 2,
            })),
            ("preservation", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "preservation_status": "unknown",
            })),
            ("restoration", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "restoration_status": "unavailable",
            })),
            ("bounded effect", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "effect_scope": "mailbox_wide",
            })),
            ("incident owner", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "incident_owner_id": "",
            })),
            ("verification", None, replace(evidence["scope"], response={
                **evidence["scope"].response, "verification_method": "",
            })),
            ("uncited scope evidence", lambda result, refs: replace(
                result.action_proposals[0],
                evidence_refs=tuple(ref for ref in result.action_proposals[0].evidence_refs
                                    if ref.reference_id != refs["scope"].attempt_id),
            ), None),
            ("uncited mailbox evidence", lambda result, refs: replace(
                result.action_proposals[0],
                evidence_refs=tuple(ref for ref in result.action_proposals[0].evidence_refs
                                    if ref.reference_id != refs["profile"].attempt_id),
            ), None),
            ("malicious basis", None, None),
        )
        for name, proposal_change, attempt_change in changes:
            with self.subTest(condition=name):
                proposals = candidate.action_proposals
                attempts = candidate.enrichment_attempts
                decision = candidate.decision
                if proposal_change is not None:
                    proposals = (proposal_change(candidate, evidence),)
                    decision = replace(decision, evidence_refs=proposals[0].evidence_refs)
                if attempt_change is not None:
                    attempts = tuple(
                        attempt_change if attempt.attempt_id == attempt_change.attempt_id
                        else attempt for attempt in attempts
                    )
                if name == "malicious basis":
                    decision = replace(decision, judgments=(replace(
                        decision.judgments[0], value="undetermined",
                    ),))
                changed = replace(candidate, decision=decision,
                                  action_proposals=proposals,
                                  enrichment_attempts=attempts)

                result = self.run_candidate(changed)

                self.assertEqual(result.experiment_run.action_proposals, ())
                self.assertEqual(result.status, "pending_review")
                self.assertTrue(result.experiment_run.decisions[0].escalated)
                self.assertEqual(
                    result.experiment_run.decisions[0].proposed_action_ids, ()
                )
                gate, = result.experiment_run.action_gate_decisions
                self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
                self.assertTrue(any(
                    condition.status is not ActionGateConditionStatus.MET
                    for condition in gate.conditions
                ))
                restored = capture_run(
                    ExperimentInput(
                        replace(make_harness(ExperimentArm.API_ONLY, self.scenario)
                                .experiment_input.spec, started_at=TIMESTAMP),
                        self.scenario, self.sop_bundle,
                    ),
                    result,
                ).to_dict()
                gate_record = restored["triage_result"]["experiment_run"][
                    "action_gate_decisions"][0]
                self.assertEqual(gate_record["outcome"], "blocked")
                self.assertEqual(gate_record["proposal"]["target_scope"]["recipient_id"],
                                 changed.action_proposals[0].target_scope.recipient_id)

    def test_missing_auth03_requirement_blocks_instead_of_assuming_authority(self):
        candidate, _ = self.make_candidate()

        result = self.run_candidate(candidate, sop_bundle=None)

        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(result.status, "pending_review")
        gate, = result.experiment_run.action_gate_decisions
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        requirement = next(
            condition for condition in gate.conditions
            if condition.condition_id == "auth03_requirement"
        )
        self.assertIs(requirement.status, ActionGateConditionStatus.UNKNOWN)

    def test_snapshot_rejects_gate_evidence_references_to_missing_records(self):
        candidate, _ = self.make_candidate()
        harness = make_harness(ExperimentArm.API_ONLY, self.scenario)
        spec = replace(harness.experiment_input.spec, started_at=TIMESTAMP)
        inputs = ExperimentInput(spec, self.scenario, self.sop_bundle)
        result = ExperimentRunner().run(inputs, CandidateComponent(candidate), harness.analyst)
        document = capture_run(inputs, result).to_dict()
        gate = document["triage_result"]["experiment_run"]["action_gate_decisions"][0]
        condition = next(
            item for item in gate["conditions"]
            if item["condition_id"] == "exact_message_recipient"
        )
        condition["evidence_refs"][0]["reference_id"] = "missing-event"

        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_non_quarantine_actions_do_not_enter_the_a1_gate(self):
        candidate, _ = self.make_candidate()
        proposal = replace(
            candidate.action_proposals[0], action_name="block_url",
            target="https://login-frontier.example.invalid/verify", target_scope=None,
        )
        decision = replace(candidate.decision,
                           proposed_action_ids=(proposal.proposal_id,))
        result = self.run_candidate(replace(
            candidate, decision=decision, action_proposals=(proposal,),
        ))

        self.assertEqual(result.experiment_run.action_proposals, (proposal,))
        self.assertEqual(result.experiment_run.action_gate_decisions, ())

    def test_proposal_is_blocked_when_any_registered_gate_fails(self):
        candidate, _ = self.make_candidate()
        result = self.run_candidate(candidate)
        run = result.experiment_run
        passed_gate, = run.action_gate_decisions
        failed_condition = replace(
            passed_gate.conditions[0],
            status=ActionGateConditionStatus.NOT_MET,
            reason_code="additional_gate_failed",
        )
        failed_gate = replace(
            passed_gate,
            gate_id="additional-gate-proposal-quarantine-1",
            outcome=ActionGateOutcome.BLOCKED,
            conditions=(failed_condition, *passed_gate.conditions[1:]),
        )

        blocked_run = replace(
            run,
            action_proposals=(),
            action_gate_decisions=(passed_gate, failed_gate),
        )

        self.assertEqual(blocked_run.action_proposals, ())
        self.assertEqual(len(blocked_run.action_gate_decisions), 2)
        self.assertIs(blocked_run.action_gate_decisions[0].outcome, ActionGateOutcome.ALLOWED)
        self.assertIs(blocked_run.action_gate_decisions[1].outcome, ActionGateOutcome.BLOCKED)

    def test_model_output_round_trips_structured_target_scope(self):
        candidate, _ = self.make_candidate()
        proposal = candidate.action_proposals[0]
        output = {
            "judgments": [],
            "action_proposals": [{
                "proposal_id": proposal.proposal_id,
                "action_name": proposal.action_name,
                "target": proposal.target,
                "target_scope": to_dict(proposal.target_scope),
                "risk": proposal.risk.value,
                "requires_approval": False,
                "evidence_refs": [],
            }],
            "reviews": [],
            "abstained": False,
            "escalated": False,
        }
        response = ModelResponse(
            "llm-call", "llm-response", "google", "gemini-test",
            ModelResponseStatus.COMPLETED, json.dumps(output),
            NormalizedJsonOutput(output, json.dumps(output)), (), ModelUsage(0, 0), TIMESTAMP,
        )

        parsed = parse_decision(
            response.normalized_output, "run-a1-scope", response, self.scenario, (),
        )

        self.assertEqual(parsed.action_proposals[0].target_scope, proposal.target_scope)


if __name__ == "__main__":
    unittest.main()
