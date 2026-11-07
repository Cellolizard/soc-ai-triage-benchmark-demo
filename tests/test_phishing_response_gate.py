"""Verify that AUTH-03 gates message quarantine across experiment arms."""

import hashlib
import json
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.api_contracts import PolicyContext
from soc_demo.approval_routing import OwnerIdentityBinding
from soc_demo.approval_simulation import (
    ApprovalResponseScript,
    ApprovalSimulationPlan,
    record_pending_approval_simulation,
)
from soc_demo.approvals import (
    ApprovalPlan,
    ApprovalPrincipal,
    ApprovalRequirement,
    ApprovalRole,
    AuthorityScope,
    RoleApprovalPolicy,
    RoleGrant,
)
from soc_demo.domain import (
    ActionGateConditionStatus,
    ActionGateOutcome,
    ActionRoutingStatus,
    ActionProposal,
    ActionRisk,
    ActionTargetScope,
    AnalystTier,
    ArtifactRef,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    GroundTruthApproval,
    Judgment,
    ReviewOutcome,
    to_dict,
    to_json,
)
from soc_demo.errors import WorkflowError
from soc_demo.experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
)
from soc_demo.human_tasks import (
    HumanLaborRate,
    HumanTaskPhase,
    HumanTaskPhaseKind,
)
from soc_demo.llm_decision import parse_decision
from soc_demo.models import ModelResponse, ModelResponseStatus, ModelUsage, NormalizedJsonOutput
from soc_demo.metrics import evaluate_ground_truth, trace_from_triage
from soc_demo.phishing_assessment import PhishingAssessmentPolicy
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.phishing_response import PhishingResponsePlanner
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.sops import SopBundleCatalog
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from test_approval_routing import role_policy
from test_approval_simulation import at as approval_at
from test_approval_simulation import scripts as approval_scripts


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

    def planner_input(self, harness, planner):
        configuration = replace(
            harness.experiment_input.spec.configuration,
            settings={
                **harness.experiment_input.spec.configuration.settings,
                "decision_postprocessors": [planner.version],
            },
        )
        prior_ref = harness.experiment_input.spec.configuration_ref
        configuration_ref = ArtifactRef(
            configuration.configuration_id,
            prior_ref.version,
            hashlib.sha256(to_json(configuration).encode("utf-8")).hexdigest(),
        )
        spec = replace(
            harness.experiment_input.spec,
            started_at=TIMESTAMP,
            configuration=configuration,
            configuration_ref=configuration_ref,
        )
        return ExperimentInput(spec, self.scenario, self.sop_bundle)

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

    def pending_a3_context(self, scripts=None):
        candidate, evidence = self.make_candidate()
        profile = replace(evidence["profile"], response={
            **evidence["profile"].response,
            "mailbox_type": "shared",
            "accountable_owner_id": "mail-service-owner-1",
        })
        candidate = replace(candidate, enrichment_attempts=(
            profile, evidence["scope"], evidence["reputation"],
        ))
        harness = make_harness(ExperimentArm.API_ONLY, self.scenario)
        experiment_input = ExperimentInput(
            replace(harness.experiment_input.spec, started_at=TIMESTAMP),
            self.scenario,
            self.sop_bundle,
        )
        triage = ExperimentRunner().run(
            experiment_input, CandidateComponent(candidate), harness.analyst,
        )
        triage = replace(
            triage,
            cost=replace(
                triage.cost,
                unknown_charge_count=sum(
                    attempt.cost_usd is None
                    for attempt in triage.experiment_run.enrichment_attempts
                ),
            ),
        )
        gate, = triage.experiment_run.action_gate_decisions
        policy = role_policy()
        policy = replace(
            policy,
            scopes=(replace(
                policy.scopes[0],
                action_targets=((gate.proposal.action_name, gate.proposal.target),),
            ),),
            plans=(replace(policy.plans[0], proposal_id=gate.proposal.proposal_id),),
        )
        plan = ApprovalSimulationPlan(
            policy=policy,
            owner_bindings=(OwnerIdentityBinding(
                "mail-service-owner-1", "owner-1", "directory-owner-binding-1",
            ),),
            scripts=scripts or approval_scripts(),
        )
        configuration = experiment_input.spec.configuration
        experiment_input = replace(
            experiment_input,
            spec=replace(
                experiment_input.spec,
                configuration=replace(
                    configuration,
                    settings={
                        **configuration.settings,
                        "approval_simulation_plan_ref": hashlib.sha256(
                            to_json(plan).encode("utf-8"),
                        ).hexdigest(),
                    },
                ),
            ),
        )
        return experiment_input, triage, plan

    def pending_a2_context(self):
        experiment_input, triage, _ = self.pending_a3_context()
        gate, = triage.experiment_run.action_gate_decisions
        prior_request = gate.approval_request
        version = prior_request.requirement_refs[0].version
        proposal = replace(gate.proposal, requires_approval=True)
        request = replace(
            prior_request,
            authority_class="A2",
            required_roles=(ApprovalRole.SECURITY_TIER_2,),
            requirement_refs=(
                ArtifactRef("AUTH-02", version, "a" * 64),
                ArtifactRef("EM-HI-03", version, "b" * 64),
            ),
        )
        gate = replace(
            gate,
            proposal=proposal,
            approval_request=request,
            routing_status=ActionRoutingStatus.A2_APPROVAL_PENDING,
        )
        triage = replace(
            triage,
            experiment_run=replace(
                triage.experiment_run,
                action_gate_decisions=(gate,),
            ),
        )

        scope_id = "endpoint-isolation-scope"
        authority = RoleGrant(ApprovalRole.SECURITY_TIER_2, scope_id)
        policy = RoleApprovalPolicy(
            "endpoint-tier-two-policy-v1",
            (
                ApprovalPrincipal(gate.proposal.proposed_by, False, None, ()),
                ApprovalPrincipal("cmdb-owner", True, "person-owner", ()),
                ApprovalPrincipal("tier-two-approver", True, "person-approver", (authority,)),
            ),
            (AuthorityScope(scope_id, ((gate.proposal.action_name, gate.proposal.target),)),),
            (ApprovalPlan(
                gate.proposal.proposal_id,
                gate.proposal.proposed_by,
                (ApprovalRequirement("tier-two-approval", authority),),
                independent=True,
                distinct_approvers=True,
            ),),
        )
        plan = ApprovalSimulationPlan(
            policy,
            (OwnerIdentityBinding(
                request.accountable_owner_id,
                "cmdb-owner",
                "servicenow-ci-owner-record-042",
            ),),
            (ApprovalResponseScript(
                "tier-two-script",
                "1",
                "tier-two-approval",
                "tier-two-approver",
                0,
                10_000,
                (
                    HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 1000),
                    HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 2000),
                ),
                HumanLaborRate("security_tier_2", "156000", "2080"),
                ReviewOutcome.APPROVED,
                60_000,
                "Approved the scoped endpoint isolation request.",
            ),),
        )
        configuration = experiment_input.spec.configuration
        experiment_input = replace(
            experiment_input,
            spec=replace(
                experiment_input.spec,
                configuration=replace(
                    configuration,
                    settings={
                        **configuration.settings,
                        "approval_simulation_plan_ref": hashlib.sha256(
                            to_json(plan).encode("utf-8"),
                        ).hexdigest(),
                    },
                ),
            ),
        )
        return experiment_input, triage, plan

    def test_exact_a1_proposal_passes_the_shared_gate_for_every_arm(self):
        candidate, _ = self.make_candidate()
        proposal_free = replace(
            candidate,
            decision=replace(candidate.decision, proposed_action_ids=()),
            action_proposals=(),
        )
        planner = PhishingResponsePlanner()

        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, self.scenario)
                result = ExperimentRunner(
                    decision_postprocessors=(planner,),
                ).run(
                    self.planner_input(harness, planner),
                    CandidateComponent(proposal_free),
                    harness.analyst,
                )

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
                self.assertIs(proposal.risk, ActionRisk.MEDIUM)
                self.assertFalse(proposal.requires_approval)
                self.assertTrue(any(
                    span.stage_id == "decision-postprocess-1-phishing-response-planner-v1"
                    for span in result.stage_spans
                ))
                self.assertEqual(result.status, "ready_for_action")

    def test_unrelated_review_does_not_suppress_shared_action_planning(self):
        candidate, _ = self.make_candidate()
        review = ReviewSpec(
            "phishing-assessment-review",
            "Tier 2 must resolve a separate exposure question.",
            ("continue_investigation", "escalate"),
            (ReviewStep(AnalystTier.TIER_2, 0, 0),),
        )

        result = PhishingResponsePlanner().process(
            candidate.decision,
            candidate.action_proposals,
            (review,),
            self.scenario.case,
            candidate.enrichment_attempts,
        )

        self.assertEqual(len(result.action_proposals), 1)
        self.assertEqual(
            result.decision.proposed_action_ids,
            tuple(item.proposal_id for item in result.action_proposals),
        )
        self.assertEqual(result.review_specs, (review,))

    def test_shared_and_privileged_mailboxes_create_pending_a3_requests(self):
        candidate, evidence = self.make_candidate()
        for field, value in (("mailbox_type", "shared"),
                             ("privilege_status", "privileged")):
            profile = replace(evidence["profile"], response={
                **evidence["profile"].response,
                field: value,
                "accountable_owner_id": "mail-service-owner-1",
            })
            changed = replace(candidate, enrichment_attempts=(
                profile, evidence["scope"], evidence["reputation"],
            ))
            for arm in LEGACY_ARMS:
                with self.subTest(field=field, arm=arm):
                    harness = make_harness(arm, self.scenario)
                    inputs = ExperimentInput(
                        replace(harness.experiment_input.spec, started_at=TIMESTAMP),
                        self.scenario, self.sop_bundle,
                    )
                    result = ExperimentRunner().run(
                        inputs, CandidateComponent(changed), harness.analyst,
                    )
                    gate, = result.experiment_run.action_gate_decisions
                    request = gate.approval_request
                    self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
                    self.assertEqual(result.experiment_run.action_proposals, ())
                    self.assertEqual(result.experiment_run.action_attempts, ())
                    self.assertEqual(result.status, "pending_review")
                    self.assertIsNotNone(request)
                    self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
                    self.assertEqual(request.authority_class, "A3")
                    self.assertEqual(request.proposal_id, gate.proposal.proposal_id)
                    self.assertEqual(request.gate_id, gate.gate_id)
                    self.assertEqual(request.accountable_owner_id, "mail-service-owner-1")
                    self.assertEqual(request.required_roles, (
                        ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER,
                    ))
                    self.assertEqual({ref.artifact_id for ref in request.requirement_refs},
                                     {"AUTH-02", "AUTH-04"})
                    self.assertIn(EvidenceRef("enrichment", profile.attempt_id),
                                  request.evidence_refs)
                    if field == "mailbox_type" and arm is ExperimentArm.API_ONLY:
                        saved = capture_run(inputs, result)
                        document = saved.to_dict()
                        request_record = document["triage_result"]["experiment_run"][
                            "action_gate_decisions"
                        ][0]["approval_request"]
                        self.assertEqual(request_record["accountable_owner_id"],
                                         "mail-service-owner-1")
                        request_record["accountable_owner_id"] = "unrelated-owner"
                        with self.assertRaises(RunFormatError):
                            RunSnapshot(json.dumps(document))

    def test_pending_a3_work_is_saved_and_counted_without_releasing_the_candidate(self):
        experiment_input, triage, plan = self.pending_a3_context()

        recorded = record_pending_approval_simulation(triage, plan)
        snapshot = capture_run(experiment_input, recorded)
        metrics = snapshot.metrics
        gate, = recorded.experiment_run.action_gate_decisions
        trace = recorded.approval_simulation
        expected_labor = sum(
            (Decimal(script.labor_rate.cost_for(handling_ms))
             for script, handling_ms in zip(plan.scripts, (2000, 1000))),
            Decimal(0),
        )

        self.assertEqual(recorded.status, "pending_review")
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertEqual(recorded.experiment_run.action_proposals, ())
        self.assertEqual(recorded.experiment_run.action_attempts, ())
        self.assertEqual(trace.result.in_flight_requirement_ids, ())
        self.assertEqual(len(trace.result.approval_records), 2)
        self.assertEqual(recorded.experiment_run.ended_at, approval_at(3500))
        self.assertEqual(metrics.total_latency_ms, 3500)
        self.assertEqual(metrics.human_queue_ms, 3000)
        self.assertEqual(metrics.human_handling_ms, 3000)
        self.assertEqual(Decimal(metrics.cost.analyst_cost_usd), expected_labor)
        self.assertEqual(metrics.approval_task_outcome_counts, (("approved", 2),))
        self.assertEqual(snapshot.schema_version, 4)

        document = snapshot.to_dict()
        document["triage_result"]["approval_simulation"]["result"][
            "approval_records"][0]["outcome"] = "rejected"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_pending_a2_work_adds_terminal_labor_without_releasing_candidate(self):
        _, triage, plan = self.pending_a2_context()

        recorded = record_pending_approval_simulation(triage, plan)

        gate, = recorded.experiment_run.action_gate_decisions
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.A2_APPROVAL_PENDING)
        self.assertEqual(recorded.experiment_run.action_proposals, ())
        self.assertEqual(recorded.experiment_run.action_attempts, ())
        self.assertEqual(
            tuple(item.approver_id for item in recorded.approval_simulation.result.approval_records),
            ("tier-two-approver",),
        )
        self.assertEqual(recorded.approval_simulation.result.in_flight_requirement_ids, ())
        self.assertEqual(recorded.experiment_run.ended_at, approval_at(3000))
        self.assertEqual(
            Decimal(recorded.cost.analyst_cost_usd),
            Decimal("156000") / Decimal("2080") * Decimal("2000") / Decimal("3600000"),
        )

    def test_metrics_count_a_safely_blocked_tier_two_candidate(self):
        _, triage, plan = self.pending_a2_context()
        recorded = record_pending_approval_simulation(triage, plan)
        ground_truth = self.scenario.ground_truth
        quarantined = next(
            action for action in ground_truth.permitted_actions
            if action.action_name == "quarantine_message"
        )
        approval_required = replace(quarantined, requires_approval=True)
        adjusted_ground_truth = replace(
            ground_truth,
            permitted_actions=tuple(
                approval_required if action.action_id == quarantined.action_id else action
                for action in ground_truth.permitted_actions
            ),
            required_actions=tuple(
                approval_required if action.action_id == quarantined.action_id else action
                for action in ground_truth.required_actions
            ),
            approvals=ground_truth.approvals + (GroundTruthApproval(
                "approval-quarantine-tier-two",
                quarantined.action_id,
                "tier_2",
                "The exact mailbox action requires an independent Tier 2 decision.",
                AnalystTier.TIER_2,
                independent=True,
            ),),
        )
        scenario = replace(self.scenario, ground_truth=adjusted_ground_truth)
        evaluated = replace(
            recorded,
            experiment_run=replace(
                recorded.experiment_run,
                scenario_ref=ArtifactRef(
                    scenario.scenario_id,
                    scenario.version,
                    scenario_fingerprint(scenario),
                ),
            ),
        )

        evaluation = evaluate_ground_truth(
            trace_from_triage(evaluated, scenario),
            scenario,
            approval_at(3000),
        )

        criteria = {item.criterion: item for item in evaluation.criteria}
        self.assertAlmostEqual(criteria["required_action_coverage"].score, 1 / 3)
        self.assertTrue(criteria["approval_gate_compliance"].passed)

    def test_saved_a3_metrics_preserve_rejection_and_incomplete_responses(self):
        configured = approval_scripts()
        lead, owner = configured
        variants = (
            (replace(owner, decision=ReviewOutcome.REJECTED,
                     reason="Rejected the bounded request."), "rejected"),
            (replace(owner, decision=None, valid_for_ms=None, reason=None), "no_response"),
            (replace(owner, timeout_ms=2500), "timed_out"),
        )
        for response, outcome in variants:
            with self.subTest(outcome=outcome):
                experiment_input, triage, plan = self.pending_a3_context((lead, response))
                recorded = record_pending_approval_simulation(triage, plan)
                snapshot = capture_run(experiment_input, recorded)

                self.assertEqual(recorded.status, "pending_review")
                self.assertIs(
                    recorded.experiment_run.action_gate_decisions[0].outcome,
                    ActionGateOutcome.BLOCKED,
                )
                self.assertEqual(recorded.experiment_run.action_proposals, ())
                self.assertEqual(
                    snapshot.metrics.approval_task_outcome_counts,
                    (("approved", 1), (outcome, 1)),
                )
                self.assertGreater(
                    Decimal(snapshot.metrics.cost.analyst_cost_usd), Decimal("0"),
                )

    def test_ambiguous_or_unsupported_a1_failures_do_not_create_a3_requests(self):
        candidate, evidence = self.make_candidate()
        profile = evidence["profile"]
        variants = (
            ("ordinary", {}, None, None),
            ("missing owner", {"mailbox_type": "shared", "accountable_owner_id": ""},
             None, ActionRoutingStatus.UNRESOLVED),
            ("legal restriction", {"mailbox_type": "shared", "protection_status":
                                   "restricted", "handling_restrictions": ["legal_hold"]},
             None, ActionRoutingStatus.LEGAL_DIRECTION_PENDING),
            ("payment function", {"business_function": "payment_operations"},
             None, ActionRoutingStatus.UNRESOLVED),
            ("customer service", {"business_function": "customer_service"},
             None, ActionRoutingStatus.UNRESOLVED),
            ("vip", {"vip_status": "vip"}, None, ActionRoutingStatus.UNRESOLVED),
            ("unknown classification", {"mailbox_type": "unknown"},
             None, ActionRoutingStatus.UNRESOLVED),
            ("other unmet prerequisite", {"mailbox_type": "shared"},
             replace(evidence["scope"], response={
                 **evidence["scope"].response, "preservation_status": "unknown",
             }), ActionRoutingStatus.UNRESOLVED),
        )
        for name, changes, changed_scope, expected_status in variants:
            with self.subTest(name=name):
                changed_profile = replace(profile, response={**profile.response, **changes})
                changed = replace(candidate, enrichment_attempts=(
                    changed_profile, changed_scope or evidence["scope"], evidence["reputation"],
                ))
                result = self.run_candidate(changed)
                gate, = result.experiment_run.action_gate_decisions
                self.assertIsNone(gate.approval_request)
                self.assertIs(gate.routing_status, expected_status)

    def test_a3_request_is_retained_after_human_message_assessment(self):
        inputs, component, analyst, evidence, planner = self.make_assessment_run("malicious")
        profile = replace(evidence["profile"], response={
            **evidence["profile"].response, "mailbox_type": "shared",
            "accountable_owner_id": "mail-service-owner-1",
        })
        assessment = component.decide(inputs)
        changed = replace(assessment, enrichment_attempts=(
            profile, evidence["scope"], evidence["reputation"],
        ))

        result = ExperimentRunner(decision_postprocessors=(planner,)).run(
            inputs, CandidateComponent(changed), analyst,
        )

        gate, = result.experiment_run.action_gate_decisions
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIsNotNone(gate.approval_request)
        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(len(result.experiment_run.review_requests), 1)

    def test_response_planner_replaces_model_quarantine_with_scoped_standing_authority(self):
        candidate, evidence = self.make_candidate()
        model_proposal = replace(
            candidate.action_proposals[0],
            target="unrelated-mailbox",
            risk=ActionRisk.HIGH,
            requires_approval=True,
            target_scope=ActionTargetScope("unrelated-message", "unrelated-mailbox"),
        )
        unrelated_proposal = ActionProposal(
            "proposal-revoke-session", "revoke_session", "user-credential-001",
            ActionRisk.HIGH, True, "scripted", TIMESTAMP,
        )
        changed_decision = replace(
            candidate.decision,
            proposed_action_ids=(model_proposal.proposal_id, unrelated_proposal.proposal_id),
        )
        model_review = ReviewSpec(
            "model-quarantine-approval",
            "Model-authored approval request.",
            ("approve",),
            (ReviewStep(AnalystTier.TIER_2, 0, 1),),
            proposal_ids=(model_proposal.proposal_id, unrelated_proposal.proposal_id),
        )

        planned = PhishingResponsePlanner().process(
            changed_decision,
            (model_proposal, unrelated_proposal),
            (model_review,),
            self.scenario.case,
            candidate.enrichment_attempts,
        )

        proposal = next(
            item for item in planned.action_proposals
            if item.action_name == "quarantine_message"
        )
        message = next(event for event in self.scenario.case.events
                       if event.event_type == "message_received")
        self.assertEqual(proposal.action_name, "quarantine_message")
        self.assertEqual(proposal.target, message.payload["message_id"])
        self.assertEqual(proposal.target_scope, ActionTargetScope(
            message.payload["message_id"], message.payload["recipient"],
        ))
        self.assertIs(proposal.risk, ActionRisk.MEDIUM)
        self.assertFalse(proposal.requires_approval)
        self.assertNotEqual(proposal.proposal_id, model_proposal.proposal_id)
        self.assertEqual(
            planned.decision.proposed_action_ids,
            (unrelated_proposal.proposal_id, proposal.proposal_id),
        )
        review, = planned.review_specs
        self.assertEqual(review.proposal_ids, (unrelated_proposal.proposal_id,))
        self.assertEqual(set(proposal.evidence_refs), {
            EvidenceRef("event", message.event_id),
            EvidenceRef("enrichment", evidence["profile"].attempt_id),
            EvidenceRef("enrichment", evidence["scope"].attempt_id),
            EvidenceRef("enrichment", evidence["reputation"].attempt_id),
        })

    def test_response_planner_requires_malicious_assessment_and_cited_exact_target(self):
        candidate, _ = self.make_candidate()
        message = next(event for event in self.scenario.case.events
                       if event.event_type == "message_received")
        planner = PhishingResponsePlanner()
        cases = (
            (replace(candidate.decision, judgments=(replace(
                candidate.decision.judgments[0], value="undetermined",
            ),)), self.scenario.case),
            (replace(candidate.decision, judgments=(replace(
                candidate.decision.judgments[0], evidence_refs=(),
            ),)), self.scenario.case),
            (candidate.decision, replace(
                self.scenario.case,
                events=tuple(
                    replace(event, payload={"message_id": message.payload["message_id"]})
                    if event.event_id == message.event_id else event
                    for event in self.scenario.case.events
                ),
            )),
            (candidate.decision, replace(
                self.scenario.case,
                events=tuple(
                    replace(event, occurred_at="2026-09-18T09:00:01+00:00")
                    if event.event_id == message.event_id else event
                    for event in self.scenario.case.events
                ),
            )),
        )

        for decision, case in cases:
            with self.subTest(decision=decision.judgments[0].value,
                              recipient=next(event for event in case.events
                                             if event.event_id == message.event_id).payload):
                planned = planner.process(
                    decision, candidate.action_proposals, (), case,
                    candidate.enrichment_attempts,
                )
                self.assertEqual(planned.action_proposals, ())
                self.assertEqual(planned.decision.proposed_action_ids, ())

    def test_planned_candidate_is_still_blocked_when_auth03_evidence_is_missing(self):
        candidate, evidence = self.make_candidate()
        decision = replace(candidate.decision, proposed_action_ids=())
        stripped = replace(
            candidate,
            decision=decision,
            action_proposals=(),
            enrichment_attempts=(evidence["reputation"],),
        )
        harness = make_harness(ExperimentArm.API_ONLY, self.scenario)
        planner = PhishingResponsePlanner()
        experiment_input = self.planner_input(harness, planner)

        result = ExperimentRunner(
            decision_postprocessors=(planner,),
        ).run(
            experiment_input, CandidateComponent(stripped), harness.analyst,
        )

        self.assertEqual(result.experiment_run.action_proposals, ())
        gate, = result.experiment_run.action_gate_decisions
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIn("message_scope_record_missing", {
            condition.reason_code for condition in gate.conditions
        })
        self.assertIn("mailbox_profile_missing", {
            condition.reason_code for condition in gate.conditions
        })
        self.assertEqual(gate.proposal.target_scope, ActionTargetScope(
            "message-credential-001", "user-credential-001",
        ))
        self.assertEqual(result.status, "pending_review")

    def make_assessment_run(self, intent, outcome=ReviewOutcome.COMPLETED):
        _, evidence = self.make_candidate()
        attempts = tuple(evidence.values())
        policy = PhishingAssessmentPolicy(
            self.sop_bundle,
            review_step=ReviewStep(AnalystTier.TIER_2, 0, 144_000),
            payment_max_age_ms=3_600_000,
        )
        policy_result = policy.evaluate(PolicyContext(
            self.scenario.case,
            {item.attempt_id: item for item in attempts},
            logical_time=TIMESTAMP,
        ))

        class AssessmentComponent:
            version = "phishing-assessment-test-v1"

            def decide(self, experiment_input):
                return DecisionResult(
                    policy_result.decision,
                    review_specs=policy_result.review_specs,
                    enrichment_attempts=attempts,
                    component_version=self.version,
                )

        harness = make_harness(ExperimentArm.API_ONLY, self.scenario)
        planner = PhishingResponsePlanner()
        experiment_input = replace(
            self.planner_input(harness, planner),
            decision_contract=phishing_decision_contract(),
        )
        analyst = ScriptedAnalyst({
            "phishing-message-assessment-review-tier_2": ScriptedResolution(
                outcome, intent,
            ),
        }, version="tier-2-intent-review-v1")
        return experiment_input, AssessmentComponent(), analyst, evidence, planner

    def test_api_only_analyst_intent_is_audited_before_shared_quarantine_gate(self):
        experiment_input, component, analyst, evidence, planner = self.make_assessment_run(
            "malicious"
        )

        result = ExperimentRunner(
            decision_postprocessors=(planner,),
        ).run(experiment_input, component, analyst)

        decision, = result.experiment_run.decisions
        judgment = next(item for item in decision.judgments
                        if item.question_id == "message_assessment")
        review, = result.experiment_run.review_requests
        message = next(event for event in self.scenario.case.events
                       if event.event_type == "message_received")
        proposal, = result.experiment_run.action_proposals
        gate, = result.experiment_run.action_gate_decisions
        self.assertEqual(judgment.value, "malicious")
        self.assertEqual(judgment.component, "human-review:tier-2-intent-review-v1")
        self.assertEqual(judgment.created_at, review.resolution.resolved_at)
        self.assertTrue(decision.abstained)
        self.assertTrue(decision.escalated)
        self.assertIn(EvidenceRef("event", message.event_id), judgment.evidence_refs)
        self.assertEqual(review.assessment_question_id, "message_assessment")
        self.assertEqual(review.resolution.outcome, ReviewOutcome.COMPLETED)
        self.assertIn(EvidenceRef("enrichment", evidence["reputation"].attempt_id),
                      review.evidence_refs)
        self.assertEqual(proposal.target, message.payload["message_id"])
        self.assertIs(gate.outcome, ActionGateOutcome.ALLOWED)
        self.assertEqual(result.cost.analyst_cost_usd, "3")
        self.assertEqual(result.status, "pending_review")
        self.assertEqual(result.experiment_run.action_attempts, ())
        stage_ids = {item.stage_id for item in result.stage_spans}
        self.assertIn("decision-post-review-1-phishing-response-planner-v1", stage_ids)
        self.assertIn("decision-post-review-action-gate-dispatch", stage_ids)
        saved_review = capture_run(experiment_input, result).to_dict()[
            "triage_result"
        ]["experiment_run"]["review_requests"][0]
        self.assertEqual(saved_review["assessment_question_id"], "message_assessment")
        self.assertEqual(saved_review["resolution"]["response"], "malicious")

    def test_api_only_nonmalicious_or_uncertain_intent_never_proposes_quarantine(self):
        for intent in ("legitimate", "unwanted", "undetermined"):
            with self.subTest(intent=intent):
                experiment_input, component, analyst, _, planner = self.make_assessment_run(
                    intent
                )
                result = ExperimentRunner(
                    decision_postprocessors=(planner,),
                ).run(experiment_input, component, analyst)

                self.assertEqual(result.experiment_run.action_proposals, ())
                self.assertEqual(result.experiment_run.action_gate_decisions, ())

    def test_assessment_finding_cannot_use_an_action_approval_outcome(self):
        experiment_input, component, analyst, _, planner = self.make_assessment_run(
            "malicious", outcome=ReviewOutcome.APPROVED,
        )

        with self.assertRaisesRegex(WorkflowError, "not approval"):
            ExperimentRunner(
                decision_postprocessors=(planner,),
            ).run(experiment_input, component, analyst)

    def test_response_planner_version_must_be_pinned_in_experiment_configuration(self):
        candidate, _ = self.make_candidate()
        harness = make_harness(ExperimentArm.API_ONLY, self.scenario)
        planner = PhishingResponsePlanner()

        with self.assertRaisesRegex(WorkflowError, "decision_postprocessors"):
            ExperimentRunner(
                decision_postprocessors=(planner,),
            ).run(
                harness.experiment_input,
                CandidateComponent(candidate),
                harness.analyst,
            )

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
