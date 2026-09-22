"""Verify export restrictions require exact scope and current approval evidence."""

import unittest
from dataclasses import replace

from soc_demo.domain import (
    ActionGateOutcome, ActionRisk, ActionRoutingStatus, ActionProposal, Alert,
    Case, CaseStatus, DecisionRecord, EnrichmentAttempt, Event, EvidenceRef,
    EvidenceStatus, Judgment, RequirementKind, Severity, SopBundle, SopDocument,
    SopRequirement,
)
from soc_demo.sops import ResolvedSopBundle
from soc_demo.action_gates.export_restriction import (
    evaluate_export_restriction, export_plan_digest, export_proposal_id,
    routing_matches_gate, verified_export_plan,
)
from soc_demo.action_gates.export_restriction_release import export_release_state_matches


NOW = "2026-11-15T10:00:00+00:00"
LATER = "2026-11-15T10:01:00+00:00"
TARGET = "gs://frontier-restricted-staging"


class ExportRestrictionTest(unittest.TestCase):
    def setUp(self):
        payload = dict(plan_id="plan-1", record_id="scope-1", record_version="1",
                       principal_id="user-042", resource_name=TARGET,
                       permission="storage.objects.create", owner_identity="identity-data-owner-042",
                       duration_ms=3600000, valid_until="2026-11-15T12:00:00+00:00",
                       continuity_record_id="continuity-1", preservation_record_id="preservation-1",
                       reversal_method="Restore the recorded principal permission.")
        payload.update(binding_id="binding-042", policy_version="policy-3",
                       effective_permission=True, restriction_enforceable=True,
                       continuity_status="verified", preservation_status="verified",
                       scope_review_status="verified")
        payload["plan_digest"] = export_plan_digest(payload)
        self.event = Event("plan-event", "bank", "data_export_restriction_plan", NOW, payload)
        self.scope = Event("scope-event", "bank", "data_investigation_scope", NOW,
                           {"principal_id": "user-042", "bucket": TARGET})
        self.case = Case("case-1", CaseStatus.OPEN, NOW,
                         (Alert("alert-1", "bank", "audit", "export", Severity.HIGH,
                                NOW, (self.event.event_id,), ()),), (self.event, self.scope), ())
        self.attempt = EnrichmentAttempt("lookup-1", "fixture-1", "Frontier Data Access Registry",
                                        "export_scope_lookup", TARGET, NOW, NOW,
                                        EvidenceStatus.AVAILABLE, 1, 0,
                                        response={**payload, "scope_state": "active"})
        refs = (EvidenceRef("event", self.event.event_id), EvidenceRef("enrichment", "lookup-1"))
        self.proposal = ActionProposal(export_proposal_id(self.case.case_id, payload),
                                       "restrict_data_export", TARGET, ActionRisk.HIGH, True,
                                       "data-handling-response-v1", NOW, refs)
        self.decision = DecisionRecord("decision-1", "api", NOW, tuple(
            Judgment(f"j-{q}", q, v, "api", NOW, evidence_refs=refs) for q, v in (
                ("containment_eligibility", "propose_narrow_restriction"),
                ("identity_attribution", "matched"), ("authorization_scope", "unclear"))),
            (self.proposal.proposal_id,), refs)
        requirements = tuple(SopRequirement(i, "doc", RequirementKind.APPROVAL, i)
                             for i in ("AUTH-02", "AUTH-04", "IN-XP-03", "IN-XP-04"))
        bundle = SopBundle("bundle", "1", "hash", "doc",
                           (SopDocument("doc", "Export", "1", "hash", "Process"),), requirements)
        self.bundle = ResolvedSopBundle(bundle, requirements)

    def gate(self, **changes):
        args = dict(proposal=self.proposal, decision=self.decision, case=self.case,
                    attempts=(self.attempt,), sop_bundle=self.bundle, evaluated_at=NOW)
        return evaluate_export_restriction(**{**args, **changes})

    def test_exact_scope_requests_two_roles_and_never_executes(self):
        gate = self.gate()
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
        self.assertEqual(gate.approval_request.accountable_owner_id, "identity-data-owner-042")
        self.assertEqual(len(gate.approval_request.required_roles), 2)
        self.assertTrue(routing_matches_gate(gate, self.case, self.decision,
                                            (self.attempt,), self.bundle))

    def test_changed_or_ambiguous_scope_cannot_fall_back_to_old_record(self):
        for change in ({"record_version": "2"}, {"owner_identity": "other"},
                       {"scope_state": "inactive"}, {"permission": "*"}):
            newer = replace(self.attempt, attempt_id="new", observed_at=LATER,
                            attempted_at=LATER, response={**self.attempt.response, **change})
            with self.subTest(change=change):
                self.assertIsNone(self.gate(attempts=(self.attempt, newer),
                                           evaluated_at=LATER).approval_request)
        conflict = replace(self.attempt, attempt_id="conflict",
                           response={**self.attempt.response, "record_version": "2"})
        self.assertIsNone(self.gate(attempts=(self.attempt, conflict)).approval_request)

    def test_tampered_expired_future_or_broad_plan_is_blocked(self):
        for change in ({"reversal_method": "changed"}, {"duration_ms": True},
                       {"permission": "*"}, {"valid_until": NOW}):
            event = replace(self.event, payload={**self.event.payload, **change})
            self.assertIsNone(verified_export_plan(replace(self.case, events=(event,)),
                                                  (self.attempt,), NOW))
        future = replace(self.event, occurred_at=LATER)
        self.assertIsNone(verified_export_plan(replace(self.case, events=(future,)),
                                              (self.attempt,), NOW))
        self.assertIsNone(self.gate(proposal=replace(self.proposal,
                                                   action_name="disable_account")).approval_request)
        self.assertNotEqual(export_proposal_id("case-1", self.event.payload),
                            export_proposal_id("case-1", {**self.event.payload, "duration_ms": 1}))

    def test_missing_authority_or_wrong_or_duplicate_judgments_block(self):
        self.assertIsNone(self.gate(sop_bundle=None).approval_request)
        wrong = replace(self.decision.judgments[0], value="do_not_restrict")
        duplicate = replace(self.decision.judgments[0], judgment_id="duplicate")
        for judgments in ((wrong, *self.decision.judgments[1:]),
                          (*self.decision.judgments, duplicate)):
            self.assertIsNone(self.gate(decision=replace(self.decision, judgments=judgments)).approval_request)

    def test_release_requires_fresh_unchanged_unambiguous_registry(self):
        current = replace(self.attempt, attempt_id="release", operation="export_scope_release_check",
                          attempted_at=LATER, observed_at=LATER)
        self.assertTrue(export_release_state_matches(self.gate(), self.case,
                                                     (self.attempt, current), LATER, LATER))
        for attempts in ((self.attempt,), (self.attempt, replace(current, observed_at=NOW)),
                         (self.attempt, replace(current, response={**current.response, "record_version": "2"})),
                         (self.attempt, current, replace(current, attempt_id="conflict",
                                                        response={**current.response, "scope_state": "inactive"}))):
            self.assertFalse(export_release_state_matches(self.gate(), self.case, attempts, LATER, LATER))

    def release_args(self):
        from soc_demo.action_scripts import ActionSimulationScript, EffectState
        from soc_demo.approval_routing import OwnerIdentityBinding
        from soc_demo.approvals import (
            ApprovalPlan, ApprovalPrincipal, ApprovalRecord, ApprovalRequirement,
            AuthorityScope, RoleApprovalPolicy, RoleGrant, approval_binding_hash,
        )
        from soc_demo.domain import ActionAttemptStatus, ApprovalRole, ReviewOutcome
        from soc_demo.action_gates.export_restriction_release import evaluate_export_restriction_release

        grants = (RoleGrant(ApprovalRole.INCIDENT_LEAD_TIER_3, "scope"),
                  RoleGrant(ApprovalRole.SERVICE_OWNER, "scope"))
        policy_plan = ApprovalPlan(self.proposal.proposal_id, self.proposal.proposed_by,
                                  tuple(ApprovalRequirement(f"r{i}", grant)
                                        for i, grant in enumerate(grants)), True, True)
        policy = RoleApprovalPolicy("v1", (
            ApprovalPrincipal(self.proposal.proposed_by, False, None, ()),
            ApprovalPrincipal("lead", True, "person-lead", (grants[0],)),
            ApprovalPrincipal("owner", True, "person-owner", (grants[1],))),
            (AuthorityScope("scope", ((self.proposal.action_name, TARGET),)),), (policy_plan,))
        records = tuple(ApprovalRecord(f"a{i}", "run", self.proposal.proposal_id,
                                      f"r{i}", who, approval_binding_hash("run", self.proposal, policy_plan),
                                      ReviewOutcome.APPROVED, LATER, "2026-11-15T11:00:00+00:00", "Approved")
                        for i, who in enumerate(("lead", "owner")))
        script = ActionSimulationScript("action", "1", "restrict_data_export", TARGET, 100,
                                        ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
        current = replace(self.attempt, attempt_id="release", operation="export_scope_release_check",
                          attempted_at=LATER, observed_at=LATER)
        args = dict(run_id="run", gate=self.gate(), policy=policy,
                    owner_bindings=(OwnerIdentityBinding("identity-data-owner-042", "owner", "mapping"),),
                    approval_records=records, evaluated_at=LATER, action_script=script,
                    case=self.case, decision=self.decision, attempts=(self.attempt, current),
                    sop_bundle=self.bundle, approval_completed_at=LATER)
        return args

    def test_release_requires_both_bound_roles_owner_and_exact_script(self):
        from soc_demo.action_gates.export_restriction_release import evaluate_export_restriction_release
        args = self.release_args()
        records, script = args["approval_records"], args["action_script"]
        self.assertIs(evaluate_export_restriction_release(**args).outcome, ActionGateOutcome.ALLOWED)
        for changes in ({"approval_records": records[:1]}, {"owner_bindings": ()},
                        {"action_script": replace(script, target="gs://different-bucket")},
                        {"approval_completed_at": None}, {"attempts": (self.attempt,)}):
            with self.subTest(changes=changes):
                self.assertIs(evaluate_export_restriction_release(**{**args, **changes}).outcome,
                              ActionGateOutcome.BLOCKED)

    def test_release_lookup_records_fresh_read_cost_and_latency(self):
        from types import SimpleNamespace
        from soc_demo.domain import EnrichmentFixture
        from soc_demo.export_restriction_execution import _run_release_check
        fixture = EnrichmentFixture("release-fixture", "Frontier Data Access Registry",
                                    "export_scope_release_check", TARGET, NOW,
                                    EvidenceStatus.AVAILABLE, 25, response=self.attempt.response,
                                    cost_usd=0.02)
        experiment_input = SimpleNamespace(
            scenario=SimpleNamespace(enrichment_fixtures=(fixture,), fault_schedule=()),
            spec=SimpleNamespace(run_id="run", scenario_ref=SimpleNamespace(content_hash="hash")))
        result = _run_release_check(experiment_input, TARGET, LATER, 60000)
        self.assertEqual(result.completion_offset_ms, 60025)
        self.assertEqual(result.cost.enrichment_cost_usd, "0.02")
        self.assertEqual(result.attempts[0].observed_at, LATER)
        self.assertTrue(export_release_state_matches(self.gate(), self.case,
                                                     (self.attempt, *result.attempts), LATER,
                                                     "2026-11-15T10:01:00.025000+00:00"))

    def test_corpus_records_labor_lookup_and_action_in_sequence(self):
        from pathlib import Path
        from decimal import Decimal
        from soc_demo.domain import (
            AnalystTier, ArtifactRef, CacheMode, DecisionAccessPolicy, EnrichmentAccess,
            EnrichmentFixture, ExperimentArm, ExperimentRun, InitialContext, RunConfiguration,
            RunMode, Scenario, ScenarioFamily, SyntheticEnvironment, ReviewOutcome,
        )
        from soc_demo.experiment import (
            AnalystCostModel, AnalystRate, ExperimentCost, ExperimentInput, ExperimentSpec, TriageResult,
        )
        from soc_demo.approval_simulation import ApprovalSimulationPlan, ApprovalResponseScript
        from soc_demo.human_tasks import HumanTaskPhase, HumanTaskPhaseKind, HumanLaborRate
        from soc_demo.scenario_execution import CorpusRun
        from soc_demo.scenario_corpus import ScenarioCorpusEntry, scenario_reference
        from soc_demo.export_restriction_execution import record_export_release

        args = self.release_args()
        scripts = tuple(ApprovalResponseScript(
            f"script-{i}", "1", f"r{i}", who, 0, 120000,
            (HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 60000),),
            HumanLaborRate(("incident_lead_tier_3", "service_owner")[i], "208000", "2080"), ReviewOutcome.APPROVED, 3600000, "Approved",
        ) for i, who in enumerate(("lead", "owner")))
        plan = ApprovalSimulationPlan(args["policy"], args["owner_bindings"], scripts, args["action_script"])
        ref = ArtifactRef("bundle", "1", "hash")
        fixture = EnrichmentFixture("release-fixture", "Frontier Data Access Registry",
                                    "export_scope_release_check", TARGET, LATER,
                                    EvidenceStatus.AVAILABLE, 25, response=self.attempt.response, cost_usd=0.02)
        scenario = Scenario("scenario", "1", "Export", ScenarioFamily.INSIDER_RISK, Severity.HIGH,
                            SyntheticEnvironment("bank", "Frontier", ("US",), "CISO", "CIO",
                                                 ("SOC",), ("GCS",), ("restricted",)),
                            self.case, ref, (fixture,))
        scenario_ref = scenario_reference(scenario)
        config = RunConfiguration("config", ExperimentArm.API_ONLY, RunMode.MOCK, CacheMode.COLD, 1,
                                  DecisionAccessPolicy(InitialContext.STRUCTURED_ENRICHMENT, EnrichmentAccess.PRECOMPUTED))
        spec = ExperimentSpec("run", scenario_ref, ref, ArtifactRef("config", "1", "hash"), config,
                              "workflow", "policy", NOW,
                              AnalystCostModel(tuple(AnalystRate(tier, "208000", "2080") for tier in AnalystTier)))
        experiment = ExperimentRun("run", scenario_ref, ref, spec.configuration_ref,
                                   config.arm, config.mode, config.cache_mode, 1, NOW,
                                   decisions=(self.decision,), enrichment_attempts=(self.attempt,),
                                   ended_at=NOW, terminal_outcome="triage_complete",
                                   action_gate_decisions=(self.gate(),))
        run = CorpusRun(ScenarioCorpusEntry(Path("synthetic.json"), scenario, scenario_ref),
                        ExperimentInput(spec, scenario, self.bundle),
                        TriageResult(experiment, (), (), ExperimentCost(), "triage_complete",
                                     "workflow", "policy", "analyst"))
        result = record_export_release(run, plan)
        self.assertEqual(Decimal(result.triage_result.cost.analyst_cost_usd), Decimal("3.333333333333333333333333334"))
        self.assertEqual(result.triage_result.cost.enrichment_cost_usd, "0.02")
        self.assertIsNotNone(result.action_result)
        self.assertEqual(result.triage_result.experiment_run.enrichment_attempts[-1].operation,
                         "export_scope_release_check")
        self.assertEqual(result.triage_result.stage_spans[-1].end_offset_ms, 60025)
        self.assertIs(result.triage_result.approval_simulation.release_decision.outcome,
                      ActionGateOutcome.ALLOWED)

    def test_another_service_owner_cannot_replace_the_accountable_owner(self):
        from soc_demo.approvals import ApprovalPrincipal
        from soc_demo.action_gates.export_restriction_release import evaluate_export_restriction_release
        args = self.release_args()
        owner = args["policy"].principals[-1]
        policy = replace(args["policy"], principals=(*args["policy"].principals,
                          ApprovalPrincipal("other-owner", True, "other-person", owner.grants)))
        records = (args["approval_records"][0],
                   replace(args["approval_records"][1], approver_id="other-owner"))
        self.assertIs(evaluate_export_restriction_release(**{
            **args, "policy": policy, "approval_records": records,
        }).outcome, ActionGateOutcome.BLOCKED)


    def test_plan_must_match_one_current_case_investigation_scope(self):
        for scope in (replace(self.scope, payload={"principal_id": "other", "bucket": TARGET}),
                      replace(self.scope, payload={"principal_id": "user-042", "bucket": "gs://other"}),
                      replace(self.scope, occurred_at=LATER)):
            self.assertIsNone(verified_export_plan(replace(self.case, events=(self.event, scope)),
                                                  (self.attempt,), NOW))
        self.assertIsNone(verified_export_plan(replace(self.case, events=(self.event,)),
                                              (self.attempt,), NOW))
        self.assertIsNone(verified_export_plan(replace(self.case, events=(
            self.event, self.scope, replace(self.scope, event_id="duplicate-scope"))), (self.attempt,), NOW))


    def test_release_compares_complete_plan_despite_copied_or_recomputed_digest(self):
        args = self.release_args()
        current = args["attempts"][-1]
        metadata = {**current.response, "collected_at": LATER, "synthetic": True}
        self.assertTrue(export_release_state_matches(
            args["gate"], self.case, (self.attempt, replace(current, response=metadata)), LATER, LATER))
        for key, value in (("duration_ms", 7200000), ("valid_until", "2026-11-15T13:00:00+00:00"),
                           ("reversal_method", "Use a different restoration procedure.")):
            for recompute in (False, True):
                changed = {**metadata, key: value}
                if recompute:
                    changed["plan_digest"] = export_plan_digest({
                        field: changed[field] for field in self.event.payload})
                with self.subTest(field=key, recompute=recompute):
                    self.assertFalse(export_release_state_matches(
                        args["gate"], self.case, (self.attempt, replace(current, response=changed)), LATER, LATER))
            missing = {field: value for field, value in metadata.items() if field != key}
            self.assertFalse(export_release_state_matches(
                args["gate"], self.case, (self.attempt, replace(current, response=missing)), LATER, LATER))

    def test_gate_requires_positive_plan_bound_control_results(self):
        invalid = {"binding_id": (None, ""), "policy_version": (None, ""),
                   "effective_permission": (None, False, 1, "true"),
                   "restriction_enforceable": (None, False, 1, "true"),
                   "continuity_status": (None, "failed"),
                   "preservation_status": (None, "pending"),
                   "scope_review_status": (None, "unverified")}
        for field, values in invalid.items():
            for value in values:
                payload = {**self.event.payload, field: value}
                if value is None:
                    del payload[field]
                payload["plan_digest"] = export_plan_digest(payload)
                event = replace(self.event, payload=payload)
                record = replace(self.attempt, response={**payload, "scope_state": "active"})
                with self.subTest(field=field, value=value):
                    self.assertIsNone(verified_export_plan(
                        replace(self.case, events=(event, self.scope)), (record,), NOW))

    def test_latest_registry_controls_must_remain_verified_at_gate_and_release(self):
        gate = self.gate()
        for field, value in (("binding_id", "other-binding"), ("policy_version", "policy-4"),
                             ("effective_permission", False), ("restriction_enforceable", False),
                             ("continuity_status", "failed"), ("preservation_status", "pending"),
                             ("scope_review_status", "unverified"), ("effective_permission", 1)):
            for missing in (False, True):
                response = {**self.attempt.response, field: value}
                if missing:
                    del response[field]
                latest = replace(self.attempt, attempt_id="current", attempted_at=LATER,
                                 observed_at=LATER, response=response)
                with self.subTest(field=field, missing=missing):
                    self.assertIsNone(self.gate(attempts=(self.attempt, latest),
                                               evaluated_at=LATER).approval_request)
                    release = replace(latest, operation="export_scope_release_check")
                    self.assertFalse(export_release_state_matches(
                        gate, self.case, (self.attempt, release), LATER, LATER))
