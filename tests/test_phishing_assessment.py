"""Verify evidence attribution, uncertainty, and costed assessment review."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from soc_demo.api_contracts import PolicyContext
from soc_demo.api_only import ApiOnlyDecisionComponent
from soc_demo.corpus_configuration import CorpusRunFactory
from soc_demo.default_enrichment import DefaultEnrichmentPlanner
from soc_demo.domain import (
    AnalystTier, EnrichmentAttempt, Entity, EntityType, Event, EvidenceRef, EvidenceStatus,
    ReviewOutcome,
)
from soc_demo.enrichment_plan import InvestigationLayer
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ReviewStep, ScriptedResolution
from soc_demo.phishing_assessment import PHISHING_ASSESSMENT_VERSION, PhishingAssessmentPolicy
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.phishing_investigation import PhishingInvestigationPlanner
from soc_demo.run_capture import capture_run
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.scenario_execution import CorpusExperimentRunner
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from test_workflow import TIMESTAMP, make_configuration, make_cost_model, make_scenario


ROOT = Path(__file__).parents[1]


def at(seconds):
    return (datetime.fromisoformat(TIMESTAMP) + timedelta(seconds=seconds)).isoformat()


def event(name, kind, seconds, **payload):
    return Event(name, "synthetic", kind, at(seconds), payload)


def with_events(context, events):
    alerts = tuple(replace(alert, event_ids=()) for alert in context.case.alerts)
    return replace(context, case=replace(context.case, alerts=alerts, events=tuple(events)))


def example_context():
    base = make_scenario().case
    case = replace(base, alerts=(replace(base.alerts[0], event_ids=(), entity_ids=()),), events=(
        event("message", "message_received", 0, message_id="M"),
        event("credentials", "credential_submitted", 1, message_id="M",
              credential_type="workforce_password"),
        event("opened", "attachment_opened", 2, message_id="M", device_id="H"),
        event("execution", "suspicious_process_execution", 3, device_id="H"),
        event("instruction", "payment_instruction_sent", 4, message_id="M", payment_id="P"),
        event("payment", "payment_prepared", 5, payment_id="P", state="prepared"),
    ), entities=(
        *base.entities, Entity("host", "synthetic", EntityType.HOST, "H", "H"),
    ))
    attempt = EnrichmentAttempt(
        "collected-payment", "fixture-payment", "Frontier Treasury System", "payment_lookup",
        "P", at(7), at(6), EvidenceStatus.AVAILABLE, 1, 1, response={"state": "prepared"},
    )
    return PolicyContext(case, {"payment": attempt}, logical_time=at(10))


def values(result):
    return {item.question_id: item.value for item in result.decision.judgments}


class PhishingAssessmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = load_sop_markdown_bundle_file(ROOT / "sops/frontier-bank/requirements.json")
        cls.catalog = SopBundleCatalog((bundle,))
        cls.resolved = cls.catalog.resolve(cls.catalog.references[0])

    def setUp(self):
        self.policy = PhishingAssessmentPolicy(
            self.resolved, review_step=ReviewStep(AnalystTier.TIER_2, 60, 144_000),
            payment_max_age_ms=10_000,
        )

    def test_correlated_observations_produce_cited_findings_not_authority(self):
        context = example_context()
        result = self.policy.evaluate(context)

        self.assertEqual(values(result), {
            "message_assessment": "undetermined", "credential_exposure": "suspected",
            "application_access_exposure": "unknown", "payload_execution": "suspected",
            "financial_exposure": "pending", "instruction_verification": "unknown",
            "privileged_access_exposure": "unknown",
        })
        cited = {item.question_id: {ref.reference_id for ref in item.evidence_refs}
                 for item in result.decision.judgments}
        self.assertEqual(cited["credential_exposure"], {"message", "credentials"})
        self.assertEqual(cited["payload_execution"], {"message", "opened", "execution"})
        self.assertEqual(cited["financial_exposure"],
                         {"instruction", "payment", "collected-payment"})
        self.assertEqual(result.action_proposals, ())
        self.assertEqual(result.review_specs[0].proposal_ids, ())
        self.assertIn("credential_exposure", result.review_specs[0].reason)
        self.assertIn("payload_execution", result.review_specs[0].reason)
        self.assertEqual(result.review_specs[0].requirement_refs,
                         (self.policy.review_requirement,))
        self.assertEqual(self.policy.plan(context.case),
                         DefaultEnrichmentPlanner().plan(context.case))
        aliased = replace(context, evidence_by_step={
            **context.evidence_by_step, "alias": context.evidence_by_step["payment"],
        })
        self.assertEqual(result, self.policy.evaluate(aliased))

    def test_routed_policy_emits_only_questions_assigned_to_api_automation(self):
        policy = PhishingAssessmentPolicy(
            self.resolved,
            review_step=ReviewStep(AnalystTier.TIER_2, 60, 144_000),
            payment_max_age_ms=10_000,
            question_ids=(
                "credential_exposure", "payload_execution", "financial_exposure",
                "instruction_verification",
            ),
        )

        result = policy.evaluate(example_context())

        self.assertEqual(set(values(result)), {
            "credential_exposure", "payload_execution", "financial_exposure",
            "instruction_verification",
        })

    def test_case_membership_reputation_and_privilege_do_not_supply_missing_attribution(self):
        context = example_context()
        events = context.case.events
        for replacements, question in (
            ({1: replace(events[1], payload={"message_id": "other", "credential_type": "secret"})},
             "credential_exposure"),
            ({1: replace(events[1], source_namespace="other")}, "credential_exposure"),
            ({1: replace(events[1], occurred_at=at(-1))}, "credential_exposure"),
            ({1: replace(events[1], occurred_at=at(11))}, "credential_exposure"),
            ({3: replace(events[3], payload={"device_id": "different"})}, "payload_execution"),
            ({3: replace(events[3], occurred_at=at(1))}, "payload_execution"),
            ({3: replace(events[3], source_namespace="other")}, "payload_execution"),
            ({2: replace(events[2], payload={"message_id": "other", "device_id": "H"})},
             "payload_execution"),
        ):
            with self.subTest(question=question, changes=replacements):
                changed = with_events(context, (replacements.get(index, item)
                                                for index, item in enumerate(events)))
                self.assertEqual(values(self.policy.evaluate(changed))[question], "unknown")

        bare = with_events(context, (
            event("consent", "application_consent_granted", 1,
                  application_id="app", scope="cloud.admin"),
            event("verification", "out_of_band_supplier_verification", 1,
                  supplier_contact="trusted-record", supplier_confirmed_no_instruction=True),
        ))
        base = context.evidence_by_step["payment"]
        attempts = {
            "url": replace(base, attempt_id="url", provider="Google Threat Intelligence",
                           operation="url_lookup", target=context.case.entities[0].normalized_value,
                           response={"verdict": "malicious"}),
            "identity": replace(base, attempt_id="identity", provider="Frontier Identity Directory",
                                operation="user_lookup", target="user",
                                response={"privileged": True}),
        }
        result = self.policy.evaluate(replace(bare, evidence_by_step=attempts))
        self.assertEqual(set(values(result).values()), {"unknown", "undetermined"})
        self.assertEqual(result.action_proposals, ())
        with self.assertRaisesRegex(WorkflowError, "logical_time"):
            self.policy.evaluate(replace(context, logical_time=None))

    def test_tier_two_message_intent_review_is_scoped_and_carries_case_evidence(self):
        context = example_context()
        events = tuple(
            replace(item, payload={**item.payload, "recipient": "user-1"})
            if item.event_id == "message" else item
            for item in context.case.events
        )
        context = with_events(context, events)

        result = self.policy.evaluate(context)

        review, = result.review_specs
        self.assertEqual(review.assessment_question_id, "message_assessment")
        self.assertEqual(review.permitted_responses[:4], (
            "malicious", "legitimate", "unwanted", "undetermined",
        ))
        self.assertEqual(
            set(review.evidence_refs),
            {EvidenceRef("event", item.event_id) for item in context.case.events}
            | {EvidenceRef("enrichment", "collected-payment")},
        )
        self.assertIn("message M", review.reason)
        self.assertIn("other findings remain open", review.reason)

        multiple_messages = with_events(context, (
            *context.case.events,
            event("second-message", "message_received", 0,
                  message_id="M-2", recipient="user-2"),
        ))
        broad_review, = self.policy.evaluate(multiple_messages).review_specs
        self.assertIsNone(broad_review.assessment_question_id)
        self.assertEqual(broad_review.permitted_responses, (
            "continue_investigation", "escalate",
        ))

    def test_payment_state_requires_linked_fresh_collected_and_consistent_evidence(self):
        context = example_context()
        base = context.evidence_by_step["payment"]
        for change in (
            {"provider": "untrusted"}, {"operation": "other"}, {"target": "other"},
            {"evidence_status": EvidenceStatus.STALE}, {"evidence_status": EvidenceStatus.MISSING},
            {"evidence_status": EvidenceStatus.UNAVAILABLE}, {"error_code": "timeout"},
            {"observed_at": at(-1)}, {"observed_at": at(11)}, {"attempted_at": at(11)},
            {"attempted_at": at(5)},
            {"response": None}, {"response": {"state": ["sent"]}},
        ):
            with self.subTest(change=change):
                changed = replace(context, evidence_by_step={"payment": replace(base, **change)})
                self.assertEqual(values(self.policy.evaluate(changed))["financial_exposure"],
                                 "unknown")
        missing_link = with_events(context, (item for item in context.case.events
                                            if item.event_id != "instruction"))
        self.assertEqual(values(self.policy.evaluate(missing_link))["financial_exposure"],
                         "unknown")
        self.assertEqual(values(self.policy.evaluate(replace(context, evidence_by_step={})))
                         ["financial_exposure"], "unknown")
        self.assertEqual(values(self.policy.evaluate(replace(context, logical_time=at(16))))
                         ["financial_exposure"], "pending")
        self.assertEqual(values(self.policy.evaluate(replace(context, logical_time=at(16.001))))
                         ["financial_exposure"], "unknown")
        newer = replace(base, attempt_id="newer", attempted_at=at(9), observed_at=at(8),
                        response={"state": "sent"})
        progressing = replace(context, evidence_by_step={"old": base, "new": newer})
        self.assertEqual(values(self.policy.evaluate(progressing))["financial_exposure"], "sent")
        for conflict in (
            replace(newer, observed_at=base.observed_at),
            replace(newer, evidence_status=EvidenceStatus.UNAVAILABLE),
        ):
            conflicting = replace(context, evidence_by_step={"old": base, "new": conflict})
            self.assertEqual(values(self.policy.evaluate(conflicting))["financial_exposure"],
                             "unknown")
        multiple = with_events(context, (*context.case.events,
            event("instruction-Q", "payment_instruction_sent", 4, message_id="N", payment_id="Q"),
        ))
        multiple = replace(multiple, evidence_by_step={
            "P": base, "Q": replace(newer, target="Q"),
        })
        self.assertEqual(values(self.policy.evaluate(multiple))["financial_exposure"], "unknown")
        for conflicting_event in (
            event("new-state", "payment_rejected", 8, payment_id="P", state="rejected"),
            event("unknown-state", "payment_reconciled", 8, payment_id="P", state="returned"),
            event("prior-sent", "payment_sent", 5, payment_id="P", state="sent"),
            event("inconsistent", "payment_sent", 8, payment_id="P", state="prepared"),
        ):
            with self.subTest(event=conflicting_event.event_id):
                conflict = with_events(context, (*context.case.events, conflicting_event))
                self.assertEqual(values(self.policy.evaluate(conflict))["financial_exposure"],
                                 "unknown")
        regression = replace(context, evidence_by_step={
            "old": replace(base, attempt_id="prior-sent", observed_at=at(5),
                           response={"state": "sent"}), "current": base,
        })
        self.assertEqual(values(self.policy.evaluate(regression))["financial_exposure"], "unknown")

    def test_corpus_runs_record_assessment_time_review_cost_and_unresolved_findings(self):
        entries = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").entries
        policy = PhishingAssessmentPolicy(
            self.resolved, review_step=self.policy.review_step, payment_max_age_ms=3_600_000,
        )
        factory = CorpusRunFactory(
            run_group="assessment-test", configuration=replace(make_configuration(), settings={
                "phishing_assessment": {"payment_max_age_ms": policy.payment_max_age_ms},
            }),
            configuration_version="1", trial_index=0, workflow_version="assessment-workflow-v1",
            policy_version=PHISHING_ASSESSMENT_VERSION, analyst_cost_model=make_cost_model(),
            review_timing=tuple(ReviewStep(tier, 100, 144_000) for tier in AnalystTier),
            analyst_version="assessment-review-v1", analyst_responses={
                entry.scenario.scenario_id: {
                    "phishing-assessment-review-tier_2": ScriptedResolution(
                        ReviewOutcome.ESCALATED, "continue_investigation",
                    ),
                    "phishing-message-assessment-review-tier_2": ScriptedResolution(
                        ReviewOutcome.ESCALATED, "continue_investigation",
                    )
                } for entry in entries
            }, policy_latency_ms=10, cache_latency_ms=5,
            decision_contract=phishing_decision_contract(),
        )
        component = ApiOnlyDecisionComponent(policy, investigation_layers=(
            InvestigationLayer("phishing", PhishingInvestigationPlanner(), 12),
        ))
        runs = CorpusExperimentRunner(sop_catalog=self.catalog).run(
            entries, factory, lambda inputs: component, factory.analyst_for,
        )
        for run in runs:
            with self.subTest(scenario=run.entry.scenario.scenario_id):
                result = run.triage_result
                self.assertIsNone(result.failure)
                self.assertEqual(result.status, "pending_review")
                self.assertEqual(result.cost.analyst_cost_usd, "3")
                self.assertEqual(result.experiment_run.action_proposals, ())
                decision = result.experiment_run.decisions[0]
                if run.entry.path.name == "bec-sent.json":
                    self.assertEqual(next(item.value for item in decision.judgments
                                          if item.question_id == "financial_exposure"), "sent")
                span = next(item for item in result.stage_spans if item.kind == "policy_evaluation")
                self.assertEqual(datetime.fromisoformat(decision.created_at),
                                 datetime.fromisoformat(run.experiment_input.spec.started_at)
                                 + timedelta(milliseconds=span.start_offset_ms))
                review = result.experiment_run.review_requests[0]
                self.assertEqual(review.analyst_tier, AnalystTier.TIER_2)
                self.assertEqual(review.queue_delay_ms, 100)
                snapshot = capture_run(run.experiment_input, result)
                self.assertEqual(snapshot.metrics.cost.analyst_cost_usd, "3")
                self.assertTrue(snapshot.to_dict()["triage_result"]["experiment_run"]
                                ["decisions"][0]["abstained"])


if __name__ == "__main__":
    unittest.main()
