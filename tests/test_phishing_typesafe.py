"""Verify SOP-linked review routing for TypeSafe phishing assessments."""

import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.api_typesafe import TypeSafePolicyContext
from soc_demo.domain import AnalystTier, Event, EvidenceRef
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ReviewStep
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.phishing_typesafe import PhishingTypeSafeAssessmentPolicy
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from soc_demo.typesafe import ChoiceAnswer, TypeSafeResponse, TypeSafeUsage
from test_workflow import TIMESTAMP, make_scenario


ROOT = Path(__file__).parents[1]


def make_response(changed_values=None):
    contract = phishing_decision_contract()
    changed_values = changed_values or {}
    answers = {}
    for question in contract.questions:
        value = changed_values.get(
            question.question_id,
            next(
                choice for choice in question.choices
                if choice not in {question.uncertain_value, "suspected"}
            ),
        )
        answers[question.question_id] = ChoiceAnswer(
            value,
            {choice: float(choice == value) for choice in question.choices},
            1,
        )
    return TypeSafeResponse(
        call_id="typesafe-primary-decision",
        response_id="response-typesafe-phishing",
        model="jev-test",
        answers=answers,
        usage=TypeSafeUsage(input_tokens=120, output_tokens=60),
        received_at=TIMESTAMP,
    )


class PhishingTypeSafeAssessmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = load_sop_markdown_bundle_file(ROOT / "sops/frontier-bank/requirements.json")
        catalog = SopBundleCatalog((bundle,))
        cls.resolved_sop = catalog.resolve(catalog.references[0])

    def setUp(self):
        self.review_step = ReviewStep(AnalystTier.TIER_2, 60, 144_000)
        self.policy = PhishingTypeSafeAssessmentPolicy(
            self.resolved_sop,
            review_step=self.review_step,
        )

    def evaluate(self, response):
        scenario = make_scenario()
        return self.policy.evaluate(TypeSafePolicyContext(
            case=scenario.case,
            evidence_by_step={},
            response=response,
        ))

    def test_unique_message_intent_review_can_finalize_the_contract_finding(self):
        scenario = make_scenario()
        message = Event(
            event_id="event-message-received",
            source_namespace="google-workspace-lab",
            event_type="message_received",
            occurred_at=TIMESTAMP,
            payload={"message_id": "message-1", "recipient": "analyst@frontier.example"},
        )
        alert, = scenario.case.alerts
        case = replace(
            scenario.case,
            alerts=(replace(alert, event_ids=(*alert.event_ids, message.event_id)),),
            events=(*scenario.case.events, message),
        )

        result = self.policy.evaluate(TypeSafePolicyContext(
            case=case,
            evidence_by_step={},
            response=make_response({"message_assessment": "undetermined"}),
        ))

        review, = result.review_specs
        self.assertEqual(review.assessment_question_id, "message_assessment")
        self.assertEqual(
            review.permitted_responses,
            (
                "malicious", "legitimate", "unwanted", "undetermined",
                "continue_investigation", "escalate",
            ),
        )
        self.assertIn("message-1", review.reason)
        self.assertIn(EvidenceRef("event", message.event_id), review.evidence_refs)

    def test_message_intent_review_stays_open_when_recipient_scope_is_ambiguous(self):
        scenario = make_scenario()
        messages = tuple(Event(
            event_id=f"event-message-received-{index}",
            source_namespace="google-workspace-lab",
            event_type="message_received",
            occurred_at=TIMESTAMP,
            payload={"message_id": "message-1", "recipient": recipient},
        ) for index, recipient in enumerate((
            "analyst@frontier.example", "shared@frontier.example",
        )))
        alert, = scenario.case.alerts
        case = replace(
            scenario.case,
            alerts=(replace(alert, event_ids=(*alert.event_ids,
                                               *(item.event_id for item in messages))),),
            events=(*scenario.case.events, *messages),
        )

        result = self.policy.evaluate(TypeSafePolicyContext(
            case=case,
            evidence_by_step={},
            response=make_response({"message_assessment": "undetermined"}),
        ))

        review, = result.review_specs
        self.assertIsNone(review.assessment_question_id)
        self.assertEqual(review.permitted_responses, ("continue_investigation", "escalate"))

    def test_unresolved_findings_request_question_specific_tier_2_review(self):
        result = self.evaluate(make_response({
            "credential_exposure": "suspected",
            "payload_execution": "unknown",
        }))

        self.assertTrue(result.decision.abstained)
        self.assertTrue(result.decision.escalated)
        self.assertEqual(result.action_proposals, ())
        review, = result.review_specs
        self.assertEqual(review.steps, (self.review_step,))
        self.assertEqual(review.permitted_responses, ("continue_investigation", "escalate"))
        self.assertEqual(
            review.requirement_refs,
            (self.policy.review_requirement,),
        )
        self.assertEqual(review.review_id, "phishing-assessment-review")
        self.assertIn("credential_exposure", review.reason)
        self.assertIn("payload_execution", review.reason)
        self.assertIn("Tier 2", review.reason)
        self.assertIn("Identify the access material", review.reason)
        self.assertIn("Correlate the artifact", review.reason)
        self.assertEqual(result.sop_requirement_refs, (self.policy.review_requirement,))

    def test_conclusive_findings_do_not_create_assessment_review(self):
        result = self.evaluate(make_response())

        self.assertFalse(result.decision.abstained)
        self.assertFalse(result.decision.escalated)
        self.assertEqual(result.action_proposals, ())
        self.assertEqual(result.review_specs, ())

    def test_policy_requires_tier_2_and_the_phishing_review_requirement(self):
        with self.assertRaisesRegex(WorkflowError, "Tier 2"):
            PhishingTypeSafeAssessmentPolicy(
                self.resolved_sop,
                review_step=ReviewStep(AnalystTier.TIER_1, 60, 144_000),
            )

        without_requirement = replace(
            self.resolved_sop,
            requirements=tuple(
                item for item in self.resolved_sop.requirements
                if item.requirement_id != "PH-ID-07"
            ),
        )
        with self.assertRaisesRegex(WorkflowError, "PH-ID-07"):
            PhishingTypeSafeAssessmentPolicy(
                without_requirement,
                review_step=self.review_step,
            )


if __name__ == "__main__":
    unittest.main()
