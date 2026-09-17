import json
import unittest
from dataclasses import replace

from soc_demo.api_contracts import PolicyContext, validate_policy_evidence
from soc_demo.api_llm_typesafe import TypeSafeValidationContext
from soc_demo.api_typesafe import TypeSafePolicyContext
from soc_demo.demo_phishing import (
    PHISHING_TIMESTAMP,
    PhishingPolicy,
    PhishingTypeSafePolicy,
    PhishingValidationPolicy,
    load_phishing_example,
)
from soc_demo.domain import (
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    EnrichmentAttempt,
    EvidenceStatus,
    to_dict,
)
from soc_demo.experiment import PolicyResult, ReviewStep
from soc_demo.llm_decision import parse_decision
from soc_demo.models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
)
from soc_demo.sops import sop_requirement_ref
from soc_demo.typesafe import (
    ChoiceAnswer,
    NoulAnswer,
    NoulQuestion,
    TypeSafeRequest,
    TypeSafeResponse,
    TypeSafeUsage,
)


class PhishingFixtureTests(unittest.TestCase):
    def setUp(self):
        self.scenario, self.resolved = load_phishing_example()
        self.policy = PhishingPolicy(self.resolved)
        fixture = self.scenario.enrichment_fixtures[0]
        self.attempt = EnrichmentAttempt(
            attempt_id="attempt-demo-url",
            fixture_id=fixture.fixture_id,
            provider=fixture.provider,
            operation=fixture.operation,
            target=fixture.target,
            attempted_at=PHISHING_TIMESTAMP,
            observed_at=fixture.observed_at,
            evidence_status=fixture.evidence_status,
            attempt_number=1,
            simulated_latency_ms=fixture.modeled_latency_ms,
            response=fixture.response,
        )
        self.step_id = self.policy.plan(self.scenario.case)[0].step_id
        self.evidence = {self.step_id: self.attempt}

    def response(self, answers):
        return TypeSafeResponse(
            "call-demo", "response-demo", "scripted-typesafe", answers,
            TypeSafeUsage(0, 0), PHISHING_TIMESTAMP,
        )

    def candidate(self):
        output = self.policy.scripted_output(self.scenario.case)
        normalized = NormalizedJsonOutput(output, json.dumps(output))
        response = ModelResponse(
            call_id="llm-demo",
            response_id="llm-response-demo",
            provider="scripted",
            model="scripted-llm",
            status=ModelResponseStatus.COMPLETED,
            output_text=json.dumps(output),
            normalized_output=normalized,
            tool_calls=(),
            usage=ModelUsage(0, 0),
            received_at=PHISHING_TIMESTAMP,
        )
        parsed = parse_decision(normalized, "demo-run", response, self.scenario, ())
        return PolicyResult(parsed.decision, parsed.action_proposals, parsed.review_specs)

    def validation_context(self, candidate=None, answers=None, state=None):
        candidate = candidate or self.candidate()
        if state is None:
            state = {
                "case": to_dict(self.scenario.case),
                "enrichment": {self.step_id: to_dict(self.attempt)},
                "sop": to_dict(self.resolved),
                "candidate": to_dict(candidate),
            }
        request = TypeSafeRequest(
            "demo-run", "call-demo", "scripted-typesafe", state,
            {"sop_compliant": NoulQuestion("Check the fixture gate.")}, PHISHING_TIMESTAMP,
        )
        return TypeSafeValidationContext(
            candidate, request,
            self.response(answers if answers is not None else {"sop_compliant": NoulAnswer(1)}),
            PHISHING_TIMESTAMP,
        )

    def assert_abstained(self, result):
        self.assertTrue(result.decision.abstained)
        self.assertEqual(result.decision.proposed_action_ids, ())
        self.assertEqual(result.action_proposals, ())
        self.assertEqual(result.review_specs, ())

    def test_packaged_sop_connects_parent_approval_to_the_review(self):
        scenario, resolved = self.scenario, self.resolved
        self.assertEqual(scenario.sop_bundle_ref, ArtifactRef(
            resolved.bundle.bundle_id, resolved.bundle.version,
            resolved.bundle.content_hash,
        ))
        self.assertIn(resolved.bundle.parent_bundle_ref, resolved.inherited_bundle_refs)
        approval = next(
            requirement for requirement in resolved.requirements
            if requirement.kind.value == "approval"
        )
        self.assertNotIn(approval, resolved.bundle.requirements)
        result = self.policy.evaluate(PolicyContext(scenario.case, self.evidence))
        self.assertIn(
            sop_requirement_ref(approval, resolved.bundle),
            result.review_specs[0].requirement_refs,
        )

    def test_positive_evidence_proposes_one_approval_gate(self):
        result = self.policy.evaluate(PolicyContext(self.scenario.case, self.evidence))
        validate_policy_evidence(result, self.scenario.case, (self.attempt,))
        self.assertFalse(result.decision.abstained)
        proposal, = result.action_proposals
        self.assertEqual(proposal.action_name, "block_url")
        self.assertEqual(proposal.target, self.attempt.target)
        self.assertEqual(proposal.risk, ActionRisk.HIGH)
        self.assertIs(proposal.requires_approval, True)
        review, = result.review_specs
        self.assertEqual(tuple(step.tier for step in review.steps), (AnalystTier.TIER_2,))
        self.assertEqual(review.proposal_ids, (proposal.proposal_id,))
        self.assertEqual(review.permitted_responses, ("approve", "reject"))
        self.assertEqual(review.requirement_refs, (
            self.policy.requirement_refs["general-tier2-approval"],
        ))

    def test_missing_unavailable_and_unexpected_evidence_abstains(self):
        changes = [
            {"evidence_status": status} for status in EvidenceStatus
            if status is not EvidenceStatus.AVAILABLE
        ] + [
            {"response": None}, {"response": {}}, {"response": {"reputation": "benign"}},
            {"response": {"reputation": True}}, {"response": {"reputation": ["malicious"]}},
            {"provider": "unexpected"}, {"operation": "file_lookup"},
            {"target": "https://example.invalid/other"}, {"fixture_id": "other-fixture"},
            {"error_code": "partial-result"},
        ]
        evidence_cases = [{}, {"wrong-step": self.attempt}, {
            self.step_id: self.attempt, "extra-step": self.attempt,
        }]
        evidence_cases.extend({self.step_id: replace(self.attempt, **change)} for change in changes)
        for evidence in evidence_cases:
            with self.subTest(evidence=evidence):
                result = self.policy.evaluate(PolicyContext(self.scenario.case, evidence))
                self.assert_abstained(result)

    def test_unexpected_case_has_no_lookup_or_proposal(self):
        entity = replace(self.scenario.case.entities[0], normalized_value="https://other.invalid/")
        case = replace(self.scenario.case, entities=(entity,))
        self.assertEqual(self.policy.plan(case), ())
        self.assert_abstained(self.policy.evaluate(PolicyContext(case, self.evidence)))
        self.assertTrue(self.policy.scripted_output(case)["abstained"])

    def test_typesafe_requires_exact_affirmative_and_evidence(self):
        policy = PhishingTypeSafePolicy(self.policy)
        for answers in (
            {"other": NoulAnswer(1)}, {"is_malicious": NoulAnswer(0)},
            {"is_malicious": NoulAnswer(0.999)},
            {"is_malicious": ChoiceAnswer("yes", {"yes": 1}, 1)},
        ):
            with self.subTest(answers=answers):
                self.assert_abstained(policy.evaluate(TypeSafePolicyContext(
                    self.scenario.case, self.evidence, self.response(answers),
                )))
        response = self.response({"is_malicious": NoulAnswer(1)})
        missing = TypeSafePolicyContext(self.scenario.case, {}, response)
        self.assert_abstained(policy.evaluate(missing))
        result = policy.evaluate(TypeSafePolicyContext(self.scenario.case, self.evidence, response))
        expected = self.policy.evaluate(PolicyContext(self.scenario.case, self.evidence))
        self.assertEqual(result, expected)

    def test_validation_rejects_omitted_approval_gate(self):
        candidate = self.candidate()
        ungated = replace(
            candidate,
            action_proposals=(replace(candidate.action_proposals[0], requires_approval=False),),
            review_specs=(),
        )
        self.assert_abstained(PhishingValidationPolicy(self.policy).evaluate(
            self.validation_context(candidate=ungated),
        ))

    def test_validation_rejects_wrong_proposal_or_review(self):
        candidate = self.candidate()
        proposal, = candidate.action_proposals
        review, = candidate.review_specs
        candidates = [
            replace(candidate, action_proposals=(replace(proposal, **change),))
            for change in (
                {"requires_approval": False}, {"risk": ActionRisk.LOW},
                {"target": "https://other.invalid/"}, {"action_name": "isolate_host"},
            )
        ] + [
            replace(candidate, review_specs=(replace(review, **change),))
            for change in (
                {"requirement_refs": ()}, {"permitted_responses": ("approve",)},
                {"steps": (ReviewStep(AnalystTier.TIER_1, 60_000, 120_000),)},
                {"steps": (ReviewStep(AnalystTier.TIER_2, 1, 2),)},
                {"requirement_refs": (ArtifactRef("invented", "1.0", "fake"),)},
            )
        ]
        for changed in candidates:
            with self.subTest(candidate=changed):
                self.assert_abstained(PhishingValidationPolicy(self.policy).evaluate(
                    self.validation_context(candidate=changed),
                ))

    def test_validation_rejects_missing_false_or_wrong_answer(self):
        for answers in (
            {"other": NoulAnswer(1)}, {"sop_compliant": NoulAnswer(0)},
            {"sop_compliant": NoulAnswer(0.999)},
            {"sop_compliant": ChoiceAnswer("yes", {"yes": 1}, 1)},
        ):
            with self.subTest(answers=answers):
                self.assert_abstained(PhishingValidationPolicy(self.policy).evaluate(
                    self.validation_context(answers=answers),
                ))

    def test_validation_rejects_missing_malformed_or_nonmalicious_evidence(self):
        context = self.validation_context()
        for state in (
            "unexpected", [], {}, {**context.request.state, "enrichment": {}},
            {**context.request.state, "enrichment": {self.step_id: {
                **to_dict(self.attempt), "response": {"reputation": "benign"},
            }}},
        ):
            with self.subTest(state=state):
                self.assert_abstained(PhishingValidationPolicy(self.policy).evaluate(
                    self.validation_context(state=state),
                ))


if __name__ == "__main__":
    unittest.main()
