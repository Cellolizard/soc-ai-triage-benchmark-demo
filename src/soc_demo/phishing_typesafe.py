"""Route unresolved TypeSafe phishing assessments through the shared SOP review."""

from __future__ import annotations

from dataclasses import replace

from .api_typesafe import TypeSafePolicyContext
from .decision_contracts import DecisionContract
from .domain import AnalystTier
from .errors import WorkflowError
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .phishing_assessment import PHISHING_REVIEW_EVIDENCE
from .phishing_decision import phishing_decision_contract
from .sops import ResolvedSopBundle, sop_requirement_ref
from .typesafe_contract_policy import ContractTypeSafeAssessmentPolicy


PHISHING_TYPESAFE_POLICY_VERSION = "phishing-typesafe-assessment-v1"


class PhishingTypeSafeAssessmentPolicy:
    """Add the phishing Tier 2 review required for unresolved findings."""

    version = PHISHING_TYPESAFE_POLICY_VERSION

    def __init__(
        self,
        resolved_sop: ResolvedSopBundle,
        *,
        review_step: ReviewStep,
    ) -> None:
        """Configure question-specific review under the resolved phishing SOP.

        Args:
            resolved_sop: Phishing SOP bundle with inherited requirements.
            review_step: Explicit Tier 2 queue and handling durations.

        Raises:
            WorkflowError: The SOP or review step does not meet policy requirements.
        """
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise WorkflowError("resolved_sop must be a ResolvedSopBundle value")
        if not isinstance(review_step, ReviewStep) or review_step.tier is not AnalystTier.TIER_2:
            raise WorkflowError("phishing assessment review requires an explicit Tier 2 ReviewStep")
        requirement = next((
            item for item in resolved_sop.requirements
            if item.requirement_id == "PH-ID-07"
        ), None)
        if requirement is None:
            raise WorkflowError("phishing assessment policy requires PH-ID-07 in the resolved SOP")
        self.contract: DecisionContract = phishing_decision_contract()
        if not {
            question.question_id for question in self.contract.questions
        }.issubset(PHISHING_REVIEW_EVIDENCE):
            raise WorkflowError("phishing review evidence must cover every contract question")
        self.assessment_policy = ContractTypeSafeAssessmentPolicy(self.contract)
        self.review_requirement = sop_requirement_ref(requirement, resolved_sop.bundle)
        self.review_step = review_step

    def evaluate(self, context: TypeSafePolicyContext) -> PolicyResult:
        """Return the assessment and request Tier 2 review for unresolved findings.

        Args:
            context: Case evidence and the validated TypeSafe response.

        Returns:
            A normalized assessment with an optional SOP-linked review request.

        Raises:
            WorkflowError: The TypeSafe context or answers are invalid.
        """
        assessment = self.assessment_policy.evaluate(context)
        question_by_id = {
            question.question_id: question for question in self.contract.questions
        }
        unresolved = tuple(
            judgment for judgment in assessment.decision.judgments
            if judgment.value in {
                question_by_id[judgment.question_id].uncertain_value,
                "suspected",
            }
        )
        review_specs = ()
        if unresolved:
            reason = "Tier 2 review: " + " ".join(
                f"{judgment.question_id}: {PHISHING_REVIEW_EVIDENCE[judgment.question_id]} "
                f"TypeSafe assessment: {judgment.value}."
                for judgment in unresolved
            )
            review_specs = (ReviewSpec(
                "phishing-assessment-review",
                reason,
                ("continue_investigation", "escalate"),
                (self.review_step,),
                requirement_refs=(self.review_requirement,),
            ),)
        decision = replace(
            assessment.decision,
            abstained=bool(unresolved),
            escalated=bool(unresolved),
        )
        return PolicyResult(
            decision,
            action_proposals=assessment.action_proposals,
            review_specs=review_specs,
            matched_rule_ids=assessment.matched_rule_ids,
            sop_requirement_refs=(self.review_requirement,),
        )
