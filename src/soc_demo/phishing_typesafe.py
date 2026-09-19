"""Route unresolved TypeSafe phishing assessments through the shared SOP review."""

from __future__ import annotations

from dataclasses import replace

from .api_typesafe import TypeSafePolicyContext
from .decision_contracts import DecisionContract
from .domain import AnalystTier, DecisionRecord, EntityType, EvidenceRef
from .errors import WorkflowError
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .phishing_assessment import PHISHING_REVIEW_EVIDENCE, message_intent_scope
from .phishing_decision import phishing_decision_contract
from .sops import ResolvedSopBundle, sop_requirement_ref
from .typesafe_contract_policy import ContractTypeSafeAssessmentPolicy


PHISHING_TYPESAFE_POLICY_VERSION = "phishing-typesafe-assessment-v1"


class PhishingTypeSafeAssessmentPolicy:
    """Add message evidence references and review unresolved TypeSafe findings."""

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
            Malicious message findings include linked message and reputation records.

        Raises:
            WorkflowError: The TypeSafe context or answers are invalid.
        """
        assessment = self.assessment_policy.evaluate(context)
        decision = _bind_message_assessment_evidence(assessment.decision, context)
        question_by_id = {
            question.question_id: question for question in self.contract.questions
        }
        unresolved = tuple(
            judgment for judgment in decision.judgments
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
            message_scope = message_intent_scope(context.case.events)
            assess_message = (
                "message_assessment" in {item.question_id for item in unresolved}
                and message_scope is not None
            )
            assessment_question_id = None
            permitted_responses = ("continue_investigation", "escalate")
            evidence_refs = ()
            if assess_message:
                message_id, = message_scope
                reason = (
                    f"Tier 2 must establish intent for message {message_id} from the reviewed "
                    "case evidence and independent business context. This response resolves "
                    "message intent only; other findings remain open. " + reason
                )
                message_question = next(
                    question for question in self.contract.questions
                    if question.question_id == "message_assessment"
                )
                permitted_responses = (
                    *message_question.choices,
                    *permitted_responses,
                )
                assessment_question_id = "message_assessment"
                evidence_refs = tuple(dict.fromkeys((
                    *(EvidenceRef("event", event.event_id) for event in context.case.events),
                    *(
                        EvidenceRef("enrichment", attempt.attempt_id)
                        for attempt in context.evidence_by_step.values()
                    ),
                )))
            review_specs = (ReviewSpec(
                "phishing-assessment-review",
                reason,
                permitted_responses,
                (self.review_step,),
                requirement_refs=(self.review_requirement,),
                evidence_refs=evidence_refs,
                assessment_question_id=assessment_question_id,
            ),)
        decision = replace(
            decision,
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


def _bind_message_assessment_evidence(
    decision: DecisionRecord,
    context: TypeSafePolicyContext,
) -> DecisionRecord:
    """Bind malicious message findings to their related case and reputation records."""
    judgments = []
    for judgment in decision.judgments:
        if judgment.question_id != "message_assessment" or judgment.value != "malicious":
            judgments.append(judgment)
            continue
        refs = list(judgment.evidence_refs)
        for event in context.case.events:
            if event.event_type != "message_received":
                continue
            message_id = event.payload.get("message_id")
            recipient = event.payload.get("recipient")
            if not _identifier(message_id) or not _identifier(recipient):
                continue
            refs.append(EvidenceRef("event", event.event_id))
            related_targets = {
                entity.normalized_value
                for alert in context.case.alerts
                if alert.source_namespace == event.source_namespace
                and event.event_id in alert.event_ids
                for entity in context.case.entities
                if entity.source_namespace == alert.source_namespace
                and entity.entity_id in alert.entity_ids
                and entity.entity_type in {EntityType.URL, EntityType.FILE_HASH}
            }
            refs.extend(
                EvidenceRef("enrichment", attempt.attempt_id)
                for attempt in context.evidence_by_step.values()
                if attempt.target in related_targets
                and attempt.provider in {"Google Threat Intelligence", "VirusTotal"}
                and attempt.operation in {"url_lookup", "domain_lookup", "file_hash_lookup"}
            )
        judgments.append(replace(
            judgment, evidence_refs=tuple(dict.fromkeys(refs)),
        ))
    references = tuple(dict.fromkeys(
        (*decision.evidence_refs,
         *(ref for judgment in judgments for ref in judgment.evidence_refs))
    ))
    return replace(decision, judgments=tuple(judgments), evidence_refs=references)


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(
        character.isspace() for character in value
    )
