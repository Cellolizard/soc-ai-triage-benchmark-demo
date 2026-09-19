"""Assess bounded phishing evidence and request review of unresolved questions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta

from .api_contracts import PolicyContext
from .decision_contracts import DecisionContract
from .default_enrichment import DefaultEnrichmentPlanner
from .domain import (
    AnalystTier, ArtifactRef, Case, DecisionRecord, EnrichmentAttempt, EntityType,
    EvidenceRef, EvidenceStatus, Judgment,
)
from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .instruction_verification import (
    InstructionVerificationPolicy, assess_instruction_verification,
)
from .phishing_decision import phishing_decision_contract
from .sops import ResolvedSopBundle, sop_requirement_ref


PHISHING_ASSESSMENT_VERSION = "phishing-assessment-v3"
_PAYMENT_EVENT_STATES = {
    "payment_requested": "requested", "payment_prepared": "prepared",
    "payment_approved": "approved", "payment_queued": "queued", "payment_sent": "sent",
    "payment_settled": "settled", "payment_rejected": "rejected",
}
_INSTRUCTION_EVENTS = {"beneficiary_change_request", "payment_instruction_sent"}
_PAYMENT_STATES = {
    "requested": "pending", "prepared": "pending", "approved": "pending", "queued": "pending",
    "sent": "sent", "settled": "sent", "rejected": "rejected",
}
PHISHING_REVIEW_EVIDENCE = {
    "message_assessment": "Preserve and assess message content and independent business context.",
    "credential_exposure": "Identify the access material, its destination, and affected user.",
    "application_access_exposure": "Link grants and tokens to the user and verify authorization.",
    "payload_execution": "Correlate the artifact with device and process-lineage evidence.",
    "financial_exposure": "Link each instruction to a payment and obtain current Treasury state.",
    "instruction_verification": "Obtain scoped recorded sign-offs and confirm reviewed scope.",
    "privileged_access_exposure": "Link exposed access to its principal, privileges, and services.",
}


class PhishingAssessmentPolicy:
    """Apply conservative rules to trusted synthetic observations, not expert labels.

    The policy assesses exposure without selecting response actions. Event types
    describe normalized observations; raw message text and alert tags are not
    interpreted as instructions or authoritative findings.
    """

    version = PHISHING_ASSESSMENT_VERSION

    def __init__(
        self,
        resolved_sop: ResolvedSopBundle,
        *,
        review_step: ReviewStep,
        payment_max_age_ms: int,
        instruction_verification: InstructionVerificationPolicy | None = None,
        question_ids: tuple[str, ...] | None = None,
    ) -> None:
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise WorkflowError("resolved_sop must be a ResolvedSopBundle value")
        if not isinstance(review_step, ReviewStep) or review_step.tier is not AnalystTier.TIER_2:
            raise WorkflowError("assessment review requires an explicit Tier 2 ReviewStep")
        if type(payment_max_age_ms) is not int or payment_max_age_ms < 0:
            raise WorkflowError("payment_max_age_ms must be a non-negative integer")
        requirement = next((item for item in resolved_sop.requirements
                            if item.requirement_id == "PH-ID-07"), None)
        if requirement is None:
            raise WorkflowError("assessment policy requires PH-ID-07 in the resolved SOP")
        self.review_requirement = sop_requirement_ref(requirement, resolved_sop.bundle)
        self.review_step = review_step
        self.payment_max_age_ms = payment_max_age_ms
        self.contract = phishing_decision_contract()
        self.assessment_contract = (
            self.contract if question_ids is None
            else self.contract.select_questions(question_ids)
        )
        self.question_ids = tuple(
            question.question_id for question in self.assessment_contract.questions
        )
        if instruction_verification is not None:
            if not isinstance(instruction_verification, InstructionVerificationPolicy):
                raise WorkflowError(
                    "instruction_verification must be an InstructionVerificationPolicy"
                )
            if not {"IR-GOV-02", "PH-ID-03", "BF-ID-03"}.issubset({
                item.requirement_id for item in resolved_sop.requirements
            }):
                raise WorkflowError(
                    "instruction verification requires IR-GOV-02, PH-ID-03, BF-ID-03"
                )
            self.version = (
                f"{PHISHING_ASSESSMENT_VERSION}:{instruction_verification.reference.content_hash}"
            )
        self.instruction_verification = instruction_verification

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Use the shared default pass; investigation layers are configured separately."""
        return DefaultEnrichmentPlanner().plan(case)

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Return cited findings and an explicit review for remaining uncertainty."""
        if not isinstance(context, PolicyContext) or context.logical_time is None:
            raise WorkflowError("assessment requires PolicyContext with logical_time")
        now = _time(context.logical_time)
        attempts = _unique_attempts(context)
        events = tuple(event for event in context.case.events if _time(event.occurred_at) <= now)
        requested = set(self.question_ids)
        messages = {}
        if requested.intersection({"credential_exposure", "payload_execution"}):
            for event in events:
                message_id = event.payload.get("message_id")
                if event.event_type == "message_received" and _identifier(message_id):
                    messages.setdefault((event.source_namespace, message_id), []).append(event)
        findings = {
            question.question_id: (question.uncertain_value, ())
            for question in self.assessment_contract.questions
        }
        if "credential_exposure" in requested:
            findings["credential_exposure"] = _credential_exposure(events, messages)
        if "payload_execution" in requested:
            findings["payload_execution"] = _payload_execution(events, messages, context.case)
        if "financial_exposure" in requested:
            findings["financial_exposure"] = _financial_exposure(
                events, attempts, now, self.payment_max_age_ms
            )
        instructions = None
        if "instruction_verification" in requested:
            instructions = assess_instruction_verification(
                events, now, self.instruction_verification
            )
            findings["instruction_verification"] = (
                instructions.value, instructions.evidence_refs
            )
        judgments = tuple(Judgment(
            f"assessment-{context.case.case_id}-{question.question_id}", question.question_id,
            findings[question.question_id][0], self.version, context.logical_time,
            evidence_refs=findings[question.question_id][1],
            event_findings=(
                instructions.findings
                if question.question_id == "instruction_verification" and instructions
                else ()
            ),
        ) for question in self.assessment_contract.questions)
        question_by_id = {
            question.question_id: question for question in self.assessment_contract.questions
        }
        unresolved = tuple(item.question_id for item in judgments
                           if item.value in {
                               question_by_id[item.question_id].uncertain_value, "suspected",
                           } or (
                               item.question_id == "instruction_verification"
                               and instructions is not None and instructions.unresolved
                           ))
        decision = DecisionRecord(
            f"assessment-{context.case.case_id}", self.version, context.logical_time,
            judgments=judgments,
            evidence_refs=_refs(ref for item in judgments for ref in item.evidence_refs),
            abstained=bool(unresolved), escalated=bool(unresolved),
        )
        self.assessment_contract.validate(decision, context.case, attempts)
        review = phishing_assessment_review(
            decision,
            context.case,
            attempts,
            self.assessment_contract,
            self.review_step,
            self.review_requirement,
            context.logical_time,
        )
        reviews = (review,) if review is not None else ()
        return PolicyResult(
            decision, review_specs=reviews, sop_requirement_refs=(self.review_requirement,),
        )

    def finalize_routed(
        self,
        decision: DecisionRecord,
        context: PolicyContext,
    ) -> PolicyResult:
        """Validate routed findings and create one shared Tier 2 review if needed."""
        if not isinstance(context, PolicyContext) or context.logical_time is None:
            raise WorkflowError("routed finalization requires a timed PolicyContext")
        attempts = _unique_attempts(context)
        decision = _bind_message_assessment_evidence(decision, context, attempts)
        self.contract.validate(decision, context.case, attempts)
        review = phishing_assessment_review(
            decision,
            context.case,
            attempts,
            self.contract,
            self.review_step,
            self.review_requirement,
            context.logical_time,
        )
        return PolicyResult(
            decision,
            review_specs=(review,) if review is not None else (),
            sop_requirement_refs=(self.review_requirement,),
        )


def _bind_message_assessment_evidence(
    decision: DecisionRecord,
    context: PolicyContext,
    attempts: tuple[EnrichmentAttempt, ...],
) -> DecisionRecord:
    """Attach observed message and reputation records to malicious findings."""
    if not isinstance(decision, DecisionRecord):
        raise WorkflowError("routed finalization requires a DecisionRecord")
    if decision.created_at != context.logical_time:
        raise WorkflowError("decision time must match the finalization context")
    judgments = []
    for judgment in decision.judgments:
        if judgment.question_id != "message_assessment" or judgment.value != "malicious":
            judgments.append(judgment)
            continue
        refs = list(judgment.evidence_refs)
        for event in context.case.events:
            message_id = event.payload.get("message_id")
            recipient = event.payload.get("recipient")
            if (
                event.event_type != "message_received"
                or not _identifier(message_id)
                or not _identifier(recipient)
                or _time(event.occurred_at) > _time(context.logical_time)
            ):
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
                for attempt in attempts
                if attempt.target in related_targets
                and attempt.provider in {"Google Threat Intelligence", "VirusTotal"}
                and attempt.operation in {"url_lookup", "domain_lookup", "file_hash_lookup"}
                and attempt.evidence_status in {EvidenceStatus.AVAILABLE, EvidenceStatus.NEGATIVE}
            )
        judgments.append(replace(judgment, evidence_refs=tuple(dict.fromkeys(refs))))
    evidence_refs = tuple(dict.fromkeys(
        (*decision.evidence_refs,
         *(reference for item in judgments for reference in item.evidence_refs))
    ))
    return replace(decision, judgments=tuple(judgments), evidence_refs=evidence_refs)


def phishing_assessment_review(
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    contract: DecisionContract,
    review_step: ReviewStep,
    requirement_ref: ArtifactRef,
    as_of: str,
) -> ReviewSpec | None:
    """Create one Tier 2 review for unresolved findings in a shared contract."""
    if not isinstance(decision, DecisionRecord) or not isinstance(case, Case):
        raise WorkflowError("assessment review requires a decision and case")
    if not isinstance(contract, DecisionContract):
        raise WorkflowError("contract must be a DecisionContract value")
    if not isinstance(review_step, ReviewStep) or not isinstance(requirement_ref, ArtifactRef):
        raise WorkflowError("assessment review requires a ReviewStep and SOP reference")
    now = _time(as_of)
    visible_events = tuple(
        event for event in case.events if _time(event.occurred_at) <= now
    )
    question_by_id = {question.question_id: question for question in contract.questions}
    unresolved = tuple(
        judgment for judgment in decision.judgments
        if judgment.question_id in question_by_id and (
            judgment.value in {
                question_by_id[judgment.question_id].uncertain_value, "suspected",
            }
            or any(finding.value == "unknown" for finding in judgment.event_findings)
        )
    )
    if not unresolved:
        return None

    unresolved_ids = {judgment.question_id for judgment in unresolved}
    reason = "Tier 2 review: " + " ".join(
        f"{judgment.question_id}: {PHISHING_REVIEW_EVIDENCE[judgment.question_id]} "
        f"Assessment: {judgment.value}."
        for judgment in unresolved
    )
    responses = ("continue_investigation", "escalate")
    assessment_question_id = None
    evidence_refs = ()
    message_scope = message_intent_scope(visible_events)
    if "message_assessment" in unresolved_ids and message_scope is not None:
        message_id, = message_scope
        reason = (
            f"Tier 2 must establish intent for message {message_id} from the reviewed case "
            "evidence and independent business context. This response resolves message intent "
            "only; other findings remain open. " + reason
        )
        message_question = question_by_id["message_assessment"]
        responses = (*message_question.choices, *responses)
        assessment_question_id = "message_assessment"
        completed_attempts = tuple(
            attempt for attempt in attempts
            if _time(attempt.attempted_at)
            + timedelta(milliseconds=attempt.simulated_latency_ms) <= now
            and _time(attempt.observed_at) <= now
        )
        evidence_refs = _refs((
            *(_event_ref(event) for event in visible_events),
            *(EvidenceRef("enrichment", attempt.attempt_id)
              for attempt in completed_attempts),
        ))
    return ReviewSpec(
        (
            "phishing-message-assessment-review"
            if assessment_question_id == "message_assessment"
            else "phishing-assessment-review"
        ),
        reason,
        responses,
        (review_step,),
        requirement_refs=(requirement_ref,),
        evidence_refs=evidence_refs,
        assessment_question_id=assessment_question_id,
    )


def _credential_exposure(events, messages):
    refs = []
    for event in events:
        if event.event_type != "credential_submitted":
            continue
        message_id = event.payload.get("message_id")
        if not _identifier(message_id) or not _identifier(event.payload.get("credential_type")):
            continue
        for message in messages.get((event.source_namespace, message_id), ()):
            if _time(message.occurred_at) <= _time(event.occurred_at):
                refs.extend((_event_ref(message), _event_ref(event)))
    return ("suspected", _refs(refs)) if refs else ("unknown", ())


def _payload_execution(events, messages, case):
    hosts = {(entity.source_namespace, entity.normalized_value) for entity in case.entities
             if entity.entity_type is EntityType.HOST}
    refs = []
    for opened in events:
        if opened.event_type != "attachment_opened":
            continue
        message_id = opened.payload.get("message_id")
        device = opened.payload.get("device_id")
        if (
            not _identifier(message_id) or not _identifier(device)
            or (opened.source_namespace, device) not in hosts
        ):
            continue
        for message in messages.get((opened.source_namespace, message_id), ()):
            if _time(message.occurred_at) > _time(opened.occurred_at):
                continue
            for execution in events:
                if (
                    execution.event_type == "suspicious_process_execution"
                    and execution.source_namespace == opened.source_namespace
                    and execution.payload.get("device_id") == device
                    and _time(execution.occurred_at) >= _time(opened.occurred_at)
                ):
                    refs.extend((_event_ref(message), _event_ref(opened), _event_ref(execution)))
    return ("suspected", _refs(refs)) if refs else ("unknown", ())


def _financial_exposure(events, attempts, now, max_age_ms):
    relevant = tuple(event for event in events if (
        event.event_type in _PAYMENT_EVENT_STATES or event.event_type in _INSTRUCTION_EVENTS
        or ("payment_id" in event.payload and "state" in event.payload)
    ))
    refs = [_event_ref(event) for event in relevant]
    if not relevant or any(not _identifier(event.payload.get("payment_id")) for event in relevant):
        return "unknown", _refs(refs)
    payments = {event.payload["payment_id"] for event in relevant}
    states = set()
    for payment in sorted(payments):
        scoped = tuple(event for event in relevant if event.payload["payment_id"] == payment)
        if len({event.source_namespace for event in scoped}) != 1:
            return "unknown", _refs(refs)
        instructions = tuple(event for event in scoped if event.event_type in _INSTRUCTION_EVENTS
                             and _identifier(event.payload.get("message_id")))
        results = tuple(item for item in attempts if (
            item.provider, item.operation, item.target
        ) == ("Frontier Treasury System", "payment_lookup", payment))
        refs.extend(EvidenceRef("enrichment", item.attempt_id) for item in results)
        if not instructions or not results:
            return "unknown", _refs(refs)
        observed_at = max(_time(item.observed_at) for item in results)
        current = tuple(item for item in results if _time(item.observed_at) == observed_at)
        if (
            observed_at > now
            or now - observed_at > timedelta(milliseconds=max_age_ms)
            or any(_time(event.occurred_at) > observed_at for event in instructions)
            or any(not _usable(item, now) for item in current)
        ):
            return "unknown", _refs(refs)
        raw_states = tuple(item.response.get("state") for item in current)
        if any(not isinstance(state, str) or state not in _PAYMENT_STATES for state in raw_states):
            return "unknown", _refs(refs)
        if len(set(raw_states)) != 1:
            return "unknown", _refs(refs)
        state = raw_states[0]
        for event in scoped:
            if event.event_type in _INSTRUCTION_EVENTS and "state" not in event.payload:
                continue
            event_state = event.payload.get("state")
            if (
                event.event_type not in _PAYMENT_EVENT_STATES
                or event_state != _PAYMENT_EVENT_STATES[event.event_type]
                or (_time(event.occurred_at) >= observed_at and event_state != state)
                or _regresses(event_state, state)
            ):
                return "unknown", _refs(refs)
        for item in results:
            if not _usable(item, now):
                continue
            previous = item.response.get("state")
            if isinstance(previous, str) and previous in _PAYMENT_STATES and _regresses(
                previous, state
            ):
                return "unknown", _refs(refs)
        states.add(_PAYMENT_STATES[state])
    return (states.pop() if len(states) == 1 else "unknown"), _refs(refs)


def _usable(attempt, now):
    completed = _time(attempt.attempted_at) + timedelta(milliseconds=attempt.simulated_latency_ms)
    return (
        attempt.evidence_status is EvidenceStatus.AVAILABLE and attempt.error_code is None
        and isinstance(attempt.response, Mapping) and _time(attempt.observed_at) <= completed <= now
    )


def _regresses(previous, current):
    return _PAYMENT_STATES[previous] in {"sent", "rejected"} and (
        _PAYMENT_STATES[previous] != _PAYMENT_STATES[current]
    )


def _unique_attempts(context) -> tuple[EnrichmentAttempt, ...]:
    by_id = {}
    for attempt in context.evidence_by_step.values():
        previous = by_id.setdefault(attempt.attempt_id, attempt)
        if previous != attempt:
            raise WorkflowError("an enrichment attempt ID identifies conflicting records")
    return tuple(by_id[key] for key in sorted(by_id))


def _event_ref(event):
    return EvidenceRef("event", event.event_id)


def message_intent_scope(events):
    """Return the uniquely identified message available for intent review."""
    messages = tuple(
        event for event in events
        if event.event_type == "message_received"
    )
    if len(messages) != 1 or not _identifier(
        messages[0].payload.get("message_id")
    ) or not _identifier(messages[0].payload.get("recipient")):
        return None
    return (messages[0].payload["message_id"],)


def _refs(values):
    return tuple(sorted(set(values), key=lambda ref: (ref.source_type, ref.reference_id)))


def _identifier(value):
    return isinstance(value, str) and bool(value) and not any(char.isspace() for char in value)


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
