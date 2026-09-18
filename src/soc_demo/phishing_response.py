"""Plan exact-message phishing containment after a decision is recorded."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime

from .domain import (
    ActionProposal,
    ActionRisk,
    ActionTargetScope,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    EntityType,
    EvidenceRef,
    Event,
)
from .errors import WorkflowError
from .experiment import (
    DecisionPostprocessingResult,
    ReviewSpec,
)
from .phishing_sop_check import PHISHING_SOP_CHECK_REVIEW_ID


PHISHING_RESPONSE_PLANNER_VERSION = "phishing-response-planner-v1"
_QUARANTINE_ACTION = "quarantine_message"
_MESSAGE_EVENT = "message_received"
_MESSAGE_ASSESSMENT = "message_assessment"
_REPUTATION_PROVIDERS = {"Google Threat Intelligence", "VirusTotal"}
_REPUTATION_OPERATIONS = {"url_lookup", "domain_lookup", "file_hash_lookup"}
_PROFILE_PROVIDER = "Frontier Messaging Directory"
_PROFILE_OPERATION = "mailbox_profile_lookup"
_SCOPE_OPERATION = "message_containment_scope_lookup"


class PhishingResponsePlanner:
    """Create exact-target A1 proposals from a cited malicious assessment.

    The planner standardizes the proposal shape; it does not authorize or execute
    the action. The shared action gate evaluates the applicable SOP conditions.
    """

    version = PHISHING_RESPONSE_PLANNER_VERSION

    def process(
        self,
        decision: DecisionRecord,
        action_proposals: tuple[ActionProposal, ...],
        review_specs: tuple[ReviewSpec, ...],
        case: Case,
        enrichment_attempts: tuple[EnrichmentAttempt, ...],
    ) -> DecisionPostprocessingResult:
        """Replace model-authored quarantine proposals with bounded proposals.

        Args:
            decision: Assessment and proposal references returned by an arm.
            action_proposals: Proposals returned by the arm.
            review_specs: Review requests associated with those proposals.
            case: Case evidence used to identify exact message recipients.
            enrichment_attempts: Evidence acquired by the experiment arm.

        Returns:
            A decision with canonical message-quarantine proposals and reviews.

        Raises:
            WorkflowError: An input does not match the postprocessor contract.
        """
        if not isinstance(decision, DecisionRecord) or not isinstance(case, Case):
            raise WorkflowError("process requires a decision and case")
        if not isinstance(action_proposals, tuple) or any(
            not isinstance(item, ActionProposal) for item in action_proposals
        ):
            raise WorkflowError("action_proposals must contain ActionProposal values")
        if not isinstance(review_specs, tuple) or any(
            not isinstance(item, ReviewSpec) for item in review_specs
        ):
            raise WorkflowError("review_specs must contain ReviewSpec values")
        if not isinstance(enrichment_attempts, tuple) or any(
            not isinstance(item, EnrichmentAttempt) for item in enrichment_attempts
        ):
            raise WorkflowError("enrichment_attempts must contain EnrichmentAttempt values")

        removed_ids = {
            item.proposal_id for item in action_proposals
            if item.action_name == _QUARANTINE_ACTION
        }
        retained = tuple(
            item for item in action_proposals if item.proposal_id not in removed_ids
        )
        held_by_sop_check = any(
            review.review_id == PHISHING_SOP_CHECK_REVIEW_ID for review in review_specs
        )
        generated = () if held_by_sop_check else self._plan_quarantine(
            decision, case, enrichment_attempts,
        )
        proposals = retained + generated
        proposal_ids = tuple(item.proposal_id for item in proposals)
        reviews = _retain_reviews(review_specs, removed_ids)
        return DecisionPostprocessingResult(
            decision=replace(decision, proposed_action_ids=proposal_ids),
            action_proposals=proposals,
            review_specs=reviews,
        )

    def _plan_quarantine(
        self,
        decision: DecisionRecord,
        case: Case,
        attempts: tuple[EnrichmentAttempt, ...],
    ) -> tuple[ActionProposal, ...]:
        judgments = tuple(
            item for item in decision.judgments
            if item.question_id == _MESSAGE_ASSESSMENT
        )
        if len(judgments) != 1 or judgments[0].value != "malicious":
            return ()
        judgment = judgments[0]
        cited = set(judgment.evidence_refs)
        event_ids = [event.event_id for event in case.events]
        proposals = []
        seen_targets = set()
        for event in case.events:
            if event.event_type != _MESSAGE_EVENT:
                continue
            message_id = event.payload.get("message_id")
            recipient_id = event.payload.get("recipient")
            if not _identifier(message_id) or not _identifier(recipient_id):
                continue
            message_ref = EvidenceRef("event", event.event_id)
            if message_ref not in cited or event_ids.count(event.event_id) != 1:
                continue
            if not _occurred_by(event.occurred_at, judgment.created_at):
                continue
            target = (message_id, recipient_id)
            if target in seen_targets:
                continue
            seen_targets.add(target)
            proposals.append(self._proposal(
                decision, case, event, message_id, recipient_id, cited, attempts,
            ))
        return tuple(proposals)

    def _proposal(
        self,
        decision: DecisionRecord,
        case: Case,
        event: Event,
        message_id: str,
        recipient_id: str,
        cited: set[EvidenceRef],
        attempts: tuple[EnrichmentAttempt, ...],
    ) -> ActionProposal:
        message_ref = EvidenceRef("event", event.event_id)
        refs = [message_ref]
        reputation = _latest_related_reputation(case, event, attempts)
        if reputation is not None:
            reputation_ref = EvidenceRef("enrichment", reputation.attempt_id)
            if reputation_ref in cited:
                refs.append(reputation_ref)
        for operation, target in (
            (_PROFILE_OPERATION, recipient_id), (_SCOPE_OPERATION, message_id),
        ):
            attempt = _latest_attempt(
                attempts, _PROFILE_PROVIDER, operation, target,
            )
            if attempt is not None:
                refs.append(EvidenceRef("enrichment", attempt.attempt_id))
        digest = hashlib.sha256(
            f"{message_id}\0{recipient_id}".encode("utf-8")
        ).hexdigest()[:20]
        return ActionProposal(
            proposal_id=f"proposal-quarantine-message-{digest}",
            action_name=_QUARANTINE_ACTION,
            target=message_id,
            risk=ActionRisk.MEDIUM,
            requires_approval=False,
            proposed_by=self.version,
            created_at=decision.created_at,
            evidence_refs=tuple(dict.fromkeys(refs)),
            target_scope=ActionTargetScope(message_id, recipient_id),
        )


def _retain_reviews(
    reviews: tuple[ReviewSpec, ...], removed_proposal_ids: set[str],
) -> tuple[ReviewSpec, ...]:
    retained = []
    for review in reviews:
        if not review.proposal_ids:
            retained.append(review)
            continue
        proposal_ids = tuple(
            item for item in review.proposal_ids if item not in removed_proposal_ids
        )
        if proposal_ids:
            retained.append(replace(review, proposal_ids=proposal_ids))
    return tuple(retained)


def _latest_related_reputation(
    case: Case,
    event: Event,
    attempts: tuple[EnrichmentAttempt, ...],
) -> EnrichmentAttempt | None:
    related_entities = {
        (alert.source_namespace, entity.normalized_value)
        for alert in case.alerts
        if alert.source_namespace == event.source_namespace and event.event_id in alert.event_ids
        for entity in case.entities
        if entity.source_namespace == alert.source_namespace
        and entity.entity_id in alert.entity_ids
        and entity.entity_type in {EntityType.URL, EntityType.FILE_HASH}
    }
    matches = tuple(
        item for item in attempts
        if item.provider in _REPUTATION_PROVIDERS
        and item.operation in _REPUTATION_OPERATIONS
        and any(item.target == value for _, value in related_entities)
    )
    return _unique_latest(matches)


def _latest_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str,
) -> EnrichmentAttempt | None:
    matches = tuple(
        item for item in attempts
        if (item.provider, item.operation, item.target) == (provider, operation, target)
    )
    return _unique_latest(matches)


def _unique_latest(
    attempts: tuple[EnrichmentAttempt, ...],
) -> EnrichmentAttempt | None:
    if not attempts:
        return None
    latest_key = max((item.attempt_number, item.attempted_at) for item in attempts)
    matches = tuple(
        item for item in attempts
        if (item.attempt_number, item.attempted_at) == latest_key
    )
    return matches[0] if len(matches) == 1 else None


def _identifier(value: object) -> bool:
    return (
        isinstance(value, str) and bool(value.strip())
        and not any(character.isspace() for character in value)
    )


def _occurred_by(event_time: str, assessment_time: str) -> bool:
    try:
        event_at = datetime.fromisoformat(event_time.replace("Z", "+00:00"))
        assessment_at = datetime.fromisoformat(assessment_time.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError):
        return False
    return (
        event_at.tzinfo is not None and assessment_at.tzinfo is not None
        and event_at <= assessment_at
    )
