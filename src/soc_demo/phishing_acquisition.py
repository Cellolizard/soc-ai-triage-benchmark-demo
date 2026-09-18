"""Request independent evidence for visible payment instructions without judging authenticity."""

from __future__ import annotations

from datetime import datetime

from .api_contracts import PolicyContext
from .errors import WorkflowError
from .experiment import PolicyResult
from .human_tasks import _duration, _identifier, subject_from_event
from .instruction_verification import INSTRUCTION_EVENTS, INSTRUCTION_VERIFICATION_TASK
from .investigation import HumanTaskIntent, HumanTaskUpdate
from .sops import ResolvedSopBundle


PHISHING_ACQUISITION_VERSION = "phishing-acquisition-v2"


class PhishingInstructionPlanner:
    """Request one attempt per instruction version under PH-ID-03 and BF-ID-03.

    A completed, failed, unanswered, or timed-out attempt suppresses automatic
    repetition. Task outcomes do not establish authenticity or authorize actions.
    """

    version = PHISHING_ACQUISITION_VERSION

    def __init__(
        self, resolved_sop: ResolvedSopBundle, *, requester_id: str, timeout_ms: int,
    ) -> None:
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise WorkflowError("resolved_sop must be a ResolvedSopBundle value")
        if not {"PH-ID-03", "BF-ID-03"}.issubset({
            item.requirement_id for item in resolved_sop.requirements
        }):
            raise WorkflowError("instruction acquisition requires PH-ID-03 and BF-ID-03")
        _identifier(requester_id, "requester_id")
        _duration(timeout_ms, "timeout_ms")
        self.requester_id = requester_id
        self.timeout_ms = timeout_ms

    def plan(
        self, context: PolicyContext, assessment: PolicyResult,
        completed_tasks: tuple[HumanTaskUpdate, ...],
    ) -> HumanTaskIntent | None:
        """Select the next unresolved instruction from delivered evidence only."""
        if not isinstance(context, PolicyContext) or context.logical_time is None:
            raise WorkflowError("acquisition requires a PolicyContext with logical_time")
        if not isinstance(assessment, PolicyResult):
            raise WorkflowError("assessment must be a PolicyResult value")
        findings = [item for item in assessment.decision.judgments
                    if item.question_id == "instruction_verification"]
        if len(findings) != 1:
            raise WorkflowError("acquisition requires one instruction assessment")
        assessed = {(item.source_namespace, item.event_id, item.content_hash): item.value
                    for item in findings[0].event_findings}
        now = datetime.fromisoformat(context.logical_time.replace("Z", "+00:00"))
        completed = {task.request_id for task in completed_tasks}
        for event in sorted(context.case.events, key=lambda item: (item.source_namespace,
                                                                 item.event_id)):
            if event.event_type not in INSTRUCTION_EVENTS:
                continue
            if datetime.fromisoformat(event.occurred_at.replace("Z", "+00:00")) > now:
                continue
            subject = subject_from_event(event)
            if assessed.get((subject.source_namespace, subject.record_id, subject.content_hash)) in {
                "verified", "failed",
            }:
                continue
            request_id = f"verify-instruction-{subject.content_hash}"
            if request_id in completed:
                continue
            return HumanTaskIntent(
                request_id, INSTRUCTION_VERIFICATION_TASK, subject, self.requester_id,
                self.timeout_ms,
                "PH-ID-03 and BF-ID-03: obtain an attributable sign-off for the exact "
                "instruction from an approved system of record, using established "
                "business authority rather than the suspect reply path.",
            )
        return None
