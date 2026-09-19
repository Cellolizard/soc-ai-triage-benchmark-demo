"""Define API-only inputs and validate evidence for API-backed decisions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol

from .decision_contracts import validate_evidence_references
from .domain import Case, EnrichmentAttempt, EvidenceRef, ExperimentArm, RunMode
from .errors import WorkflowError
from .experiment import ExperimentSpec, PolicyResult, _require_timestamp
from .investigation import HumanTaskIntent, HumanTaskUpdate


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Contain the case, completed evidence, and optional simulated evaluation time."""

    case: Case
    evidence_by_step: Mapping[str, EnrichmentAttempt]
    logical_time: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.case, Case):
            raise WorkflowError("case must be a Case value")
        if self.logical_time is not None:
            _require_timestamp(self.logical_time, "logical_time")
        try:
            copied = dict(self.evidence_by_step)
        except (TypeError, ValueError) as error:
            raise WorkflowError("evidence_by_step must be a mapping") from error
        for step_id, attempt in copied.items():
            _require_identifier(step_id, "evidence step ID")
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError("evidence values must be EnrichmentAttempt values")
        object.__setattr__(self, "case", deepcopy(self.case))
        object.__setattr__(self, "evidence_by_step", deepcopy(copied))


@dataclass(frozen=True, slots=True)
class WorkflowSpec(ExperimentSpec):
    """Pin API-only policy timing for one run."""

    policy_latency_ms: int = 0

    def __post_init__(self) -> None:
        ExperimentSpec.__post_init__(self)
        if self.configuration.arm is not ExperimentArm.API_ONLY:
            raise WorkflowError("WorkflowSpec requires the API_ONLY experiment arm")
        if self.configuration.mode not in {RunMode.MOCK, RunMode.REPLAY, RunMode.LIVE}:
            raise WorkflowError("API-only workflow requires a supported RunMode")
        _require_nonnegative_integer(self.policy_latency_ms, "policy_latency_ms")


class HumanEvidencePlanner(Protocol):
    """Select human evidence acquisition from a policy assessment and completed work."""

    version: str

    def plan(
        self, context: PolicyContext, assessment: PolicyResult,
        completed_tasks: tuple[HumanTaskUpdate, ...],
    ) -> HumanTaskIntent | None:
        """Return one request, or None to publish the assessment for shared review."""


def validate_policy_evidence(
    result: PolicyResult,
    case: Case,
    attempts: Iterable[EnrichmentAttempt],
) -> None:
    """Validate policy evidence references against the available records."""
    if not isinstance(result, PolicyResult):
        raise WorkflowError("policy evaluation must return a PolicyResult value")
    attempts = tuple(attempts)
    if any(judgment.event_findings for judgment in result.decision.judgments):
        validate_evidence_references(result.decision, case, attempts, result.action_proposals)
    known_ids = {case.case_id}
    known_ids.update(alert.alert_id for alert in case.alerts)
    known_ids.update(event.event_id for event in case.events)
    known_ids.update(entity.entity_id for entity in case.entities)
    known_ids.update(attempt.attempt_id for attempt in attempts)
    evidence_refs = list(result.decision.evidence_refs)
    evidence_refs.extend(
        evidence_ref
        for judgment in result.decision.judgments
        for evidence_ref in judgment.evidence_refs
    )
    evidence_refs.extend(
        evidence_ref
        for proposal in result.action_proposals
        for evidence_ref in proposal.evidence_refs
    )
    evidence_refs.extend(
        evidence_ref
        for review in result.review_specs
        for evidence_ref in review.evidence_refs
    )
    for evidence_ref in evidence_refs:
        if not isinstance(evidence_ref, EvidenceRef):
            raise WorkflowError("evidence references must be EvidenceRef values")
        if evidence_ref.reference_id not in known_ids:
            raise WorkflowError(
                f"evidence reference {evidence_ref.reference_id} does not exist"
            )


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
