"""Define contracts for the deterministic API-only experiment arm."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from .domain import Case, EnrichmentAttempt, ExperimentArm, RunMode
from .errors import WorkflowError
from .experiment import ExperimentSpec


@dataclass(frozen=True, slots=True)
class PolicyContext:
    """Contain the case and completed enrichment evidence."""

    case: Case
    evidence_by_step: Mapping[str, EnrichmentAttempt]

    def __post_init__(self) -> None:
        if not isinstance(self.case, Case):
            raise WorkflowError("case must be a Case value")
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
        if self.configuration.mode not in {RunMode.MOCK, RunMode.REPLAY}:
            raise WorkflowError("API-only workflow supports MOCK and REPLAY modes")
        _require_nonnegative_integer(self.policy_latency_ms, "policy_latency_ms")


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
