"""Define API-only workflow contracts."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

from .domain import CacheMode, Case, EnrichmentAttempt, ExperimentArm, RunMode
from .errors import WorkflowError
from .experiment import (
    AnalystCostModel,
    AnalystRate,
    ExperimentCost,
    ExperimentSpec,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
    TriageStatus,
)
from .trace import StageSpan


WorkflowStatus = TriageStatus


@dataclass(frozen=True, slots=True)
class EnrichmentStep:
    """Define one deterministic enrichment lookup in the plan."""

    step_id: str
    provider: str
    operation: str
    target: str
    fixture_id: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("step_id", self.step_id),
            ("provider", self.provider),
            ("operation", self.operation),
            ("target", self.target),
        ):
            _require_identifier(value, name)
        if self.fixture_id is not None:
            _require_identifier(self.fixture_id, "fixture_id")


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
    """Pin API-only enrichment timing and cache inputs for one run."""

    policy_latency_ms: int = 0
    cache_latency_ms: int = 0
    cache_seed: tuple[EnrichmentAttempt, ...] = ()

    def __post_init__(self) -> None:
        ExperimentSpec.__post_init__(self)
        if self.configuration.arm is not ExperimentArm.API_ONLY:
            raise WorkflowError("WorkflowSpec requires the API_ONLY experiment arm")
        if self.configuration.mode not in {RunMode.MOCK, RunMode.REPLAY}:
            raise WorkflowError("API-only workflow supports MOCK and REPLAY modes")
        _require_nonnegative_integer(self.policy_latency_ms, "policy_latency_ms")
        _require_nonnegative_integer(self.cache_latency_ms, "cache_latency_ms")
        try:
            copied_seed = tuple(self.cache_seed)
        except TypeError as error:
            raise WorkflowError("cache_seed must be iterable") from error
        for seed in copied_seed:
            if not isinstance(seed, EnrichmentAttempt):
                raise WorkflowError("cache_seed must contain EnrichmentAttempt values")
        if self.configuration.cache_mode is CacheMode.COLD and copied_seed:
            raise WorkflowError("COLD cache mode must not include cache_seed")
        if self.configuration.cache_mode is CacheMode.WARM and not copied_seed:
            raise WorkflowError("WARM cache mode requires cache_seed")
        object.__setattr__(self, "cache_seed", copied_seed)


WorkflowCost = ExperimentCost
WorkflowResult = TriageResult


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")


from .api_only import AnalystSimulator, ApiOnlyPolicy, run_api_only

__all__ = [
    "AnalystCostModel",
    "AnalystRate",
    "AnalystSimulator",
    "ApiOnlyPolicy",
    "EnrichmentStep",
    "ExperimentCost",
    "PolicyContext",
    "PolicyResult",
    "ReviewSpec",
    "ReviewStep",
    "ScriptedAnalyst",
    "ScriptedResolution",
    "StageSpan",
    "TriageResult",
    "WorkflowCost",
    "WorkflowResult",
    "WorkflowSpec",
    "WorkflowStatus",
    "run_api_only",
]
