"""Define explicit run pairings and saved-run comparison results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .domain import (
    ArtifactRef, CacheMode, ExperimentArm, ModelReference, RunMode, ScenarioFamily,
    SchemaError,
)
from .metric_records import AggregateMetrics, RunMetrics


class ComparisonError(SchemaError):
    """Report an invalid pairing or incompatible comparison inputs."""


@dataclass(frozen=True, slots=True)
class ComparisonPair:
    """Select one saved run per arm for a paired observation."""

    pair_id: str
    run_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.pair_id, "pair_id")
        if isinstance(self.run_ids, str):
            raise ComparisonError("run_ids must be a sequence of run IDs")
        try:
            run_ids = tuple(self.run_ids)
        except TypeError as error:
            raise ComparisonError("run_ids must be a sequence of run IDs") from error
        if len(run_ids) < 2:
            raise ComparisonError("a pair must include at least two runs")
        for run_id in run_ids:
            _require_identifier(run_id, "run ID")
        if len(set(run_ids)) != len(run_ids):
            raise ComparisonError("run IDs within a pair must be unique")
        object.__setattr__(self, "run_ids", run_ids)


@dataclass(frozen=True, slots=True)
class ExperimentCaseRun:
    """Identify one architecture run and its terminal outcome in a case cohort."""

    arm: ExperimentArm
    run_id: str
    terminal_outcome: str


@dataclass(frozen=True, slots=True)
class ExperimentCaseCoverage:
    """Describe saved and missing architecture slots for one declared case."""

    scenario_id: str
    scenario_family: ScenarioFamily
    profile_id: str
    profile_version: str
    runs: tuple[ExperimentCaseRun, ...]
    missing_arms: tuple[ExperimentArm, ...]

    @property
    def is_complete(self) -> bool:
        """Return whether the case has one saved run for every selected arm."""
        return not self.missing_arms


@dataclass(frozen=True, slots=True)
class ExperimentComparisonReport:
    """Summarize experiment coverage and compare complete case cohorts."""

    experiment_id: str
    manifest_hash: str
    trial_index: int
    baseline_arm: ExperimentArm
    arms: tuple[ExperimentArm, ...]
    cases: tuple[ExperimentCaseCoverage, ...]
    comparison: ComparisonReport | None

    @property
    def scenario_count(self) -> int:
        """Return the number of scenarios declared in the manifest."""
        return len(self.cases)

    @property
    def paired_case_count(self) -> int:
        """Return the number of cases included in paired outcome metrics."""
        return 0 if self.comparison is None else self.comparison.pair_count

    @property
    def incomplete_case_count(self) -> int:
        """Return the number of declared cases missing at least one selected arm."""
        return sum(not case.is_complete for case in self.cases)


@dataclass(frozen=True, slots=True)
class RunComparison:
    """Record one arm's measurements and differences from its paired baseline.

    Deltas subtract the baseline value. Execution latency includes known-duration
    failures and does not measure successful or safe disposition.
    """

    pair_id: str
    scenario_ref: ArtifactRef
    run_id: str
    content_hash: str
    baseline_run_id: str
    baseline_content_hash: str
    arm: ExperimentArm
    metrics: RunMetrics
    execution_latency_delta_ms: int | None
    known_cost_delta_usd: str
    total_cost_delta_usd: str | None


@dataclass(frozen=True, slots=True)
class ArmComparisonSummary:
    """Summarize an arm with explicit paired sample counts for each delta."""

    arm: ExperimentArm
    aggregate: AggregateMetrics
    latency_pair_count: int
    mean_execution_latency_delta_ms: float | None
    cost_pair_count: int
    mean_total_cost_delta_usd: str | None
    mean_known_cost_delta_usd: str


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Contain reproducible run comparisons without ranking architectures."""

    baseline_arm: ExperimentArm
    mode: RunMode
    cache_mode: CacheMode
    llm_model: ModelReference | None
    typesafe_model: ModelReference | None
    pair_count: int
    comparisons: tuple[RunComparison, ...]
    summaries: tuple[ArmComparisonSummary, ...]
    comparison_version: str = "paired-terminal-run-v2"
    decision_models: Mapping[str, Mapping[str, str]] = field(default_factory=dict, kw_only=True)


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value or any(character.isspace() for character in value):
        raise ComparisonError(f"{name} must be a non-empty identifier")
