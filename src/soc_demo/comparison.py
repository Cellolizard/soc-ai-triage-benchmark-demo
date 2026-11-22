"""Compare explicitly paired, saved terminal runs against a selected baseline."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from .arm_capabilities import GOOGLE_DECISION_ARMS
from .comparison_records import (
    ArmComparisonSummary,
    ComparisonError,
    ComparisonPair,
    ComparisonReport,
    RunComparison,
)
from .comparison_validation import validate_pairs
from .domain import ArtifactRef, CacheMode, ExperimentArm, ModelReference, RunMode
from .metrics import aggregate_metrics
from .run_records import RunSnapshot, RunStore


def compare_runs(
    store: RunStore,
    pairs: Sequence[ComparisonPair],
    *,
    baseline_arm: ExperimentArm,
    profile_setting_overrides: tuple[str, ...] = (),
) -> ComparisonReport:
    """Load compatible run pairs and report baseline-subtracted differences.

    Unknown charges and durations are excluded from their respective paired
    means. Known cost subtotals, action measurements, and failures include every
    selected run. Profile-specific settings remain comparable unless their names
    appear in the experiment manifest's override list.

    Args:
        store: Store containing every selected run snapshot.
        pairs: Explicit case pairings, with one run per selected arm.
        baseline_arm: Architecture used to calculate each paired difference.
        profile_setting_overrides: Manifest-declared settings that may vary
            between profiles while each individual case remains internally
            consistent.

    Returns:
        A comparison report with paired measurements and per-metric sample counts.

    Raises:
        ComparisonError: If a run is missing or selected runs are incompatible.
    """
    if not isinstance(baseline_arm, ExperimentArm):
        raise ComparisonError("baseline_arm must be an ExperimentArm value")
    if not callable(getattr(store, "get", None)):
        raise ComparisonError("store must implement get")
    try:
        selected_pairs = tuple(pairs)
    except TypeError as error:
        raise ComparisonError("pairs must be a sequence of ComparisonPair values") from error
    loaded = []
    for pair in selected_pairs:
        if not isinstance(pair, ComparisonPair):
            raise ComparisonError("pairs must contain ComparisonPair values")
        snapshots = []
        for run_id in pair.run_ids:
            snapshot = store.get(run_id)
            if snapshot is None:
                raise ComparisonError(f"selected run was not found: {run_id}")
            if not isinstance(snapshot, RunSnapshot):
                raise ComparisonError("store.get must return a RunSnapshot value")
            snapshots.append(snapshot)
        loaded.append((pair, tuple(snapshots)))
    validate_pairs(
        tuple(loaded),
        baseline_arm,
        profile_setting_overrides=profile_setting_overrides,
    )

    first_snapshots = loaded[0][1]
    arms = {snapshot.summary.arm for snapshot in first_snapshots}
    arm_order = (baseline_arm,) + tuple(sorted(arms - {baseline_arm}, key=lambda arm: arm.value))
    comparisons = []
    for pair, snapshots in loaded:
        by_arm = {snapshot.summary.arm: snapshot for snapshot in snapshots}
        baseline = by_arm[baseline_arm]
        comparisons.extend(
            _compare_run(pair.pair_id, by_arm[arm], baseline) for arm in arm_order
        )
    configuration = first_snapshots[0].to_dict()["experiment_input"]["spec"]["configuration"]
    return ComparisonReport(
        baseline_arm=baseline_arm,
        mode=RunMode(configuration["mode"]),
        cache_mode=CacheMode(configuration["cache_mode"]),
        llm_model=_model_reference(first_snapshots, "llm_model"),
        typesafe_model=_model_reference(first_snapshots, "typesafe_model"),
        decision_models=_decision_models(first_snapshots),
        pair_count=len(loaded),
        comparisons=tuple(comparisons),
        summaries=tuple(
            _summarize(arm, tuple(row for row in comparisons if row.arm is arm))
            for arm in arm_order
        ),
    )


def _compare_run(pair_id: str, snapshot: RunSnapshot, baseline: RunSnapshot) -> RunComparison:
    metrics = snapshot.metrics
    baseline_metrics = baseline.metrics
    known_cost_delta = (
        Decimal(metrics.cost.total_known_cost_usd)
        - Decimal(baseline_metrics.cost.total_known_cost_usd)
    )
    timing_complete = metrics.unknown_duration_count == baseline_metrics.unknown_duration_count == 0
    cost_complete = (
        metrics.cost.unknown_charge_count == baseline_metrics.cost.unknown_charge_count == 0
    )
    scenario_ref = snapshot.to_dict()["experiment_input"]["spec"]["scenario_ref"]
    return RunComparison(
        pair_id=pair_id,
        scenario_ref=ArtifactRef(**scenario_ref),
        run_id=metrics.run_id,
        content_hash=snapshot.content_hash,
        baseline_run_id=baseline_metrics.run_id,
        baseline_content_hash=baseline.content_hash,
        arm=snapshot.summary.arm,
        metrics=metrics,
        execution_latency_delta_ms=(
            metrics.total_latency_ms - baseline_metrics.total_latency_ms
            if timing_complete else None
        ),
        known_cost_delta_usd=_decimal_string(known_cost_delta),
        total_cost_delta_usd=_decimal_string(known_cost_delta) if cost_complete else None,
    )


def _summarize(arm: ExperimentArm, rows: tuple[RunComparison, ...]) -> ArmComparisonSummary:
    latencies = [
        row.execution_latency_delta_ms for row in rows if row.execution_latency_delta_ms is not None
    ]
    costs = [
        Decimal(row.total_cost_delta_usd) for row in rows if row.total_cost_delta_usd is not None
    ]
    known_costs = [Decimal(row.known_cost_delta_usd) for row in rows]
    return ArmComparisonSummary(
        arm=arm,
        aggregate=aggregate_metrics(tuple(row.metrics for row in rows)),
        latency_pair_count=len(latencies),
        mean_execution_latency_delta_ms=sum(latencies) / len(latencies) if latencies else None,
        cost_pair_count=len(costs),
        mean_total_cost_delta_usd=_decimal_string(sum(costs) / len(costs)) if costs else None,
        mean_known_cost_delta_usd=_decimal_string(sum(known_costs) / len(known_costs)),
    )


def _model_reference(snapshots: tuple[RunSnapshot, ...], name: str) -> ModelReference | None:
    for snapshot in snapshots:
        configuration = snapshot.to_dict()["experiment_input"]["spec"]["configuration"]
        if configuration[name] is not None:
            return ModelReference(**configuration[name])
    return None


def _decision_models(snapshots):
    bindings = {}
    for snapshot in snapshots:
        if snapshot.summary.arm in GOOGLE_DECISION_ARMS:
            configuration = snapshot.to_dict()["experiment_input"]["spec"]["configuration"]
            binding = configuration["settings"]["decision_model"]
            bindings[binding["service"]] = binding
    return bindings


def _decimal_string(value: Decimal) -> str:
    if value == 0:
        return "0"
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
