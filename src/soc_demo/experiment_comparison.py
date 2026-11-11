"""Build comparable case cohorts from explicitly registered experiment runs."""

from __future__ import annotations

import json
from typing import Any

from .comparison import compare_runs
from .comparison_records import (
    ComparisonError, ComparisonPair, ExperimentCaseCoverage, ExperimentCaseRun,
    ExperimentComparisonReport,
)
from .domain import ExperimentArm, RunMode, ScenarioFamily
from .errors import WorkflowError
from .experiment_manifest import validate_decision_models, validate_snapshot_decision_binding
from .run_records import ExperimentRunMembership, RunStore, StoredExperimentManifest


def compare_experiment_runs(
    store: RunStore,
    experiment_id: str,
    *,
    trial_index: int,
) -> ExperimentComparisonReport:
    """Compare complete cases and report every missing experiment slot.

    Runs saved as failures remain part of a complete case pair. Cases missing
    any selected arm remain in coverage but do not contribute paired metrics.

    Args:
        store: Run store containing registered manifests and saved snapshots.
        experiment_id: Immutable experiment identifier from the manifest.
        trial_index: Trial selected for comparison.

    Returns:
        Coverage for every declared case and paired metrics for complete cases.

    Raises:
        ComparisonError: If the experiment is unregistered or its saved runs are
            incompatible with the manifest.
    """
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ComparisonError("experiment_id must be a non-empty string")
    if type(trial_index) is not int or trial_index < 0:
        raise ComparisonError("trial_index must be a non-negative integer")
    try:
        stored_manifest = store.get_experiment_manifest(experiment_id)
        memberships = store.list_experiment_memberships(
            experiment_id, trial_index=trial_index,
        )
    except AttributeError as error:
        raise ComparisonError("store must support experiment membership") from error
    if stored_manifest is None:
        raise ComparisonError("experiment is not registered")
    document = _manifest_document(stored_manifest, experiment_id, trial_index)
    arms = _manifest_arms(document)
    baseline = _manifest_baseline(document, arms)
    setting_overrides = _manifest_setting_overrides(document)
    scenario_profiles = _manifest_scenarios(document)

    by_scenario: dict[str, dict[ExperimentArm, ExperimentRunMembership]] = {
        scenario_id: {} for scenario_id in scenario_profiles
    }
    for membership in memberships:
        if membership.scenario_id not in by_scenario:
            raise ComparisonError("saved membership references an undeclared scenario")
        if membership.arm not in arms:
            raise ComparisonError("saved membership uses an unselected arm")
        family, profile_id, profile_version = scenario_profiles[membership.scenario_id]
        if (
            membership.trial_index != trial_index
            or membership.mode.value != document.get("mode")
            or membership.scenario_family is not family
            or membership.profile_id != profile_id
            or membership.profile_version != profile_version
        ):
            raise ComparisonError("saved membership does not match its manifest slot")
        if membership.arm in by_scenario[membership.scenario_id]:
            raise ComparisonError("experiment slot contains more than one saved run")
        by_scenario[membership.scenario_id][membership.arm] = membership

    cases = []
    pairs = []
    for scenario_id, (family, profile_id, profile_version) in scenario_profiles.items():
        selected_runs = by_scenario[scenario_id]
        run_records = []
        run_ids = []
        for arm in arms:
            membership = selected_runs.get(arm)
            if membership is None:
                continue
            snapshot = store.get(membership.run_id)
            if snapshot is None:
                raise ComparisonError("saved experiment membership references a missing run")
            summary = snapshot.summary
            if (
                summary.run_id != membership.run_id
                or summary.scenario_id != scenario_id
                or summary.arm is not arm
            ):
                raise ComparisonError("saved experiment membership does not match its run")
            try:
                validate_snapshot_decision_binding(document, snapshot.to_dict())
            except WorkflowError as error:
                raise ComparisonError("saved run decision model binding is invalid") from error
            run_records.append(ExperimentCaseRun(
                arm=arm,
                run_id=summary.run_id,
                terminal_outcome=summary.terminal_outcome,
            ))
            run_ids.append(summary.run_id)
        missing_arms = tuple(arm for arm in arms if arm not in selected_runs)
        cases.append(ExperimentCaseCoverage(
            scenario_id=scenario_id,
            scenario_family=family,
            profile_id=profile_id,
            profile_version=profile_version,
            runs=tuple(run_records),
            missing_arms=missing_arms,
        ))
        if not missing_arms:
            pairs.append(ComparisonPair(scenario_id, tuple(run_ids)))

    comparison = None
    if pairs:
        try:
            comparison = compare_runs(
                store,
                tuple(pairs),
                baseline_arm=baseline,
                profile_setting_overrides=setting_overrides,
            )
        except ComparisonError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ComparisonError("saved experiment runs are incompatible") from error

    return ExperimentComparisonReport(
        experiment_id=experiment_id,
        manifest_hash=stored_manifest.manifest_hash,
        trial_index=trial_index,
        baseline_arm=baseline,
        arms=arms,
        cases=tuple(cases),
        comparison=comparison,
    )


def _manifest_document(
    stored_manifest: StoredExperimentManifest,
    experiment_id: str,
    trial_index: int,
) -> dict[str, Any]:
    try:
        document = json.loads(stored_manifest.manifest_json)
    except (TypeError, ValueError):
        raise ComparisonError("stored experiment manifest is invalid") from None
    if (
        not isinstance(document, dict)
        or document.get("experiment_id") != experiment_id
        or document.get("trial_index") != trial_index
    ):
        raise ComparisonError("stored experiment manifest does not match the selection")
    try:
        validate_decision_models(document)
    except WorkflowError as error:
        raise ComparisonError("stored experiment decision model binding is invalid") from error
    try:
        RunMode(document["mode"])
    except (KeyError, TypeError, ValueError):
        raise ComparisonError("stored experiment mode is invalid") from None
    return document


def _manifest_arms(document: dict[str, Any]) -> tuple[ExperimentArm, ...]:
    value = document.get("arms")
    if not isinstance(value, list) or len(value) < 2:
        raise ComparisonError("stored experiment must select at least two arms")
    try:
        arms = tuple(ExperimentArm(item) for item in value)
    except (TypeError, ValueError):
        raise ComparisonError("stored experiment arms are invalid") from None
    if len(set(arms)) != len(arms):
        raise ComparisonError("stored experiment arms must be unique")
    return arms


def _manifest_baseline(
    document: dict[str, Any],
    arms: tuple[ExperimentArm, ...],
) -> ExperimentArm:
    try:
        baseline = ExperimentArm(document["baseline_arm"])
    except (KeyError, TypeError, ValueError):
        raise ComparisonError("stored experiment baseline is invalid") from None
    if baseline not in arms:
        raise ComparisonError("stored experiment baseline is not selected")
    return baseline


def _manifest_setting_overrides(document: dict[str, Any]) -> tuple[str, ...]:
    value = document.get("profile_setting_overrides")
    if not isinstance(value, list) or any(
        not isinstance(name, str) or not name for name in value
    ) or len(set(value)) != len(value):
        raise ComparisonError("stored profile setting overrides are invalid")
    return tuple(value)


def _manifest_scenarios(
    document: dict[str, Any],
) -> dict[str, tuple[ScenarioFamily, str, str]]:
    profiles = document.get("profiles")
    if not isinstance(profiles, list) or not profiles:
        raise ComparisonError("stored experiment profiles are invalid")
    scenarios = {}
    try:
        for profile in profiles:
            family = ScenarioFamily(profile["scenario_family"])
            profile_id = profile["profile_id"]
            profile_version = profile["profile_version"]
            scenario_ids = profile["scenario_ids"]
            if (
                not isinstance(profile_id, str)
                or not profile_id
                or not isinstance(profile_version, str)
                or not profile_version
                or not isinstance(scenario_ids, list)
                or not scenario_ids
            ):
                raise ValueError
            for scenario_id in scenario_ids:
                if not isinstance(scenario_id, str) or not scenario_id or scenario_id in scenarios:
                    raise ValueError
                scenarios[scenario_id] = (family, profile_id, profile_version)
    except (KeyError, TypeError, ValueError):
        raise ComparisonError("stored experiment scenarios are invalid") from None
    return scenarios
