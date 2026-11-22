"""Execute selected cases from a pinned multi-profile experiment manifest."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .comparison_records import ExperimentComparisonReport
from .corpus_profile import CorpusExperimentProfile
from .domain import Evaluation, ExperimentArm, RunMode
from .errors import WorkflowError
from .evaluation_reporting import (
    CorpusEvaluationSummary, evaluate_corpus_runs, summarize_corpus_evaluations,
)
from .experiment_comparison import compare_experiment_runs
from .experiment_manifest import (
    ExperimentManifest, ManifestProfile, decision_service_for_arm,
)
from .live_providers import LiveProviderClients
from .run_capture import capture_run
from .run_records import RunSnapshot, RunStore
from .scenario_execution import CorpusRun
from .scenario_profiles import load_corpus_profile


@dataclass(frozen=True, slots=True)
class ExperimentExecutionResult:
    """Collect execution records and comparison results for one invocation."""

    selected_scenario_ids: tuple[str, ...]
    selected_arms: tuple[ExperimentArm, ...]
    runs: tuple[CorpusRun, ...]
    snapshots: tuple[RunSnapshot, ...]
    evaluations: tuple[Evaluation, ...]
    evaluation_summary: CorpusEvaluationSummary
    comparison: ExperimentComparisonReport


def execute_experiment_profiles(
    store: RunStore,
    manifest: ExperimentManifest,
    *,
    scenario_ids: Iterable[str] | None = None,
    arms: Iterable[ExperimentArm] | None = None,
    live_provider_clients: LiveProviderClients | None = None,
) -> ExperimentExecutionResult:
    """Run and save selected cases across each profile in a manifest.

    Each profile is saved as a separate atomic batch. If a later profile fails,
    earlier profile runs remain available as explicitly incomplete experiment data.

    Args:
        store: Run store used to save snapshots and experiment memberships.
        manifest: Validated manifest that pins profiles, scenarios, and run mode.
        scenario_ids: Selected scenarios, or all manifest scenarios when omitted.
        arms: Selected architectures, or all manifest arms when omitted.
        live_provider_clients: Budgeted clients for the live mode declared by the
            manifest.

    Returns:
        Runs, evaluations, coverage summary, and comparison for the invocation.

    Raises:
        WorkflowError: If selections do not match the manifest or a profile fails
            to execute.
    """
    if not isinstance(manifest, ExperimentManifest):
        raise WorkflowError("manifest must be an ExperimentManifest value")
    selected_scenario_ids = _selected_scenarios(manifest, scenario_ids)
    selected_arms = _selected_arms(manifest, arms)
    if live_provider_clients is not None and manifest.mode is not RunMode.LIVE:
        raise WorkflowError("live provider clients require a live experiment manifest")
    _validate_client_decision_bindings(manifest, selected_arms, live_provider_clients)
    if (
        live_provider_clients is not None
        and json.loads(manifest.manifest_json)["schema_version"] == 5
    ):
        live_provider_clients = replace(live_provider_clients, canonical_decision_context=True)

    all_runs = []
    all_snapshots = []
    all_evaluations = []
    for manifest_profile in manifest.profiles:
        selected_for_profile = tuple(
            scenario_id for scenario_id in manifest_profile.scenario_ids
            if scenario_id in selected_scenario_ids
        )
        if not selected_for_profile:
            continue
        profile = load_corpus_profile(manifest_profile.path)
        _validate_profile_pin(profile, manifest_profile)
        if live_provider_clients is not None:
            profile = profile.with_live_provider_clients(live_provider_clients)
        runs = profile.run(
            scenario_ids=selected_for_profile,
            arms=selected_arms,
            mode=manifest.mode,
            run_group=manifest.run_group,
        )
        evaluations = evaluate_corpus_runs(runs)
        snapshots = tuple(
            capture_run(
                run.experiment_input,
                run.triage_result,
                run.action_result,
                investigation_config=run.investigation_config,
            )
            for run in runs
        )
        store.save_experiment_runs(manifest, snapshots, evaluations)
        all_runs.extend(runs)
        all_snapshots.extend(snapshots)
        all_evaluations.extend(evaluations)

    if not all_runs:
        raise WorkflowError("experiment selection did not produce any runs")
    comparison = compare_experiment_runs(
        store, manifest.experiment_id, trial_index=manifest.trial_index,
    )
    return ExperimentExecutionResult(
        selected_scenario_ids=selected_scenario_ids,
        selected_arms=selected_arms,
        runs=tuple(all_runs),
        snapshots=tuple(all_snapshots),
        evaluations=tuple(all_evaluations),
        evaluation_summary=summarize_corpus_evaluations(all_runs, all_evaluations),
        comparison=comparison,
    )


def _validate_client_decision_bindings(
    manifest: ExperimentManifest,
    arms: tuple[ExperimentArm, ...],
    clients: LiveProviderClients | None,
) -> None:
    bindings = manifest.decision_models
    if manifest.mode is not RunMode.LIVE:
        return
    services = {decision_service_for_arm(arm.value) for arm in arms} - {None}
    for service in services:
        if service not in bindings:
            continue
        expected = bindings[service]
        if service == "google_decisions":
            actual = getattr(clients, "decision_model_binding", None)
            valid = actual == {"service": service, **expected}
        else:
            reference = getattr(clients, "typesafe_model_reference", None)
            valid = (
                getattr(reference, "provider", None) == expected["provider"]
                and getattr(reference, "model", None) == expected["model"]
            )
        if not valid:
            raise WorkflowError(f"live decision model binding does not match {service}")


def _selected_scenarios(
    manifest: ExperimentManifest,
    requested: Iterable[str] | None,
) -> tuple[str, ...]:
    declared = tuple(
        scenario_id
        for profile in manifest.profiles
        for scenario_id in profile.scenario_ids
    )
    if requested is None:
        return declared
    try:
        selected = tuple(requested)
    except TypeError as error:
        raise WorkflowError("scenario_ids must be iterable") from error
    if not selected or any(not isinstance(item, str) or not item for item in selected):
        raise WorkflowError("scenario_ids must contain non-empty strings")
    if len(set(selected)) != len(selected):
        raise WorkflowError("scenario_ids must not contain duplicates")
    unknown = set(selected) - set(declared)
    if unknown:
        raise WorkflowError("unknown manifest scenario ID: " + ", ".join(sorted(unknown)))
    requested_set = set(selected)
    return tuple(scenario_id for scenario_id in declared if scenario_id in requested_set)


def _selected_arms(
    manifest: ExperimentManifest,
    requested: Iterable[ExperimentArm] | None,
) -> tuple[ExperimentArm, ...]:
    if requested is None:
        return manifest.arms
    try:
        selected = tuple(requested)
    except TypeError as error:
        raise WorkflowError("arms must be iterable") from error
    if not selected or any(not isinstance(item, ExperimentArm) for item in selected):
        raise WorkflowError("arms must contain ExperimentArm values")
    if len(set(selected)) != len(selected):
        raise WorkflowError("arms must not contain duplicates")
    unselected = set(selected) - set(manifest.arms)
    if unselected:
        raise WorkflowError("arm is not selected in manifest: "
                            + ", ".join(sorted(arm.value for arm in unselected)))
    selected_set = set(selected)
    return tuple(arm for arm in manifest.arms if arm in selected_set)


def _validate_profile_pin(
    profile: CorpusExperimentProfile,
    manifest_profile: ManifestProfile,
) -> None:
    actual_hash = profile.factories[ExperimentArm.API_ONLY].configuration.settings[
        "profile"
    ]["content_hash"]
    if (
        profile.profile_id != manifest_profile.profile_id
        or profile.version != manifest_profile.profile_version
        or profile.family is not manifest_profile.family
        or actual_hash != manifest_profile.content_hash
    ):
        raise WorkflowError("profile changed after the experiment manifest was loaded")
