"""Load versioned manifests for experiments spanning scenario profiles."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .domain import ExperimentArm, RunMode, ScenarioFamily
from .errors import WorkflowError
from .scenario_profiles import load_corpus_profile


_MANIFEST_FIELDS = {
    "schema_version", "experiment_id", "run_group", "trial_index", "mode",
    "baseline_arm", "arms", "profiles",
}
_PROFILE_FIELDS = {"path", "content_hash", "scenario_ids"}
_CONTENT_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
_EXPERIMENT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RUN_GROUP_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


@dataclass(frozen=True, slots=True)
class ManifestProfile:
    """Identify a pinned family profile and its selected scenarios."""

    path: Path
    content_hash: str
    profile_id: str
    profile_version: str
    family: ScenarioFamily
    scenario_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExperimentManifest:
    """Describe the run cohort and profile selections for one experiment."""

    manifest_path: Path
    experiment_id: str
    run_group: str
    trial_index: int
    mode: RunMode
    baseline_arm: ExperimentArm
    arms: tuple[ExperimentArm, ...]
    profiles: tuple[ManifestProfile, ...]


def load_experiment_manifest(path: str | Path) -> ExperimentManifest:
    """Load a manifest and verify its profile and scenario pins.

    Args:
        path: Path to the manifest JSON file.

    Returns:
        The validated experiment manifest with resolved profile paths.

    Raises:
        WorkflowError: If the manifest, profile pins, or scenario selections are invalid.
    """
    manifest_path = Path(path).resolve()
    try:
        document = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load experiment manifest") from error
    if not isinstance(document, dict):
        raise WorkflowError("experiment manifest must be a JSON object")
    _require_fields(document, _MANIFEST_FIELDS, "experiment manifest")

    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise WorkflowError("experiment manifest schema_version must be 1")
    experiment_id = _match_identifier(
        document["experiment_id"], _EXPERIMENT_ID_PATTERN, "experiment_id",
    )
    run_group = _match_identifier(
        document["run_group"], _RUN_GROUP_PATTERN, "run_group",
    )
    trial_index = document["trial_index"]
    if type(trial_index) is not int or trial_index < 0:
        raise WorkflowError("trial_index must be a non-negative integer")
    try:
        mode = RunMode(document["mode"])
    except (TypeError, ValueError) as error:
        raise WorkflowError("mode must be mock or live") from error
    if mode not in {RunMode.MOCK, RunMode.LIVE}:
        raise WorkflowError("mode must be mock or live")

    arms = _arms(document["arms"])
    try:
        baseline_arm = ExperimentArm(document["baseline_arm"])
    except (TypeError, ValueError) as error:
        raise WorkflowError("baseline_arm must be a valid experiment arm") from error
    if baseline_arm not in arms:
        raise WorkflowError("baseline_arm must be selected in arms")

    profile_entries = document["profiles"]
    if not isinstance(profile_entries, list) or not profile_entries:
        raise WorkflowError("profiles must be a non-empty list")
    profiles = []
    seen_paths: set[Path] = set()
    seen_scenarios: set[str] = set()
    for entry in profile_entries:
        if not isinstance(entry, dict):
            raise WorkflowError("each profile entry must be a JSON object")
        _require_fields(entry, _PROFILE_FIELDS, "profile entry")
        profile_path = _resolve_profile_path(entry["path"], manifest_path)
        if profile_path in seen_paths:
            raise WorkflowError("profile paths must be unique")
        seen_paths.add(profile_path)

        content_hash = entry["content_hash"]
        if not isinstance(content_hash, str) or not _CONTENT_HASH_PATTERN.fullmatch(content_hash):
            raise WorkflowError("profile content_hash must be a lowercase SHA-256 value")
        try:
            profile = load_corpus_profile(profile_path)
        except WorkflowError as error:
            raise WorkflowError("cannot load a pinned corpus profile") from error
        actual_hash = profile.factories[ExperimentArm.API_ONLY].configuration.settings[
            "profile"
        ]["content_hash"]
        if content_hash != actual_hash:
            raise WorkflowError(f"profile content hash does not match: {profile_path.name}")
        profile_trials = {factory.trial_index for factory in profile.factories.values()}
        if profile_trials != {trial_index}:
            raise WorkflowError(
                f"profile trial_index must match the manifest: {profile_path.name}"
            )

        scenario_ids = _scenario_ids(entry["scenario_ids"])
        available_scenarios = {item.scenario.scenario_id for item in profile.entries}
        unknown_scenarios = set(scenario_ids) - available_scenarios
        if unknown_scenarios:
            unknown = ", ".join(sorted(unknown_scenarios))
            raise WorkflowError(f"scenario is not present in profile: {unknown}")
        duplicate_scenarios = seen_scenarios.intersection(scenario_ids)
        if duplicate_scenarios:
            duplicate = ", ".join(sorted(duplicate_scenarios))
            raise WorkflowError(f"scenario IDs must be unique across profiles: {duplicate}")
        seen_scenarios.update(scenario_ids)
        profiles.append(ManifestProfile(
            path=profile_path,
            content_hash=content_hash,
            profile_id=profile.profile_id,
            profile_version=profile.version,
            family=profile.family,
            scenario_ids=scenario_ids,
        ))

    return ExperimentManifest(
        manifest_path=manifest_path,
        experiment_id=experiment_id,
        run_group=run_group,
        trial_index=trial_index,
        mode=mode,
        baseline_arm=baseline_arm,
        arms=arms,
        profiles=tuple(profiles),
    )


def _arms(value: object) -> tuple[ExperimentArm, ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise WorkflowError("arms must select at least two experiment arms")
    try:
        arms = tuple(ExperimentArm(item) for item in value)
    except (TypeError, ValueError) as error:
        raise WorkflowError("arms must contain valid experiment arms") from error
    if len(set(arms)) != len(arms):
        raise WorkflowError("arms must not contain duplicates")
    return arms


def _scenario_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise WorkflowError("scenario_ids must be a non-empty list")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise WorkflowError("scenario_ids must contain non-empty strings")
    if len(set(value)) != len(value):
        raise WorkflowError("scenario_ids must not contain duplicates")
    return tuple(value)


def _resolve_profile_path(value: object, manifest_path: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError("profile path must be a non-empty relative path")
    relative_path = Path(value)
    if relative_path.is_absolute():
        raise WorkflowError("profile path must be relative to the manifest")
    profile_path = (manifest_path.parent / relative_path).resolve()
    if not profile_path.is_file():
        raise WorkflowError(f"pinned profile does not exist: {relative_path}")
    return profile_path


def _require_fields(record: dict[str, Any], fields: set[str], name: str) -> None:
    if set(record) != fields:
        raise WorkflowError(f"{name} fields are invalid")


def _match_identifier(value: object, pattern: re.Pattern[str], name: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise WorkflowError(f"{name} is invalid")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("experiment manifest must not contain duplicate keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"experiment manifest contains invalid value: {value}")
