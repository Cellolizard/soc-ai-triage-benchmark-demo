"""Load versioned manifests for experiments spanning scenario profiles."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arm_capabilities import DECISION_MODEL_ARMS, LEGACY_ARMS, service_for_arm
from .corpus_profile import CorpusExperimentProfile
from .domain import ArtifactRef, ExperimentArm, RunMode, ScenarioFamily
from .errors import WorkflowError
from .scenario_profiles import load_corpus_profile


_MANIFEST_FIELDS = {
    "schema_version", "experiment_id", "run_group", "trial_index", "mode",
    "baseline_arm", "arms", "profile_setting_overrides", "profiles",
}
_PROFILE_FIELDS = {
    "path", "content_hash", "profile_id", "profile_version", "scenario_family",
    "scenario_ids", "input_hashes",
}
_CONTENT_HASH_PATTERN = re.compile(r"[0-9a-f]{64}")
_EXPERIMENT_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_RUN_GROUP_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_LEGACY_ARM_VALUES = frozenset(arm.value for arm in LEGACY_ARMS)
_DECISION_SERVICES = {
    arm.value: service_for_arm(arm) for arm in DECISION_MODEL_ARMS
}
_SERVICE_APIS = {
    "typesafe_systemone": ("typesafe", "v1"),
    "google_decisions": ("google", "v1beta"),
}


@dataclass(frozen=True, slots=True)
class PinnedInput:
    """Identify one external file used by a pinned profile."""

    path: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class ManifestScenario:
    """Identify a pinned scenario and its referenced SOP bundle."""

    scenario_id: str
    scenario_ref: ArtifactRef
    sop_bundle_ref: ArtifactRef


@dataclass(frozen=True, slots=True)
class ManifestProfile:
    """Identify a pinned family profile and its selected scenarios."""

    path: Path
    content_hash: str
    profile_id: str
    profile_version: str
    family: ScenarioFamily
    scenarios: tuple[ManifestScenario, ...]
    inputs: tuple[PinnedInput, ...]

    @property
    def scenario_ids(self) -> tuple[str, ...]:
        """Return selected scenario IDs in manifest order."""
        return tuple(scenario.scenario_id for scenario in self.scenarios)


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
    profile_setting_overrides: tuple[str, ...]
    profiles: tuple[ManifestProfile, ...]
    manifest_json: str
    manifest_hash: str

    @property
    def decision_models(self) -> dict[str, dict[str, str]]:
        """Return requested decision bindings without altering canonical JSON."""
        document = json.loads(self.manifest_json)
        bindings = validate_decision_models(document)
        if (
            document["arms"] != [arm.value for arm in self.arms]
            or document["mode"] != self.mode.value
        ):
            raise WorkflowError("manifest decision model binding disagrees with its arms or mode")
        return bindings


def load_experiment_manifest(path: str | Path) -> ExperimentManifest:
    """Load a manifest and verify its profiles, inputs, and scenario selections.

    Args:
        path: Path to the manifest JSON file.

    Returns:
        The validated manifest, resolved profile paths, and canonical manifest hash.

    Raises:
        WorkflowError: If the manifest, profile inputs, or scenario selections are invalid.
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
    validate_decision_models(document)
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
    available_profile_settings: set[str] = set()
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
        if (
            entry["profile_id"] != profile.profile_id
            or entry["profile_version"] != profile.version
            or entry["scenario_family"] != profile.family.value
        ):
            raise WorkflowError(f"profile metadata does not match: {profile_path.name}")
        profile_trials = {factory.trial_index for factory in profile.factories.values()}
        if profile_trials != {trial_index}:
            raise WorkflowError(
                f"profile trial_index must match the manifest: {profile_path.name}"
            )
        for factory in profile.factories.values():
            available_profile_settings.update(factory.configuration.settings)

        scenario_ids = _scenario_ids(entry["scenario_ids"])
        scenarios_by_id = {
            item.scenario.scenario_id: item for item in profile.entries
        }
        available_scenarios = set(scenarios_by_id)
        unknown_scenarios = set(scenario_ids) - available_scenarios
        if unknown_scenarios:
            unknown = ", ".join(sorted(unknown_scenarios))
            raise WorkflowError(f"scenario is not present in profile: {unknown}")
        inputs = _pinned_inputs(
            entry["input_hashes"], profile_path, profile, scenario_ids,
        )
        scenarios = tuple(
            ManifestScenario(
                scenario_id=scenario_id,
                scenario_ref=scenarios_by_id[scenario_id].scenario_ref,
                sop_bundle_ref=scenarios_by_id[scenario_id].scenario.sop_bundle_ref,
            )
            for scenario_id in scenario_ids
        )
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
            scenarios=scenarios,
            inputs=inputs,
        ))

    profile_setting_overrides = _profile_setting_overrides(
        document["profile_setting_overrides"],
        available_profile_settings | {"corpus_execution"},
    )

    return ExperimentManifest(
        manifest_path=manifest_path,
        experiment_id=experiment_id,
        run_group=run_group,
        trial_index=trial_index,
        mode=mode,
        baseline_arm=baseline_arm,
        arms=arms,
        profile_setting_overrides=profile_setting_overrides,
        profiles=tuple(profiles),
        manifest_json=_canonical_json(document),
        manifest_hash=_canonical_hash(document),
    )


def decision_service_for_arm(arm: str) -> str | None:
    """Return the decision service selected by an arm's wire value."""
    return _DECISION_SERVICES.get(arm)


def validate_decision_models(document: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Validate schema-specific arm and requested decision service bindings."""
    version = document.get("schema_version")
    if type(version) is not int or version not in {4, 5}:
        raise WorkflowError("experiment manifest schema_version must be 4 or 5")
    fields = _MANIFEST_FIELDS | ({"decision_models"} if version == 5 else set())
    _require_fields(document, fields, "experiment manifest")
    arms = document["arms"]
    if not isinstance(arms, list) or any(not isinstance(arm, str) for arm in arms):
        raise WorkflowError("experiment manifest arms must contain wire values")
    allowed = _LEGACY_ARM_VALUES if version == 4 else _LEGACY_ARM_VALUES | _DECISION_SERVICES.keys()
    if set(arms) - allowed:
        raise WorkflowError(f"experiment arms are not supported by schema {version}")
    if version == 4:
        return {}
    services = {_DECISION_SERVICES[arm] for arm in arms if arm in _DECISION_SERVICES}
    bindings = document["decision_models"]
    if not isinstance(bindings, dict) or set(bindings) != services:
        raise WorkflowError("decision_models must match exactly the selected decision services")
    for service, binding in bindings.items():
        if not isinstance(binding, dict) or set(binding) != {"provider", "model", "api_revision"}:
            raise WorkflowError("decision model binding fields are invalid")
        provider, revision = _SERVICE_APIS[service]
        model = binding["model"]
        if (
            binding["provider"] != provider or binding["api_revision"] != revision
            or not isinstance(model, str) or not model.strip() or model != model.strip()
        ):
            raise WorkflowError(f"decision model binding is invalid for {service}")
    if "google_decisions" in bindings and document["mode"] != "live":
        raise WorkflowError("Google decision arms require live mode")
    return {service: dict(binding) for service, binding in bindings.items()}


def validate_snapshot_decision_binding(
    manifest_document: dict[str, Any], snapshot_document: dict[str, Any],
) -> None:
    """Verify requested treatment evidence, including snapshots of failed runs."""
    bindings = validate_decision_models(manifest_document)
    if manifest_document["schema_version"] == 4:
        return
    try:
        configuration = snapshot_document["experiment_input"]["spec"]["configuration"]
        if configuration["mode"] != manifest_document["mode"]:
            raise WorkflowError("snapshot decision model binding requires the manifest run mode")
        arm = configuration["arm"]
        if arm not in manifest_document["arms"]:
            raise WorkflowError("snapshot arm has no selected decision model binding")
        service = decision_service_for_arm(arm)
        settings = configuration["settings"]
        if service == "google_decisions":
            expected = {"service": service, **bindings[service]}
            valid = (
                settings.get("decision_model") == expected
                and configuration.get("typesafe_model") is None
            )
        elif service == "typesafe_systemone":
            expected = bindings[service]
            reference = configuration.get("typesafe_model")
            valid = (
                isinstance(reference, dict)
                and reference.get("provider") == expected["provider"]
                and reference.get("model") == expected["model"]
                and "decision_model" not in settings
            )
            if manifest_document["mode"] == "live":
                live = settings.get("live_provider", {}).get("typesafe", {})
                valid = valid and live.get("model") == expected["model"]
        else:
            valid = "decision_model" not in settings and configuration.get("typesafe_model") is None
    except (AttributeError, KeyError, TypeError) as error:
        raise WorkflowError("snapshot decision model binding is missing or invalid") from error
    if not valid:
        raise WorkflowError("snapshot decision model binding does not match the manifest")


def _pinned_inputs(
    value: object,
    profile_path: Path,
    profile: CorpusExperimentProfile,
    scenario_ids: tuple[str, ...],
) -> tuple[PinnedInput, ...]:
    if not isinstance(value, dict):
        raise WorkflowError("input_hashes must be an object")
    if any(
        not isinstance(path, str)
        or not path
        or not isinstance(content_hash, str)
        or not _CONTENT_HASH_PATTERN.fullmatch(content_hash)
        for path, content_hash in value.items()
    ):
        raise WorkflowError("input_hashes must map relative paths to SHA-256 values")

    profile_document = _read_profile_document(profile_path)
    inputs_by_path: dict[str, Path] = {}
    selected_paths = {
        entry.scenario.scenario_id: entry.path
        for entry in profile.entries
        if entry.scenario.scenario_id in scenario_ids
    }
    for scenario_id in scenario_ids:
        scenario_path = selected_paths[scenario_id].resolve()
        _add_input_path(inputs_by_path, profile_path, scenario_path)

    catalog_path = _resolve_profile_input(
        profile_document, "sop_catalog", profile_path,
    )
    _add_input_path(inputs_by_path, profile_path, catalog_path)
    for document_path in _sop_document_paths(catalog_path):
        _add_input_path(inputs_by_path, profile_path, document_path)

    for key in ("mock_scripts", "approval_simulation_scripts"):
        if key in profile_document:
            _add_input_path(
                inputs_by_path,
                profile_path,
                _resolve_profile_input(profile_document, key, profile_path),
            )

    if set(value) != set(inputs_by_path):
        raise WorkflowError("input_hashes must pin exactly the selected profile inputs")
    pinned_inputs = []
    for relative_path, resolved_path in sorted(inputs_by_path.items()):
        try:
            actual_hash = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
        except OSError as error:
            raise WorkflowError(f"cannot read pinned input: {relative_path}") from error
        if value[relative_path] != actual_hash:
            raise WorkflowError(f"input content hash does not match: {relative_path}")
        pinned_inputs.append(PinnedInput(relative_path, actual_hash))
    return tuple(pinned_inputs)


def _read_profile_document(profile_path: Path) -> dict[str, Any]:
    try:
        document = json.loads(
            profile_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load pinned profile inputs") from error
    if not isinstance(document, dict):
        raise WorkflowError("pinned profile must be a JSON object")
    return document


def _resolve_profile_input(
    document: dict[str, Any], key: str, profile_path: Path,
) -> Path:
    value = document.get(key)
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise WorkflowError(f"profile {key} must be a relative path")
    return (profile_path.parent / value).resolve()


def _sop_document_paths(catalog_path: Path) -> tuple[Path, ...]:
    try:
        catalog = json.loads(
            catalog_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load pinned SOP catalog") from error
    if not isinstance(catalog, dict):
        raise WorkflowError("pinned SOP catalog must be a JSON object")
    documents = catalog.get("documents")
    if documents is None:
        paths = tuple(
            path.resolve()
            for path in catalog_path.parent.rglob("*.md")
            if path.is_file()
        )
    else:
        if not isinstance(documents, list) or any(
            not isinstance(path, str) or not path.strip() or Path(path).is_absolute()
            for path in documents
        ):
            raise WorkflowError("pinned SOP catalog documents must be relative paths")
        paths = tuple((catalog_path.parent / path).resolve() for path in documents)
    if not paths or any(not path.is_file() for path in paths):
        raise WorkflowError("pinned SOP catalog references a missing Markdown document")
    return paths


def _add_input_path(
    inputs_by_path: dict[str, Path], profile_path: Path, input_path: Path,
) -> None:
    if not input_path.is_file():
        raise WorkflowError(f"pinned input does not exist: {input_path.name}")
    relative_path = Path(os.path.relpath(input_path, profile_path.parent)).as_posix()
    if relative_path in inputs_by_path:
        raise WorkflowError("profile input paths must be unique")
    inputs_by_path[relative_path] = input_path


def _canonical_hash(document: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(document).encode("utf-8")).hexdigest()


def _canonical_json(document: dict[str, Any]) -> str:
    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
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


def _profile_setting_overrides(
    value: object,
    available_settings: set[str],
) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise WorkflowError("profile_setting_overrides must be a list of setting names")
    if len(set(value)) != len(value):
        raise WorkflowError("profile_setting_overrides must not contain duplicates")
    unknown = set(value) - available_settings
    if unknown:
        names = ", ".join(sorted(unknown))
        raise WorkflowError(f"profile setting overrides are not present in profile settings: {names}")
    return tuple(value)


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
