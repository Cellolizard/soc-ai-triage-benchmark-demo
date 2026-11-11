"""Persist experiment manifests and run membership in SQLite."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .domain import ArtifactRef, Evaluation, ExperimentArm, RunMode, ScenarioFamily
from .errors import WorkflowError
from .experiment_manifest import validate_decision_models, validate_snapshot_decision_binding
from .run_records import (
    ExperimentRunMembership, RunConflictError, RunFormatError, RunSnapshot,
    RunStoreError, StoredExperimentManifest,
)

if TYPE_CHECKING:
    from .experiment_manifest import ExperimentManifest


class _RunStoreAccess(Protocol):
    """Expose the run operations needed for experiment persistence."""

    _read_only: bool
    _schema_version: int

    def _require_connection(self) -> sqlite3.Connection: ...

    def _save_snapshot_records(
        self, connection: sqlite3.Connection, snapshots: Iterable[RunSnapshot],
    ) -> None: ...

    def _save_evaluation_records(
        self, connection: sqlite3.Connection, evaluations: Iterable[Evaluation],
    ) -> None: ...

    def get(self, run_id: str) -> RunSnapshot | None: ...


class SqliteExperimentStore:
    """Store immutable experiment definitions and their run slots."""

    def __init__(self, run_store: _RunStoreAccess) -> None:
        """Create an experiment store that shares a run store connection."""
        self._run_store = run_store

    def register(self, manifest: ExperimentManifest) -> None:
        """Register an immutable manifest or reject a conflicting experiment ID."""
        connection = self._require_writable_schema()
        record = _stored_manifest(manifest)
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _register_manifest(connection, record)
        except (sqlite3.Error, OverflowError, UnicodeError):
            raise RunStoreError("Could not register experiment manifest") from None

    def save_runs(
        self,
        manifest: ExperimentManifest,
        snapshots: Iterable[RunSnapshot],
        evaluations: Iterable[Evaluation] = (),
    ) -> None:
        """Save registration, snapshots, evaluations, and membership atomically."""
        connection = self._require_writable_schema()
        record = _stored_manifest(manifest)
        try:
            snapshot_batch = tuple(snapshots)
            evaluation_batch = tuple(evaluations)
        except TypeError:
            raise RunStoreError("Experiment records must be iterable") from None
        if any(not isinstance(item, RunSnapshot) for item in snapshot_batch):
            raise RunStoreError("Snapshots must be RunSnapshot values")
        if any(not isinstance(item, Evaluation) for item in evaluation_batch):
            raise RunStoreError("Evaluations must be Evaluation values")
        memberships = _validate_manifest_batch(manifest, snapshot_batch, evaluation_batch)
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _register_manifest(connection, record)
                self._run_store._save_snapshot_records(connection, snapshot_batch)
                self._run_store._save_evaluation_records(connection, evaluation_batch)
                for membership in memberships:
                    _save_membership(connection, membership)
        except (sqlite3.Error, OverflowError, UnicodeError):
            raise RunStoreError("Could not save experiment run records") from None

    def get_manifest(self, experiment_id: str) -> StoredExperimentManifest | None:
        """Return a verified manifest without loading its source files."""
        connection = self._run_store._require_connection()
        if not isinstance(experiment_id, str) or not experiment_id:
            raise RunStoreError("Experiment ID must be a non-empty string")
        if self._run_store._schema_version < 3:
            return None
        try:
            row = connection.execute(
                "SELECT experiment_id, trial_index, manifest_json, manifest_hash "
                "FROM experiment_manifests WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not read experiment manifest") from None
        if row is None:
            return None
        try:
            record = StoredExperimentManifest(
                experiment_id=row["experiment_id"],
                trial_index=row["trial_index"],
                manifest_json=row["manifest_json"],
                manifest_hash=row["manifest_hash"],
            )
            validate_decision_models(json.loads(record.manifest_json))
            return record
        except (RunFormatError, WorkflowError):
            raise RunStoreError("Stored experiment manifest is invalid") from None

    def list_manifests(self) -> tuple[StoredExperimentManifest, ...]:
        """List verified manifests in stable experiment and trial order."""
        connection = self._run_store._require_connection()
        if self._run_store._schema_version < 3:
            return ()
        try:
            rows = connection.execute(
                "SELECT experiment_id, trial_index, manifest_json, manifest_hash "
                "FROM experiment_manifests "
                "ORDER BY experiment_id, trial_index"
            ).fetchall()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not list experiment manifests") from None
        try:
            records = tuple(
                StoredExperimentManifest(
                    experiment_id=row["experiment_id"],
                    trial_index=row["trial_index"],
                    manifest_json=row["manifest_json"],
                    manifest_hash=row["manifest_hash"],
                )
                for row in rows
            )
            for record in records:
                validate_decision_models(json.loads(record.manifest_json))
            return records
        except (RunFormatError, WorkflowError):
            raise RunStoreError("Stored experiment manifest is invalid") from None

    def list_memberships(
        self, experiment_id: str, *, trial_index: int,
    ) -> tuple[ExperimentRunMembership, ...]:
        """Return memberships verified against their manifest and snapshots."""
        connection = self._run_store._require_connection()
        if not isinstance(experiment_id, str) or not experiment_id:
            raise RunStoreError("Experiment ID must be a non-empty string")
        if type(trial_index) is not int or trial_index < 0:
            raise RunStoreError("Experiment trial index must be a non-negative integer")
        if self._run_store._schema_version < 3:
            return ()
        try:
            rows = connection.execute(
                "SELECT experiment_id, trial_index, scenario_id, arm, run_id, "
                "scenario_family, profile_id, profile_version, profile_hash, mode "
                "FROM experiment_run_memberships "
                "WHERE experiment_id = ? AND trial_index = ? "
                "ORDER BY scenario_id, arm, run_id",
                (experiment_id, trial_index),
            ).fetchall()
            stored_manifest = self.get_manifest(experiment_id)
            if stored_manifest is None:
                if rows:
                    raise RunStoreError("Experiment memberships have no manifest")
                return ()
            document = json.loads(stored_manifest.manifest_json)
            memberships = []
            for row in rows:
                membership = _load_membership(row)
                snapshot = self._run_store.get(membership.run_id)
                if snapshot is None:
                    raise RunStoreError("Experiment membership references a missing run")
                _validate_membership(document, membership, snapshot)
                memberships.append(membership)
            return tuple(memberships)
        except RunStoreError:
            raise
        except (sqlite3.Error, KeyError, TypeError, ValueError, UnicodeError):
            raise RunStoreError("Could not list experiment memberships") from None

    def _require_writable_schema(self) -> sqlite3.Connection:
        if self._run_store._read_only:
            raise RunStoreError("Run database is read-only")
        if self._run_store._schema_version < 3:
            raise RunStoreError("Run database does not support experiment membership")
        return self._run_store._require_connection()


def create_experiment_tables(connection: sqlite3.Connection) -> None:
    """Create the version 3 experiment registry and membership tables."""
    connection.execute(
        """CREATE TABLE experiment_manifests (
            experiment_id TEXT PRIMARY KEY NOT NULL,
            trial_index INTEGER NOT NULL CHECK (trial_index >= 0),
            manifest_json TEXT NOT NULL,
            manifest_hash TEXT NOT NULL,
            UNIQUE (experiment_id, trial_index)
        )"""
    )
    connection.execute(
        """CREATE TABLE experiment_run_memberships (
            experiment_id TEXT NOT NULL,
            trial_index INTEGER NOT NULL CHECK (trial_index >= 0),
            scenario_id TEXT NOT NULL,
            arm TEXT NOT NULL,
            run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
            scenario_family TEXT NOT NULL,
            profile_id TEXT NOT NULL,
            profile_version TEXT NOT NULL,
            profile_hash TEXT NOT NULL,
            mode TEXT NOT NULL,
            PRIMARY KEY (experiment_id, trial_index, scenario_id, arm),
            UNIQUE (experiment_id, run_id),
            FOREIGN KEY (experiment_id, trial_index)
                REFERENCES experiment_manifests(experiment_id, trial_index)
                ON DELETE RESTRICT
        )"""
    )
    connection.execute(
        "CREATE INDEX experiment_memberships_run "
        "ON experiment_run_memberships (run_id)"
    )


def _stored_manifest(manifest: ExperimentManifest) -> StoredExperimentManifest:
    from .experiment_manifest import ExperimentManifest

    if not isinstance(manifest, ExperimentManifest):
        raise RunStoreError("Manifest must be an ExperimentManifest")
    try:
        record = StoredExperimentManifest(
            experiment_id=manifest.experiment_id,
            trial_index=manifest.trial_index,
            manifest_json=manifest.manifest_json,
            manifest_hash=manifest.manifest_hash,
        )
        document = json.loads(record.manifest_json)
        _validate_manifest_object(manifest, document)
        return record
    except (RunFormatError, WorkflowError, KeyError, TypeError, ValueError, AttributeError):
        raise RunStoreError("Experiment manifest is inconsistent") from None


def _validate_manifest_object(manifest: ExperimentManifest, document: dict[str, Any]) -> None:
    validate_decision_models(document)
    if (
        document.get("experiment_id") != manifest.experiment_id
        or document.get("run_group") != manifest.run_group
        or document.get("trial_index") != manifest.trial_index
        or document.get("mode") != manifest.mode.value
        or document.get("baseline_arm") != manifest.baseline_arm.value
        or document.get("arms") != [arm.value for arm in manifest.arms]
        or document.get("profile_setting_overrides")
        != list(manifest.profile_setting_overrides)
        or not isinstance(document.get("profiles"), list)
        or len(document["profiles"]) != len(manifest.profiles)
    ):
        raise RunFormatError("manifest fields do not match the loaded manifest")
    for entry, profile in zip(document["profiles"], manifest.profiles, strict=True):
        path_value = entry.get("path") if isinstance(entry, dict) else None
        if (
            not isinstance(entry, dict)
            or not isinstance(path_value, str)
            or Path(path_value).is_absolute()
            or (manifest.manifest_path.parent / path_value).resolve() != profile.path.resolve()
            or entry.get("content_hash") != profile.content_hash
            or entry.get("profile_id") != profile.profile_id
            or entry.get("profile_version") != profile.profile_version
            or entry.get("scenario_family") != profile.family.value
            or entry.get("scenario_ids") != list(profile.scenario_ids)
            or entry.get("input_hashes")
            != {item.path: item.content_hash for item in profile.inputs}
        ):
            raise RunFormatError("manifest profile does not match its loaded inputs")


def _register_manifest(
    connection: sqlite3.Connection,
    manifest: StoredExperimentManifest,
) -> None:
    existing = connection.execute(
        "SELECT trial_index, manifest_json, manifest_hash FROM experiment_manifests "
        "WHERE experiment_id = ?",
        (manifest.experiment_id,),
    ).fetchone()
    if existing is not None:
        if (
            existing["trial_index"] != manifest.trial_index
            or existing["manifest_json"] != manifest.manifest_json
            or existing["manifest_hash"] != manifest.manifest_hash
        ):
            raise RunConflictError("Experiment ID already has a different manifest")
        return
    connection.execute(
        "INSERT INTO experiment_manifests "
        "(experiment_id, trial_index, manifest_json, manifest_hash) VALUES (?, ?, ?, ?)",
        (
            manifest.experiment_id,
            manifest.trial_index,
            manifest.manifest_json,
            manifest.manifest_hash,
        ),
    )


def _validate_manifest_batch(
    manifest: ExperimentManifest,
    snapshots: Iterable[RunSnapshot],
    evaluations: Iterable[Evaluation],
) -> tuple[ExperimentRunMembership, ...]:
    memberships = tuple(_membership_for_snapshot(manifest, item) for item in snapshots)
    run_ids = {item.run_id for item in memberships}
    if any(item.run_ref.artifact_id not in run_ids for item in evaluations):
        raise RunStoreError("Experiment evaluations must reference submitted snapshots")
    return memberships


def _membership_for_snapshot(
    manifest: ExperimentManifest,
    snapshot: RunSnapshot,
) -> ExperimentRunMembership:
    summary = snapshot.summary
    profile = next(
        (item for item in manifest.profiles if summary.scenario_id in item.scenario_ids),
        None,
    )
    if profile is None:
        raise RunStoreError("Scenario is not selected in the experiment manifest")
    if summary.arm not in manifest.arms:
        raise RunStoreError("Run arm is not selected in the experiment manifest")
    if summary.mode is not manifest.mode:
        raise RunStoreError("Run mode does not match the experiment manifest")
    expected_prefix = (
        f"{manifest.run_group}-{summary.arm.value}-trial-{manifest.trial_index}-"
    )
    suffix = summary.run_id.removeprefix(expected_prefix)
    if (
        not summary.run_id.startswith(expected_prefix)
        or len(suffix) != 64
        or any(character not in "0123456789abcdef" for character in suffix)
    ):
        raise RunStoreError("Run ID does not match the experiment manifest")
    scenario = next(item for item in profile.scenarios if item.scenario_id == summary.scenario_id)
    document = snapshot.to_dict()
    spec = document["experiment_input"]["spec"]
    settings_profile = spec["configuration"]["settings"].get("profile")
    if (
        spec["scenario_ref"] != _artifact_reference(scenario.scenario_ref)
        or spec["sop_bundle_ref"] != _artifact_reference(scenario.sop_bundle_ref)
        or not isinstance(settings_profile, dict)
        or settings_profile.get("content_hash") != profile.content_hash
        or settings_profile.get("profile_id") != profile.profile_id
        or settings_profile.get("version") != profile.profile_version
    ):
        raise RunStoreError("Run evidence does not match its pinned profile")
    _validate_snapshot_binding(json.loads(manifest.manifest_json), document)
    return ExperimentRunMembership(
        experiment_id=manifest.experiment_id,
        trial_index=manifest.trial_index,
        scenario_id=summary.scenario_id,
        arm=summary.arm,
        run_id=summary.run_id,
        scenario_family=profile.family,
        profile_id=profile.profile_id,
        profile_version=profile.profile_version,
        profile_hash=profile.content_hash,
        mode=manifest.mode,
    )


def _artifact_reference(reference: ArtifactRef) -> dict[str, str]:
    return {
        "artifact_id": reference.artifact_id,
        "version": reference.version,
        "content_hash": reference.content_hash,
    }


def _save_membership(
    connection: sqlite3.Connection,
    membership: ExperimentRunMembership,
) -> None:
    existing = connection.execute(
        "SELECT experiment_id, trial_index, scenario_id, arm, run_id, "
        "scenario_family, profile_id, profile_version, profile_hash, mode "
        "FROM experiment_run_memberships "
        "WHERE experiment_id = ? AND trial_index = ? AND scenario_id = ? AND arm = ?",
        (
            membership.experiment_id,
            membership.trial_index,
            membership.scenario_id,
            membership.arm.value,
        ),
    ).fetchone()
    values = _membership_values(membership)
    if existing is not None:
        if tuple(existing) != values:
            raise RunConflictError("Experiment slot already has a different run")
        return
    connection.execute(
        "INSERT INTO experiment_run_memberships "
        "(experiment_id, trial_index, scenario_id, arm, run_id, scenario_family, "
        "profile_id, profile_version, profile_hash, mode) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        values,
    )


def _membership_values(
    membership: ExperimentRunMembership,
) -> tuple[str | int, ...]:
    return (
        membership.experiment_id,
        membership.trial_index,
        membership.scenario_id,
        membership.arm.value,
        membership.run_id,
        membership.scenario_family.value,
        membership.profile_id,
        membership.profile_version,
        membership.profile_hash,
        membership.mode.value,
    )


def _load_membership(row: sqlite3.Row) -> ExperimentRunMembership:
    try:
        return ExperimentRunMembership(
            experiment_id=row["experiment_id"],
            trial_index=row["trial_index"],
            scenario_id=row["scenario_id"],
            arm=ExperimentArm(row["arm"]),
            run_id=row["run_id"],
            scenario_family=ScenarioFamily(row["scenario_family"]),
            profile_id=row["profile_id"],
            profile_version=row["profile_version"],
            profile_hash=row["profile_hash"],
            mode=RunMode(row["mode"]),
        )
    except (KeyError, TypeError, ValueError):
        raise RunStoreError("Stored experiment membership is invalid") from None


def _validate_membership(
    manifest_document: dict[str, Any],
    membership: ExperimentRunMembership,
    snapshot: RunSnapshot,
) -> None:
    try:
        profile = next(
            item for item in manifest_document["profiles"]
            if membership.scenario_id in item["scenario_ids"]
        )
        summary = snapshot.summary
        run_document = snapshot.to_dict()
        spec = run_document["experiment_input"]["spec"]
        run_profile = spec["configuration"]["settings"].get("profile")
        prefix = (
            f"{manifest_document['run_group']}-{membership.arm.value}-trial-"
            f"{membership.trial_index}-"
        )
        suffix = membership.run_id.removeprefix(prefix)
        is_valid = (
            membership.experiment_id == manifest_document["experiment_id"]
            and membership.trial_index == manifest_document["trial_index"]
            and membership.arm.value in manifest_document["arms"]
            and membership.mode.value == manifest_document["mode"]
            and membership.scenario_id in profile["scenario_ids"]
            and membership.scenario_family.value == profile["scenario_family"]
            and membership.profile_id == profile["profile_id"]
            and membership.profile_version == profile["profile_version"]
            and membership.profile_hash == profile["content_hash"]
            and summary.run_id == membership.run_id
            and summary.scenario_id == membership.scenario_id
            and summary.arm is membership.arm
            and summary.mode is membership.mode
            and membership.run_id.startswith(prefix)
            and len(suffix) == 64
            and all(character in "0123456789abcdef" for character in suffix)
            and spec["scenario_ref"]["artifact_id"] == membership.scenario_id
            and isinstance(run_profile, dict)
            and run_profile.get("profile_id") == membership.profile_id
            and run_profile.get("version") == membership.profile_version
            and run_profile.get("content_hash") == membership.profile_hash
        )
    except (KeyError, TypeError, ValueError, StopIteration):
        is_valid = False
    if not is_valid:
        raise RunStoreError("Stored experiment membership does not match its run")
    _validate_snapshot_binding(manifest_document, run_document)


def _validate_snapshot_binding(
    manifest_document: dict[str, Any], run_document: dict[str, Any],
) -> None:
    try:
        validate_snapshot_decision_binding(manifest_document, run_document)
    except WorkflowError as error:
        raise RunStoreError("Run decision model binding does not match its manifest") from error
