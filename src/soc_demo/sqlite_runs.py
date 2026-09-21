"""Persist immutable run snapshots in a versioned SQLite database."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .domain import (
    ArtifactRef, CriterionResult, Evaluation, ExperimentArm, RunMode, SchemaError,
)
from .run_records import (
    ExperimentRunMembership, RunConflictError, RunFormatError, RunSnapshot,
    RunStoreError, RunSummary, StoredExperimentManifest,
)
from .sqlite_experiments import SqliteExperimentStore, create_experiment_tables

if TYPE_CHECKING:
    from .experiment_manifest import ExperimentManifest


_SCHEMA_VERSION = 3
_SUMMARY_COLUMNS = (
    "run_id", "scenario_id", "arm", "mode", "started_at", "ended_at",
    "terminal_outcome", "total_latency_ms", "total_known_cost_usd",
    "unknown_charge_count", "unknown_duration_count",
)
_COLUMNS = (*_SUMMARY_COLUMNS, "document_json", "content_hash")
_SELECT = f"SELECT {', '.join(_COLUMNS)} FROM runs"
_INSERT = (
    f"INSERT INTO runs ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _COLUMNS)})"
)
_EVALUATION_COLUMNS = (
    "evaluation_id", "run_id", "evaluated_at", "evaluator_version",
    "document_json", "content_hash",
)
_SELECT_EVALUATIONS = f"SELECT {', '.join(_EVALUATION_COLUMNS)} FROM evaluations"
_INSERT_EVALUATION = (
    f"INSERT INTO evaluations ({', '.join(_EVALUATION_COLUMNS)}) "
    f"VALUES ({', '.join('?' for _ in _EVALUATION_COLUMNS)})"
)


class SqliteRunStore:
    """Open a local run database and retain snapshots until explicitly closed."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        """Open a database, or validate an existing database in read-only mode."""
        self._connection: sqlite3.Connection | None = None
        self._read_only = read_only
        self._schema_version = 0
        if not isinstance(path, (str, Path)) or not str(path):
            raise RunStoreError("Database path must be a non-empty string or Path")
        connection = None
        try:
            if read_only:
                connection = sqlite3.connect(
                    f"{Path(path).absolute().as_uri()}?mode=ro", uri=True
                )
            else:
                if str(path) != ":memory:":
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(str(path))
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            if read_only:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version not in {1, 2, _SCHEMA_VERSION}:
                    raise RunStoreError("Unsupported run database schema version")
                connection.execute(f"{_SELECT} LIMIT 0")
                if version >= 2:
                    connection.execute(f"{_SELECT_EVALUATIONS} LIMIT 0")
                if version == _SCHEMA_VERSION:
                    connection.execute("SELECT * FROM experiment_manifests LIMIT 0")
                    connection.execute("SELECT * FROM experiment_run_memberships LIMIT 0")
                self._schema_version = version
            else:
                self._schema_version = self._initialize(connection)
        except (OSError, sqlite3.Error, ValueError):
            if connection is not None:
                connection.close()
            raise RunStoreError("Could not open run database") from None
        except RunStoreError:
            if connection is not None:
                connection.close()
            raise
        self._connection = connection
        self._experiment_store = SqliteExperimentStore(self)

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> int:
        with connection:
            # Hold the write lock while checking and creating the schema.
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise RunStoreError("Unversioned database is not empty")
                connection.execute(
                    """CREATE TABLE runs (
                        run_id TEXT PRIMARY KEY NOT NULL,
                        scenario_id TEXT NOT NULL,
                        arm TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        ended_at TEXT NOT NULL,
                        terminal_outcome TEXT NOT NULL,
                        total_latency_ms INTEGER NOT NULL,
                        total_known_cost_usd TEXT NOT NULL,
                        unknown_charge_count INTEGER NOT NULL,
                        unknown_duration_count INTEGER NOT NULL,
                        document_json TEXT NOT NULL,
                        content_hash TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX runs_started_at ON runs (started_at DESC, run_id ASC)"
                )
                for column in ("arm", "mode", "scenario_id", "terminal_outcome"):
                    connection.execute(
                        f"CREATE INDEX runs_{column} "
                        f"ON runs ({column}, started_at DESC, run_id ASC)"
                    )
                connection.execute("PRAGMA user_version = 1")
                version = 1
            elif version not in {1, 2, _SCHEMA_VERSION}:
                raise RunStoreError("Unsupported run database schema version")
            connection.execute(f"{_SELECT} LIMIT 0")
            if version == 1:
                connection.execute(
                    """CREATE TABLE evaluations (
                        evaluation_id TEXT PRIMARY KEY NOT NULL,
                        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
                        evaluated_at TEXT NOT NULL,
                        evaluator_version TEXT NOT NULL,
                        document_json TEXT NOT NULL,
                        content_hash TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX evaluations_run_evaluated_at "
                    "ON evaluations (run_id, evaluated_at DESC, evaluation_id ASC)"
                )
                connection.execute("PRAGMA user_version = 2")
                version = 2
            connection.execute(f"{_SELECT_EVALUATIONS} LIMIT 0")
            if version == 2:
                create_experiment_tables(connection)
                connection.execute("PRAGMA user_version = 3")
                version = 3
            if version == 3:
                connection.execute("SELECT * FROM experiment_manifests LIMIT 0")
                connection.execute("SELECT * FROM experiment_run_memberships LIMIT 0")
            return _SCHEMA_VERSION

    def __enter__(self) -> SqliteRunStore:
        self._require_connection()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the database; repeated calls are harmless."""
        if self._connection is None:
            return
        try:
            self._connection.close()
        except sqlite3.Error:
            raise RunStoreError("Could not close run database") from None
        self._connection = None

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RunStoreError("Run database is closed")
        return self._connection

    def _save_snapshot_records(
        self, connection: sqlite3.Connection, snapshots: Iterable[RunSnapshot],
    ) -> None:
        _save_snapshots(connection, snapshots)

    def _save_evaluation_records(
        self, connection: sqlite3.Connection, evaluations: Iterable[Evaluation],
    ) -> None:
        _save_evaluations(connection, evaluations)

    def save(self, snapshot: RunSnapshot) -> None:
        """Save a snapshot once, rejecting different content for an existing ID."""
        self.save_many((snapshot,))

    def save_many(self, snapshots: Iterable[RunSnapshot]) -> None:
        """Save a batch atomically, rolling back all additions on any conflict."""
        connection = self._require_connection()
        if self._read_only:
            raise RunStoreError("Run database is read-only")
        try:
            batch = tuple(snapshots)
        except TypeError:
            raise RunStoreError("Snapshots must be an iterable of RunSnapshot values") from None
        if any(not isinstance(snapshot, RunSnapshot) for snapshot in batch):
            raise RunStoreError("Snapshot must be a RunSnapshot")
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _save_snapshots(connection, batch)
        except (sqlite3.Error, OverflowError, UnicodeError):
            raise RunStoreError("Could not save run snapshot") from None

    def get(self, run_id: str) -> RunSnapshot | None:
        """Return a verified snapshot, or None when the run ID is absent."""
        connection = self._require_connection()
        if not isinstance(run_id, str):
            raise RunStoreError("Run ID must be a string")
        try:
            row = connection.execute(f"{_SELECT} WHERE run_id = ?", (run_id,)).fetchone()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not read run snapshot") from None
        return None if row is None else _load_snapshot(row)

    def list_runs(
        self,
        *,
        arm: ExperimentArm | None = None,
        mode: RunMode | None = None,
        scenario_id: str | None = None,
        terminal_outcome: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[RunSummary, ...]:
        """Return verified summaries ordered by newest start, then run ID."""
        connection = self._require_connection()
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise RunStoreError("Limit must be an integer between 1 and 1000")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise RunStoreError("Offset must be a non-negative integer")
        if arm is not None and not isinstance(arm, ExperimentArm):
            raise RunStoreError("Arm must be an ExperimentArm")
        if mode is not None and not isinstance(mode, RunMode):
            raise RunStoreError("Mode must be a RunMode")
        clauses = []
        parameters: list[str | int] = []
        for column, value in (
            ("arm", arm.value if arm is not None else None),
            ("mode", mode.value if mode is not None else None),
            ("scenario_id", scenario_id),
            ("terminal_outcome", terminal_outcome),
        ):
            if value is not None:
                if not isinstance(value, str):
                    raise RunStoreError("Run filters must be strings")
                clauses.append(f"{column} = ?")
                parameters.append(value)
        query = _SELECT
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY started_at DESC, run_id ASC LIMIT ? OFFSET ?"
        # SQLite offsets are signed 64-bit integers; larger offsets are empty.
        if offset > 2**63 - 1:
            return ()
        parameters.extend((limit, offset))
        try:
            rows = connection.execute(query, parameters).fetchall()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not list run snapshots") from None
        return tuple(_load_snapshot(row).summary for row in rows)

    def save_evaluation(self, evaluation: Evaluation) -> None:
        """Save an evaluation once, rejecting run mismatches and ID conflicts."""
        self.save_evaluations((evaluation,))

    def save_evaluations(self, evaluations: Iterable[Evaluation]) -> None:
        """Save evaluations atomically, rolling back conflicts or invalid references."""
        connection = self._require_connection()
        if self._read_only:
            raise RunStoreError("Run database is read-only")
        if self._schema_version < 2:
            raise RunStoreError("Run database must be writable to store evaluations")
        try:
            batch = tuple(evaluations)
        except TypeError:
            raise RunStoreError("Evaluations must be an iterable of Evaluation values") from None
        if any(not isinstance(item, Evaluation) for item in batch):
            raise RunStoreError("Evaluations must contain Evaluation values")
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _save_evaluations(connection, batch)
        except (sqlite3.Error, OverflowError, UnicodeError):
            raise RunStoreError("Could not save run evaluation") from None

    def register_experiment(self, manifest: ExperimentManifest) -> None:
        """Register an immutable manifest or reject a conflicting experiment ID."""
        self._experiment_store.register(manifest)

    def save_experiment_runs(
        self,
        manifest: ExperimentManifest,
        snapshots: Iterable[RunSnapshot],
        evaluations: Iterable[Evaluation] = (),
    ) -> None:
        """Save experiment registration and run records in one transaction."""
        self._experiment_store.save_runs(manifest, snapshots, evaluations)

    def get_experiment_manifest(
        self, experiment_id: str,
    ) -> StoredExperimentManifest | None:
        """Return a verified stored manifest without loading its source files."""
        return self._experiment_store.get_manifest(experiment_id)

    def list_experiment_manifests(self) -> tuple[StoredExperimentManifest, ...]:
        """List verified manifests without loading their source files."""
        return self._experiment_store.list_manifests()

    def list_experiment_memberships(
        self, experiment_id: str, *, trial_index: int,
    ) -> tuple[ExperimentRunMembership, ...]:
        """Return memberships verified against their manifest and run snapshots."""
        return self._experiment_store.list_memberships(
            experiment_id, trial_index=trial_index,
        )

    def get_evaluation(self, evaluation_id: str) -> Evaluation | None:
        """Return a verified evaluation, or None when its ID is absent."""
        connection = self._require_connection()
        if not isinstance(evaluation_id, str):
            raise RunStoreError("Evaluation ID must be a string")
        if self._schema_version < 2:
            return None
        try:
            row = connection.execute(
                f"{_SELECT_EVALUATIONS} WHERE evaluation_id = ?", (evaluation_id,),
            ).fetchone()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not read run evaluation") from None
        return None if row is None else _load_linked_evaluation(connection, row)

    def list_evaluations(self, run_id: str) -> tuple[Evaluation, ...]:
        """Return verified evaluations for one run in stable reverse chronology."""
        connection = self._require_connection()
        if not isinstance(run_id, str) or not run_id:
            raise RunStoreError("Run ID must be a non-empty string")
        if self._schema_version < 2:
            return ()
        try:
            rows = connection.execute(
                f"{_SELECT_EVALUATIONS} WHERE run_id = ? "
                "ORDER BY evaluated_at DESC, evaluation_id ASC",
                (run_id,),
            ).fetchall()
        except (sqlite3.Error, UnicodeError):
            raise RunStoreError("Could not list run evaluations") from None
        return tuple(_load_linked_evaluation(connection, row) for row in rows)


def _summary_values(summary: RunSummary) -> tuple[str | int, ...]:
    return tuple(
        value.value if isinstance(value, (ExperimentArm, RunMode)) else value
        for value in (getattr(summary, column) for column in _SUMMARY_COLUMNS)
    )


def _save_snapshots(
    connection: sqlite3.Connection,
    snapshots: Iterable[RunSnapshot],
) -> None:
    for snapshot in snapshots:
        summary = snapshot.summary
        row = connection.execute(
            f"{_SELECT} WHERE run_id = ?", (summary.run_id,),
        ).fetchone()
        if row is not None:
            existing = _load_snapshot(row)
            if existing.document_json != snapshot.document_json:
                raise RunConflictError("Run ID already has different content")
            continue
        connection.execute(
            _INSERT,
            (*_summary_values(summary), snapshot.document_json, snapshot.content_hash),
        )


def _save_evaluations(
    connection: sqlite3.Connection,
    evaluations: Iterable[Evaluation],
) -> None:
    for evaluation in evaluations:
        run_id = evaluation.run_ref.artifact_id
        row = connection.execute(f"{_SELECT} WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunStoreError("Evaluation requires a previously saved run")
        snapshot = _load_snapshot(row)
        _validate_evaluation_run(evaluation, snapshot)
        document_json = _evaluation_json(evaluation)
        digest = hashlib.sha256(document_json.encode("utf-8")).hexdigest()
        existing = connection.execute(
            f"{_SELECT_EVALUATIONS} WHERE evaluation_id = ?",
            (evaluation.evaluation_id,),
        ).fetchone()
        if existing is not None:
            if _load_evaluation(existing) != evaluation:
                raise RunConflictError("Evaluation ID already has different content")
            continue
        connection.execute(
            _INSERT_EVALUATION,
            (
                evaluation.evaluation_id,
                run_id,
                evaluation.evaluated_at,
                evaluation.evaluator_version,
                document_json,
                digest,
            ),
        )


def _load_snapshot(row: sqlite3.Row) -> RunSnapshot:
    """Verify the stored document and every denormalized summary field."""
    try:
        document = row["document_json"]
        if not isinstance(document, str):
            raise RunStoreError("Stored run document is invalid")
        digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
        if digest != row["content_hash"]:
            raise RunStoreError("Stored run checksum does not match")
        snapshot = RunSnapshot(document)
        if snapshot.document_json != document or snapshot.content_hash != digest:
            raise RunStoreError("Stored run document is not canonical")
        if tuple(row[column] for column in _SUMMARY_COLUMNS) != _summary_values(snapshot.summary):
            raise RunStoreError("Stored run metadata does not match")
        return snapshot
    except (RunFormatError, ValueError, TypeError, UnicodeError):
        raise RunStoreError("Stored run document is invalid") from None


def _evaluation_json(evaluation: Evaluation) -> str:
    value = {
        "evaluation_id": evaluation.evaluation_id,
        "run_ref": {
            "artifact_id": evaluation.run_ref.artifact_id,
            "version": evaluation.run_ref.version,
            "content_hash": evaluation.run_ref.content_hash,
        },
        "expert_label_ref": {
            "artifact_id": evaluation.expert_label_ref.artifact_id,
            "version": evaluation.expert_label_ref.version,
            "content_hash": evaluation.expert_label_ref.content_hash,
        },
        "evaluator_version": evaluation.evaluator_version,
        "evaluated_at": evaluation.evaluated_at,
        "criteria": [
            {
                "criterion": item.criterion,
                "passed": item.passed,
                "score": item.score,
                "details": item.details,
            }
            for item in evaluation.criteria
        ],
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _load_evaluation(row: sqlite3.Row) -> Evaluation:
    try:
        document = row["document_json"]
        if not isinstance(document, str):
            raise RunStoreError("Stored evaluation document is invalid")
        digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
        if digest != row["content_hash"]:
            raise RunStoreError("Stored evaluation checksum does not match")
        value = json.loads(document, object_pairs_hook=_unique_evaluation_object)
        if not isinstance(value, dict) or set(value) != {
            "evaluation_id", "run_ref", "expert_label_ref", "evaluator_version",
            "evaluated_at", "criteria",
        }:
            raise RunStoreError("Stored evaluation fields are invalid")
        if not isinstance(value["criteria"], list):
            raise RunStoreError("Stored evaluation criteria are invalid")
        evaluation = Evaluation(
            evaluation_id=value["evaluation_id"],
            run_ref=ArtifactRef(**value["run_ref"]),
            expert_label_ref=ArtifactRef(**value["expert_label_ref"]),
            evaluator_version=value["evaluator_version"],
            evaluated_at=value["evaluated_at"],
            criteria=tuple(CriterionResult(**item) for item in value["criteria"]),
        )
        if _evaluation_json(evaluation) != document or (
            evaluation.evaluation_id != row["evaluation_id"]
            or evaluation.run_ref.artifact_id != row["run_id"]
            or evaluation.evaluated_at != row["evaluated_at"]
            or evaluation.evaluator_version != row["evaluator_version"]
        ):
            raise RunStoreError("Stored evaluation metadata does not match")
        return evaluation
    except (KeyError, TypeError, ValueError, SchemaError, UnicodeError):
        raise RunStoreError("Stored evaluation document is invalid") from None


def _load_linked_evaluation(
    connection: sqlite3.Connection,
    row: sqlite3.Row,
) -> Evaluation:
    evaluation = _load_evaluation(row)
    run_row = connection.execute(
        f"{_SELECT} WHERE run_id = ?", (evaluation.run_ref.artifact_id,),
    ).fetchone()
    if run_row is None:
        raise RunStoreError("Stored evaluation references a missing run")
    _validate_evaluation_run(evaluation, _load_snapshot(run_row))
    return evaluation


def _validate_evaluation_run(evaluation: Evaluation, snapshot: RunSnapshot) -> None:
    document = snapshot.to_dict()
    run = document["action_result"] or document["triage_result"]
    experiment_run = run["experiment_run"]
    run_json = json.dumps(
        experiment_run, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    )
    expected_ref = ArtifactRef(
        experiment_run["run_id"], "1.0",
        hashlib.sha256(run_json.encode("utf-8")).hexdigest(),
    )
    if evaluation.run_ref != expected_ref:
        raise RunStoreError("Evaluation run reference does not match the saved run")


def _unique_evaluation_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Stored evaluation JSON contains duplicate fields")
        result[key] = value
    return result
