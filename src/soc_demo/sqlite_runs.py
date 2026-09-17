"""Persist immutable run snapshots in a versioned SQLite database."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from .domain import ExperimentArm, RunMode
from .run_records import RunConflictError, RunFormatError, RunSnapshot, RunStoreError, RunSummary


_SCHEMA_VERSION = 1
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


class SqliteRunStore:
    """Open a local run database and retain snapshots until explicitly closed."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        """Open a database, or validate an existing database in read-only mode."""
        self._connection: sqlite3.Connection | None = None
        self._read_only = read_only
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
            if read_only:
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version != _SCHEMA_VERSION:
                    raise RunStoreError("Unsupported run database schema version")
                connection.execute(f"{_SELECT} LIMIT 0")
            else:
                self._initialize(connection)
        except (OSError, sqlite3.Error, ValueError):
            if connection is not None:
                connection.close()
            raise RunStoreError("Could not open run database") from None
        except RunStoreError:
            if connection is not None:
                connection.close()
            raise
        self._connection = connection

    @staticmethod
    def _initialize(connection: sqlite3.Connection) -> None:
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
            elif version != _SCHEMA_VERSION:
                raise RunStoreError("Unsupported run database schema version")
            # A version marker alone does not establish a usable schema.
            connection.execute(f"{_SELECT} LIMIT 0")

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
                for snapshot in batch:
                    summary = snapshot.summary
                    row = connection.execute(
                        f"{_SELECT} WHERE run_id = ?", (summary.run_id,)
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


def _summary_values(summary: RunSummary) -> tuple[str | int, ...]:
    return tuple(
        value.value if isinstance(value, (ExperimentArm, RunMode)) else value
        for value in (getattr(summary, column) for column in _SUMMARY_COLUMNS)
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
