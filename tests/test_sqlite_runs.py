"""Verify local persistence, integrity checks, and SQLite transaction boundaries."""

import hashlib
import json
import sqlite3
import tempfile
import traceback
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from fault_support import LLM_ARMS, make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import (
    ArtifactRef, CriterionResult, Evaluation, ExperimentArm, ReviewOutcome, RunMode,
)
from soc_demo.experiment import DecisionResult
from soc_demo.failures import RunFailure
from soc_demo.models import ModelError
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunConflictError, RunSnapshot, RunStoreError
from soc_demo.sqlite_runs import SqliteRunStore, _evaluation_json, _summary_values
from soc_demo.trace import StageSpan
from soc_demo.typesafe import TypeSafeError
from test_workflow import TIMESTAMP, make_scenario


def make_snapshot(
    arm=ExperimentArm.API_ONLY,
    *,
    run_id=None,
    scenario_id=None,
    mode=RunMode.MOCK,
    started_at=TIMESTAMP,
    outcome=ReviewOutcome.REJECTED,
    failed=False,
):
    scenario = make_scenario()
    if scenario_id is not None:
        scenario = replace(scenario, scenario_id=scenario_id)
    harness = make_harness(arm, scenario, mode=mode, outcome=outcome)
    spec = replace(
        harness.experiment_input.spec,
        run_id=run_id or harness.experiment_input.spec.run_id,
        started_at=started_at,
    )
    harness.experiment_input = replace(harness.experiment_input, spec=spec)
    if failed and arm in LLM_ARMS:
        call_id = "llm-decision-round-1" if arm is ExperimentArm.LLM_ONLY else "api-llm-decision"
        harness.model.responses[call_id] = ModelError("private-provider-error")
    elif failed and arm is ExperimentArm.API_TYPESAFE:
        call_id = next(iter(harness.typesafe.responses))
        harness.typesafe.responses[call_id] = TypeSafeError("private-provider-error")
    if failed and arm is ExperimentArm.API_ONLY:
        failure = DecisionResult(
            decision=None,
            stage_spans=(StageSpan("policy-failed", "policy_evaluation", 0, 0),),
            failure=RunFailure("policy-failed", "policy_error", "WorkflowError"),
        )
        with patch.object(harness.component, "decide", return_value=failure):
            result = harness.run()
    else:
        result = harness.run()
    return capture_run(harness.experiment_input, result)


def make_evaluation(snapshot, *, passed=True):
    run = snapshot.to_dict()["triage_result"]["experiment_run"]
    run_json = json.dumps(run, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return Evaluation(
        evaluation_id="evaluation-1",
        run_ref=ArtifactRef(
            run["run_id"], "1.0", hashlib.sha256(run_json.encode("utf-8")).hexdigest(),
        ),
        expert_label_ref=ArtifactRef("frontier-label-1", "1", "a" * 64),
        evaluator_version="evaluator-v1",
        evaluated_at=TIMESTAMP,
        criteria=(CriterionResult("judgment_accuracy", passed, 1.0 if passed else 0.0),),
    )


class SqliteRunStoreTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.sqlite3"

    def test_reopens_successful_and_failed_snapshots_for_every_arm(self):
        with patch.dict("os.environ", {}, clear=True):
            snapshots = tuple(
                make_snapshot(arm, run_id=f"{arm.value}-{failed}", failed=failed)
                for arm in LEGACY_ARMS
                for failed in (False, True)
            )
        with SqliteRunStore(self.path) as store:
            for snapshot in snapshots:
                store.save(snapshot)
            self.assertIsNone(store.get("absent"))
        with SqliteRunStore(self.path) as reopened:
            self.assertEqual(len(reopened.list_runs()), 10)
            for snapshot in snapshots:
                with self.subTest(run_id=snapshot.summary.run_id):
                    loaded = reopened.get(snapshot.summary.run_id)
                    self.assertEqual(loaded.document_json, snapshot.document_json)
                    self.assertEqual(loaded.content_hash, snapshot.content_hash)
                    self.assertEqual(loaded.summary, snapshot.summary)
                    self.assertEqual(loaded.metrics, snapshot.metrics)
                    self.assertEqual(loaded.schema_version, 1)
                    document = loaded.to_dict()
                    document.clear()
                    self.assertEqual(loaded.to_dict(), snapshot.to_dict())

    def test_creates_parent_directories_and_supports_memory(self):
        nested = self.path.parent / "nested" / "local" / "runs.sqlite3"
        with SqliteRunStore(str(nested)) as store:
            self.assertEqual(store.list_runs(), ())
        self.assertTrue(nested.is_file())
        with SqliteRunStore(":memory:") as store:
            snapshot = make_snapshot()
            store.save(snapshot)
            self.assertEqual(store.get(snapshot.summary.run_id).summary, snapshot.summary)
        with SqliteRunStore(":memory:") as store:
            self.assertEqual(store.list_runs(), ())

    def test_save_is_idempotent_and_conflicts_never_overwrite(self):
        snapshot = make_snapshot()
        conflict = make_snapshot(outcome=ReviewOutcome.APPROVED)
        self.assertEqual(snapshot.summary.run_id, conflict.summary.run_id)
        self.assertNotEqual(snapshot.document_json, conflict.document_json)
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
            store.save(RunSnapshot(snapshot.document_json))
            with self.assertRaises(RunConflictError):
                store.save(conflict)
            self.assertEqual(store.list_runs(), (snapshot.summary,))
            self.assertEqual(
                store.get(snapshot.summary.run_id).document_json, snapshot.document_json
            )
            store.save(make_snapshot(run_id="another-run"))
            self.assertEqual(len(store.list_runs()), 2)

    def test_evaluations_are_immutable_and_bound_to_the_saved_run(self):
        snapshot = make_snapshot()
        evaluation = make_evaluation(snapshot)
        conflict = make_evaluation(snapshot, passed=False)
        wrong_run = replace(evaluation, run_ref=replace(
            evaluation.run_ref, content_hash="0" * 64,
        ))
        with SqliteRunStore(self.path) as store:
            with self.assertRaisesRegex(RunStoreError, "saved run"):
                store.save_evaluation(evaluation)
            store.save(snapshot)
            store.save_evaluation(evaluation)
            store.save_evaluation(evaluation)

            self.assertEqual(store.get_evaluation(evaluation.evaluation_id), evaluation)
            self.assertEqual(store.list_evaluations(snapshot.summary.run_id), (evaluation,))
            self.assertIsNone(store.get_evaluation("missing-evaluation"))
            with self.assertRaisesRegex(RunStoreError, "run reference"):
                store.save_evaluation(wrong_run)
            with self.assertRaisesRegex(RunConflictError, "Evaluation ID"):
                store.save_evaluation(conflict)
            self.assertEqual(store.list_evaluations(snapshot.summary.run_id), (evaluation,))

    def test_saved_evaluation_checksum_does_not_replace_run_reference_validation(self):
        snapshot = make_snapshot()
        evaluation = make_evaluation(snapshot)
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
            store.save_evaluation(evaluation)
            with closing(sqlite3.connect(self.path)) as database, database:
                row = database.execute(
                    "SELECT document_json FROM evaluations WHERE evaluation_id = ?",
                    (evaluation.evaluation_id,),
                ).fetchone()
                document = json.loads(row[0])
                document["run_ref"]["content_hash"] = "0" * 64
                encoded = json.dumps(document, sort_keys=True, separators=(",", ":"))
                database.execute(
                    "UPDATE evaluations SET document_json = ?, content_hash = ? "
                    "WHERE evaluation_id = ?",
                    (encoded, hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
                     evaluation.evaluation_id),
                )

            with self.assertRaisesRegex(RunStoreError, "run reference"):
                store.get_evaluation(evaluation.evaluation_id)

    def test_evaluation_batch_rolls_back_when_an_id_conflicts(self):
        snapshot = make_snapshot()
        evaluation = make_evaluation(snapshot)
        conflict = make_evaluation(snapshot, passed=False)
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)

            with self.assertRaisesRegex(RunConflictError, "Evaluation ID"):
                store.save_evaluations((evaluation, conflict))

            self.assertEqual(store.list_evaluations(snapshot.summary.run_id), ())

    def test_read_only_reads_existing_database_and_rejects_writes(self):
        path = self.path.with_name("runs ?mode=rwc#100%25.sqlite3")
        snapshot = make_snapshot()
        with SqliteRunStore(path) as store:
            store.save(snapshot)
        before = path.read_bytes()
        files = set(path.parent.iterdir())
        # A reader must open successfully while another connection holds a write lock.
        with closing(sqlite3.connect(path)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            with SqliteRunStore(str(path), read_only=True) as reader:
                self.assertEqual(reader.get(snapshot.summary.run_id), snapshot)
                self.assertIsNone(reader.get("missing"))
                self.assertEqual(reader.list_runs(), (snapshot.summary,))
                for operation in (
                    lambda: reader.save(snapshot),
                    lambda: reader.save_many((snapshot,)),
                    lambda: reader.save_many(()),
                ):
                    with self.assertRaisesRegex(RunStoreError, "read-only"):
                        operation()
                # Verify SQLite enforces the boundary independently of save methods.
                with self.assertRaises(sqlite3.OperationalError):
                    reader._require_connection().execute("DELETE FROM runs")
        reader.close()
        with self.assertRaises(RunStoreError):
            reader.list_runs()
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(set(path.parent.iterdir()), files)

    def test_read_only_missing_database_does_not_create_files_or_parents(self):
        for path in (self.path, self.path.parent / "missing" / "runs.sqlite3"):
            with self.subTest(path=path):
                with self.assertRaises(RunStoreError):
                    SqliteRunStore(path, read_only=True)
                self.assertFalse(path.exists())
                self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_read_only_rejects_unsupported_or_missing_schema_without_changes(self):
        for version, unrelated_table in ((0, False), (0, True), (2, True), (1, True)):
            with self.subTest(version=version, unrelated_table=unrelated_table):
                path = self.path.with_name(f"schema-{version}-{unrelated_table}.sqlite3")
                with closing(sqlite3.connect(path)) as database, database:
                    if unrelated_table:
                        database.execute("CREATE TABLE unrelated (value TEXT)")
                    database.execute(f"PRAGMA user_version = {version}")
                before = path.read_bytes()
                files = set(path.parent.iterdir())
                with self.assertRaises(RunStoreError):
                    SqliteRunStore(path, read_only=True)
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(set(path.parent.iterdir()), files)

    def test_batch_save_is_idempotent_and_rolls_back_on_existing_conflict(self):
        original = make_snapshot(run_id="existing")
        new = make_snapshot(run_id="new")
        conflict = make_snapshot(run_id="existing", outcome=ReviewOutcome.APPROVED)
        with SqliteRunStore(self.path) as store:
            store.save(original)
            with self.assertRaises(RunConflictError):
                store.save_many((new, conflict))
            self.assertIsNone(store.get("new"))
            self.assertEqual(store.get("existing"), original)
            store.save_many((original, new, new))
            store.save_many((snapshot for snapshot in (original, new)))
            self.assertEqual(len(store.list_runs()), 2)

    def test_batch_save_rejects_internal_conflicts_and_invalid_values(self):
        original = make_snapshot(run_id="new")
        conflict = make_snapshot(run_id="new", outcome=ReviewOutcome.APPROVED)
        with SqliteRunStore(self.path) as store:
            with self.assertRaises(RunConflictError):
                store.save_many((original, conflict))
            self.assertEqual(store.list_runs(), ())
            for batch in (None, (original, object())):
                with self.subTest(batch_type=type(batch)), self.assertRaises(RunStoreError):
                    store.save_many(batch)
                self.assertEqual(store.list_runs(), ())
            store.save_many(())
            self.assertEqual(store.list_runs(), ())

    def test_batch_save_rolls_back_database_failure(self):
        first = make_snapshot(run_id="first")
        second = make_snapshot(run_id="second")
        with SqliteRunStore(self.path) as store:
            with closing(sqlite3.connect(self.path)) as connection:
                connection.execute(
                    "CREATE TRIGGER reject_second BEFORE INSERT ON runs "
                    "WHEN NEW.run_id = 'second' BEGIN SELECT RAISE(FAIL, 'blocked'); END"
                )
                connection.commit()
            with self.assertRaises(RunStoreError):
                store.save_many((first, second))
            self.assertEqual(store.list_runs(), ())

    def test_filters_combine_and_pagination_has_stable_order(self):
        snapshots = (
            make_snapshot(run_id="b"),
            make_snapshot(run_id="a"),
            make_snapshot(
                ExperimentArm.API_LLM,
                run_id="newest",
                scenario_id="other-scenario",
                mode=RunMode.REPLAY,
                started_at="2026-09-17T12:00:00+00:00",
                failed=True,
            ),
        )
        with SqliteRunStore(self.path) as store:
            for snapshot in snapshots:
                store.save(snapshot)
            self.assertEqual([row.run_id for row in store.list_runs()], ["newest", "a", "b"])
            self.assertEqual(store.list_runs(limit=1, offset=1), (snapshots[1].summary,))
            self.assertEqual(store.list_runs(limit=1000, offset=3), ())
            self.assertEqual(store.list_runs(offset=2**100), ())
            expected = (snapshots[2].summary,)
            self.assertEqual(store.list_runs(arm=ExperimentArm.API_LLM), expected)
            self.assertEqual(store.list_runs(mode=RunMode.REPLAY), expected)
            self.assertEqual(store.list_runs(scenario_id="other-scenario"), expected)
            self.assertEqual(store.list_runs(terminal_outcome="failed"), expected)
            self.assertEqual(store.list_runs(
                arm=ExperimentArm.API_LLM,
                mode=RunMode.REPLAY,
                scenario_id="other-scenario",
                terminal_outcome="failed",
            ), expected)
            self.assertEqual(store.list_runs(arm=ExperimentArm.API_ONLY, mode=RunMode.REPLAY), ())

    def test_queries_treat_sql_characters_as_literal_values(self):
        snapshot = make_snapshot(run_id="run';--", scenario_id="scenario';--")
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
            self.assertEqual(store.get("run';--").summary, snapshot.summary)
            self.assertEqual(store.list_runs(scenario_id="scenario';--"), (snapshot.summary,))
            attack = "' OR 1=1; DROP TABLE runs; --"
            self.assertIsNone(store.get(attack))
            self.assertEqual(store.list_runs(scenario_id=attack), ())
            self.assertEqual(store.list_runs(terminal_outcome=attack), ())
            self.assertEqual(store.list_runs(), (snapshot.summary,))

    def test_rejects_invalid_pagination_and_filter_types(self):
        with SqliteRunStore(self.path) as store:
            for limit in (0, -1, 1001, True, False, 1.0, "1", None):
                with self.subTest(limit=limit), self.assertRaises(RunStoreError):
                    store.list_runs(limit=limit)
            for offset in (-1, True, False, 1.0, "1", None):
                with self.subTest(offset=offset), self.assertRaises(RunStoreError):
                    store.list_runs(offset=offset)
            for filters in (
                {"arm": "api_only"}, {"mode": "mock"},
                {"scenario_id": 1}, {"terminal_outcome": []},
            ):
                with self.subTest(filters=filters), self.assertRaises(RunStoreError):
                    store.list_runs(**filters)
            with self.assertRaises(RunStoreError):
                store.get(None)
            with self.assertRaises(RunStoreError):
                store.save({})

    def test_context_manager_closes_and_close_is_idempotent(self):
        snapshot = make_snapshot()
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
        store.close()
        for operation in (lambda: store.get("missing"), store.list_runs,
                          lambda: store.save(snapshot), store.__enter__):
            with self.subTest(operation=operation), self.assertRaises(RunStoreError):
                operation()

    def test_context_manager_closes_after_caller_exception(self):
        with self.assertRaisesRegex(RuntimeError, "caller error"):
            with SqliteRunStore(self.path) as store:
                raise RuntimeError("caller error")
        with self.assertRaises(RunStoreError):
            store.list_runs()

    def test_schema_version_and_indexes_are_created(self):
        with SqliteRunStore(self.path):
            pass
        with closing(sqlite3.connect(self.path)) as database, database:
            self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0], 3)
            indexes = database.execute("PRAGMA index_list(runs)").fetchall()
            self.assertGreaterEqual(len(indexes), 5)
            tables = {
                row[0] for row in database.execute(
                    "SELECT name FROM sqlite_schema WHERE type = 'table'"
                )
            }
            self.assertTrue({
                "evaluations", "experiment_manifests", "experiment_run_memberships",
            }.issubset(tables))

    def test_version_one_database_migrates_without_changing_saved_runs(self):
        snapshot = make_snapshot()
        summary = snapshot.summary
        columns = (
            "run_id", "scenario_id", "arm", "mode", "started_at", "ended_at",
            "terminal_outcome", "total_latency_ms", "total_known_cost_usd",
            "unknown_charge_count", "unknown_duration_count", "document_json", "content_hash",
        )
        values = (
            summary.run_id, summary.scenario_id, summary.arm.value, summary.mode.value,
            summary.started_at, summary.ended_at, summary.terminal_outcome,
            summary.total_latency_ms, summary.total_known_cost_usd,
            summary.unknown_charge_count, summary.unknown_duration_count,
            snapshot.document_json, snapshot.content_hash,
        )
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("""CREATE TABLE runs (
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
            )""")
            database.execute(
                f"INSERT INTO runs ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' for _ in columns)})", values,
            )
            database.execute("PRAGMA user_version = 1")

        before = self.path.read_bytes()
        with SqliteRunStore(self.path, read_only=True) as reader:
            self.assertEqual(reader.get(summary.run_id), snapshot)
            self.assertEqual(reader.list_evaluations(summary.run_id), ())
        self.assertEqual(self.path.read_bytes(), before)

        evaluation = make_evaluation(snapshot)
        with SqliteRunStore(self.path) as store:
            self.assertEqual(store.get(summary.run_id), snapshot)
            store.save_evaluation(evaluation)
            self.assertEqual(store.get_evaluation(evaluation.evaluation_id), evaluation)
        with closing(sqlite3.connect(self.path)) as database:
            self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0], 3)
            self.assertEqual(database.execute("SELECT run_id FROM runs").fetchone(),
                             (summary.run_id,))

    def test_version_two_database_migrates_without_changing_saved_records(self):
        snapshot = make_snapshot()
        evaluation = make_evaluation(snapshot)
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("""CREATE TABLE runs (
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
            )""")
            database.execute("""CREATE TABLE evaluations (
                evaluation_id TEXT PRIMARY KEY NOT NULL,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
                evaluated_at TEXT NOT NULL,
                evaluator_version TEXT NOT NULL,
                document_json TEXT NOT NULL,
                content_hash TEXT NOT NULL
            )""")
            summary = snapshot.summary
            database.execute(
                "INSERT INTO runs VALUES (" + ",".join("?" for _ in range(13)) + ")",
                (*_summary_values(summary), snapshot.document_json, snapshot.content_hash),
            )
            evaluation_json = _evaluation_json(evaluation)
            database.execute(
                "INSERT INTO evaluations VALUES (?, ?, ?, ?, ?, ?)",
                (
                    evaluation.evaluation_id,
                    evaluation.run_ref.artifact_id,
                    evaluation.evaluated_at,
                    evaluation.evaluator_version,
                    evaluation_json,
                    hashlib.sha256(evaluation_json.encode("utf-8")).hexdigest(),
                ),
            )
            database.execute("PRAGMA user_version = 2")

        before = self.path.read_bytes()
        with SqliteRunStore(self.path, read_only=True) as reader:
            self.assertEqual(reader.get(snapshot.summary.run_id), snapshot)
            self.assertEqual(reader.get_evaluation(evaluation.evaluation_id), evaluation)
            self.assertIsNone(reader.get_experiment_manifest("legacy-experiment"))
            self.assertEqual(
                reader.list_experiment_memberships("legacy-experiment", trial_index=0),
                (),
            )
        self.assertEqual(self.path.read_bytes(), before)

        with SqliteRunStore(self.path) as store:
            self.assertEqual(store.get(snapshot.summary.run_id), snapshot)
            self.assertEqual(store.get_evaluation(evaluation.evaluation_id), evaluation)
        with closing(sqlite3.connect(self.path)) as database:
            self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0], 3)
            self.assertEqual(
                database.execute(
                    "SELECT run_id FROM runs WHERE run_id = ?",
                    (snapshot.summary.run_id,),
                ).fetchone(),
                (snapshot.summary.run_id,),
            )

    def test_future_and_unversioned_unrelated_databases_are_unchanged(self):
        for version in (0, 2, 999):
            with self.subTest(version=version):
                path = self.path.with_name(f"unrelated-{version}.sqlite3")
                with closing(sqlite3.connect(path)) as database, database:
                    database.execute("CREATE TABLE unrelated (value TEXT)")
                    database.execute("INSERT INTO unrelated VALUES ('keep-me')")
                    database.execute(f"PRAGMA user_version = {version}")
                before = path.read_bytes()
                with self.assertRaises(RunStoreError):
                    SqliteRunStore(path)
                self.assertEqual(path.read_bytes(), before)
                with closing(sqlite3.connect(path)) as database, database:
                    self.assertEqual(database.execute("SELECT * FROM unrelated").fetchall(),
                                     [("keep-me",)])
                    self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0],
                                     version)

    def test_version_one_without_expected_schema_is_not_repaired(self):
        with closing(sqlite3.connect(self.path)) as database, database:
            database.execute("PRAGMA user_version = 1")
        before = self.path.read_bytes()
        with self.assertRaises(RunStoreError):
            SqliteRunStore(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_schema_initialization_rolls_back_on_failure(self):
        class FailingConnection(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql.startswith("CREATE INDEX"):
                    raise sqlite3.OperationalError("private-database-error")
                return super().execute(sql, parameters)

        connect = sqlite3.connect
        with patch("soc_demo.sqlite_runs.sqlite3.connect", side_effect=lambda path: connect(
            path, factory=FailingConnection
        )):
            with self.assertRaises(RunStoreError) as raised:
                SqliteRunStore(self.path)
        self.assertNotIn("private-database-error", str(raised.exception))
        with closing(sqlite3.connect(self.path)) as database, database:
            self.assertEqual(database.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(database.execute("SELECT name FROM sqlite_schema").fetchall(), [])
        with SqliteRunStore(self.path) as store:
            self.assertEqual(store.list_runs(), ())

    def test_failed_save_rolls_back_and_sanitizes_database_errors(self):
        snapshot = make_snapshot()
        with SqliteRunStore(self.path) as store:
            with closing(sqlite3.connect(self.path)) as database, database:
                database.execute("""CREATE TRIGGER reject_run BEFORE INSERT ON runs
                    BEGIN SELECT RAISE(ABORT, 'private-database-error'); END""")
            with self.assertRaises(RunStoreError) as raised:
                store.save(snapshot)
            rendered = "".join(traceback.format_exception(raised.exception))
            self.assertNotIn("private-database-error", rendered)
            self.assertIsNone(store.get(snapshot.summary.run_id))
            with closing(sqlite3.connect(self.path)) as database, database:
                database.execute("DROP TRIGGER reject_run")
            store.save(snapshot)
            self.assertEqual(store.list_runs(), (snapshot.summary,))

    def test_corrupt_checksum_payload_and_metadata_are_rejected(self):
        snapshot = make_snapshot()
        invalid_json = '{"private-payload":'
        invalid_document = json.dumps({"private-payload": "invalid record"})
        cases = (
            ("content_hash", "0" * 64, False),
            ("document_json", invalid_json, False),
            ("document_json", invalid_json, True),
            ("document_json", invalid_document, True),
            ("document_json", " " + snapshot.document_json, True),
            ("run_id", "wrong-run-id", False),
            ("scenario_id", "wrong-scenario", False),
            ("arm", "wrong-arm", False),
            ("mode", "wrong-mode", False),
            ("started_at", "wrong-start", False),
            ("ended_at", "wrong-end", False),
            ("terminal_outcome", "wrong-outcome", False),
            ("total_latency_ms", -1, False),
            ("total_known_cost_usd", "99999", False),
            ("unknown_charge_count", -1, False),
            ("unknown_duration_count", -1, False),
        )
        for index, (column, value, rehash) in enumerate(cases):
            with self.subTest(column=column, value=value, rehash=rehash):
                path = self.path.with_name(f"corrupt-{index}.sqlite3")
                with SqliteRunStore(path) as store:
                    store.save(snapshot)
                    with closing(sqlite3.connect(path)) as database, database:
                        database.execute(f"UPDATE runs SET {column} = ?", (value,))
                        if rehash:
                            database.execute("UPDATE runs SET content_hash = ?", (
                                hashlib.sha256(value.encode("utf-8")).hexdigest(),
                            ))
                    run_id = value if column == "run_id" else snapshot.summary.run_id
                    for operation in (lambda: store.get(run_id), store.list_runs):
                        with self.assertRaises(RunStoreError) as raised:
                            operation()
                        self.assertNotIn("private-payload", str(raised.exception))
                    if column != "run_id":
                        with self.assertRaises(RunStoreError):
                            store.save(snapshot)

    def test_concurrent_initialization_and_saves_do_not_clobber(self):
        snapshot = make_snapshot()
        conflict = make_snapshot(outcome=ReviewOutcome.APPROVED)
        for same_content in (False, True):
            with self.subTest(same_content=same_content):
                path = self.path.with_name(f"concurrent-{same_content}.sqlite3")
                gate = Barrier(2)

                def save(candidate):
                    gate.wait(timeout=10)
                    with SqliteRunStore(path) as store:
                        try:
                            store.save(candidate)
                        except RunConflictError:
                            return "conflict", candidate
                    return "saved", candidate

                with ThreadPoolExecutor(max_workers=2) as executor:
                    results = tuple(executor.map(save, (
                        snapshot, snapshot if same_content else conflict,
                    )))
                statuses = sorted(status for status, _ in results)
                self.assertEqual(statuses, ["saved", "saved"] if same_content
                                 else ["conflict", "saved"])
                winner = next(candidate for status, candidate in results if status == "saved")
                with SqliteRunStore(path) as store:
                    self.assertEqual(store.list_runs(), (winner.summary,))
                    self.assertEqual(store.get(winner.summary.run_id).document_json,
                                     winner.document_json)

    def test_sqlite_thread_and_missing_table_errors_are_wrapped(self):
        with SqliteRunStore(self.path) as store:
            with ThreadPoolExecutor(max_workers=1) as executor:
                for operation in (store.list_runs, store.close):
                    with self.assertRaises(RunStoreError):
                        executor.submit(operation).result()
            self.assertEqual(store.list_runs(), ())
            with closing(sqlite3.connect(self.path)) as database, database:
                database.execute("DROP TABLE runs")
            for operation in (store.list_runs, lambda: store.get("missing"),
                              lambda: store.save(make_snapshot())):
                with self.assertRaises(RunStoreError):
                    operation()

    def test_invalid_paths_raise_store_errors(self):
        for path in ("", None, self.path.parent, "\x00"):
            with self.subTest(path=path), self.assertRaises(RunStoreError):
                SqliteRunStore(path)


if __name__ == "__main__":
    unittest.main()
