"""Verify immutable experiment registration and run membership storage."""

import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from soc_demo.domain import ArtifactRef, ExperimentArm
from soc_demo.evaluation_reporting import evaluate_corpus_runs
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunConflictError, RunSnapshot, RunStoreError
from soc_demo.scenario_profiles import load_corpus_profile
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]
MANIFEST_PATH = ROOT / "experiments/frontier-bank/cross-family-mock-v1.json"


def make_case_results(manifest, scenario_id, arm):
    pinned_profile = next(
        profile for profile in manifest.profiles if scenario_id in profile.scenario_ids
    )
    profile = load_corpus_profile(pinned_profile.path)
    runs = profile.run(
        scenario_ids=(scenario_id,),
        arms=(arm,),
        mode=manifest.mode,
        run_group=manifest.run_group,
    )
    snapshots = tuple(
        capture_run(
            run.experiment_input,
            run.triage_result,
            run.action_result,
            investigation_config=run.investigation_config,
        )
        for run in runs
    )
    return snapshots, evaluate_corpus_runs(runs)


def replace_run_id(value, old_run_id, new_run_id):
    if isinstance(value, dict):
        return {
            key: replace_run_id(item, old_run_id, new_run_id)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [replace_run_id(item, old_run_id, new_run_id) for item in value]
    return new_run_id if value == old_run_id else value


class ExperimentStorageTest(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.database_path = Path(temporary_directory.name) / "experiments.sqlite3"
        self.manifest = load_experiment_manifest(MANIFEST_PATH)

    def test_saves_partial_membership_and_manifest_idempotently(self):
        scenario_id = "frontier-phishing-bec-pending-001"
        snapshots, evaluations = make_case_results(
            self.manifest, scenario_id, ExperimentArm.API_ONLY,
        )

        with SqliteRunStore(self.database_path) as store:
            store.save_experiment_runs(self.manifest, snapshots, evaluations)
            store.save_experiment_runs(self.manifest, snapshots, evaluations)

            stored_manifest = store.get_experiment_manifest(self.manifest.experiment_id)
            listed_manifests = store.list_experiment_manifests()
            memberships = store.list_experiment_memberships(
                self.manifest.experiment_id,
                trial_index=self.manifest.trial_index,
            )
            self.assertEqual(len(store.list_runs()), 1)
            self.assertEqual(len(store.list_evaluations(snapshots[0].summary.run_id)), 1)

        self.assertEqual(stored_manifest.manifest_json, self.manifest.manifest_json)
        self.assertEqual(stored_manifest.manifest_hash, self.manifest.manifest_hash)
        self.assertEqual(listed_manifests, (stored_manifest,))
        self.assertEqual(len(memberships), 1)
        self.assertEqual(memberships[0].scenario_id, scenario_id)
        self.assertIs(memberships[0].arm, ExperimentArm.API_ONLY)
        self.assertEqual(memberships[0].run_id, snapshots[0].summary.run_id)

    def test_registered_manifest_is_listed_before_any_run_is_saved(self):
        with SqliteRunStore(self.database_path) as store:
            store.register_experiment(self.manifest)

            manifests = store.list_experiment_manifests()
            memberships = store.list_experiment_memberships(
                self.manifest.experiment_id,
                trial_index=self.manifest.trial_index,
            )

        self.assertEqual(len(manifests), 1)
        self.assertEqual(manifests[0].experiment_id, self.manifest.experiment_id)
        self.assertEqual(manifests[0].trial_index, self.manifest.trial_index)
        self.assertEqual(memberships, ())

    def test_experiment_id_rejects_a_different_manifest(self):
        document = json.loads(self.manifest.manifest_json)
        document["run_group"] = "different-run-group"
        manifest_json = json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        )
        changed_manifest = replace(
            self.manifest,
            run_group=document["run_group"],
            manifest_json=manifest_json,
            manifest_hash=hashlib.sha256(manifest_json.encode("utf-8")).hexdigest(),
        )

        with SqliteRunStore(self.database_path) as store:
            store.register_experiment(self.manifest)
            with self.assertRaises(RunConflictError):
                store.register_experiment(changed_manifest)

            stored = store.get_experiment_manifest(self.manifest.experiment_id)

        self.assertEqual(stored.manifest_hash, self.manifest.manifest_hash)

    def test_unselected_arm_is_rejected_before_any_records_are_saved(self):
        document = json.loads(self.manifest.manifest_json)
        document["arms"] = [ExperimentArm.API_ONLY.value, ExperimentArm.API_LLM.value]
        manifest_json = json.dumps(
            document, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        )
        subset_manifest = replace(
            self.manifest,
            arms=(ExperimentArm.API_ONLY, ExperimentArm.API_LLM),
            manifest_json=manifest_json,
            manifest_hash=hashlib.sha256(manifest_json.encode("utf-8")).hexdigest(),
        )
        snapshots, evaluations = make_case_results(
            subset_manifest,
            "frontier-phishing-bec-pending-001",
            ExperimentArm.API_TYPESAFE,
        )

        with SqliteRunStore(self.database_path) as store:
            with self.assertRaisesRegex(RunStoreError, "not selected"):
                store.save_experiment_runs(subset_manifest, snapshots, evaluations)
            self.assertIsNone(store.get_experiment_manifest(self.manifest.experiment_id))
            self.assertIsNone(store.get(snapshots[0].summary.run_id))
            self.assertEqual(store.list_runs(), ())

    def test_membership_conflict_rolls_back_new_snapshot_and_evaluation(self):
        scenario_id = "frontier-phishing-bec-pending-001"
        snapshots, evaluations = make_case_results(
            self.manifest, scenario_id, ExperimentArm.API_ONLY,
        )
        original = snapshots[0]
        old_run_id = original.summary.run_id
        new_run_id = (
            f"{self.manifest.run_group}-api_only-trial-"
            f"{self.manifest.trial_index}-{'0' * 64}"
        )
        changed_document = replace_run_id(original.to_dict(), old_run_id, new_run_id)
        conflicting_snapshot = RunSnapshot(json.dumps(changed_document))
        conflicting_run = conflicting_snapshot.to_dict()["triage_result"]["experiment_run"]
        encoded_run = json.dumps(
            conflicting_run,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        conflicting_evaluation = replace(
            evaluations[0],
            evaluation_id="conflicting-evaluation",
            run_ref=ArtifactRef(
                new_run_id,
                evaluations[0].run_ref.version,
                hashlib.sha256(encoded_run.encode("utf-8")).hexdigest(),
            ),
        )

        with SqliteRunStore(self.database_path) as store:
            store.save_experiment_runs(self.manifest, snapshots, evaluations)
            with self.assertRaises(RunConflictError):
                store.save_experiment_runs(
                    self.manifest,
                    (conflicting_snapshot,),
                    (conflicting_evaluation,),
                )

            self.assertIsNone(store.get(new_run_id))
            self.assertIsNone(store.get_evaluation("conflicting-evaluation"))
            memberships = store.list_experiment_memberships(
                self.manifest.experiment_id,
                trial_index=self.manifest.trial_index,
            )

        self.assertEqual(len(memberships), 1)
        self.assertEqual(memberships[0].run_id, old_run_id)

    def test_experiment_batch_rolls_back_on_membership_database_failure(self):
        snapshots, evaluations = make_case_results(
            self.manifest,
            "frontier-phishing-bec-pending-001",
            ExperimentArm.API_ONLY,
        )

        class FailingConnection(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql.startswith("INSERT INTO experiment_run_memberships"):
                    raise sqlite3.OperationalError("private database failure")
                return super().execute(sql, parameters)

        connect = sqlite3.connect
        with patch(
            "soc_demo.sqlite_runs.sqlite3.connect",
            side_effect=lambda path, **kwargs: connect(path, factory=FailingConnection, **kwargs),
        ):
            with SqliteRunStore(self.database_path) as store:
                with self.assertRaises(RunStoreError):
                    store.save_experiment_runs(self.manifest, snapshots, evaluations)

        with SqliteRunStore(self.database_path) as store:
            self.assertIsNone(store.get_experiment_manifest(self.manifest.experiment_id))
            self.assertIsNone(store.get(snapshots[0].summary.run_id))
            self.assertEqual(store.list_evaluations(snapshots[0].summary.run_id), ())
            self.assertEqual(
                store.list_experiment_memberships(
                    self.manifest.experiment_id,
                    trial_index=self.manifest.trial_index,
                ),
                (),
            )

    def test_membership_listing_rejects_tampered_profile_provenance(self):
        scenario_id = "frontier-phishing-bec-pending-001"
        snapshots, evaluations = make_case_results(
            self.manifest, scenario_id, ExperimentArm.API_ONLY,
        )
        with SqliteRunStore(self.database_path) as store:
            store.save_experiment_runs(self.manifest, snapshots, evaluations)

        with closing(sqlite3.connect(self.database_path)) as database, database:
            database.execute(
                "UPDATE experiment_run_memberships SET profile_hash = ?",
                ("0" * 64,),
            )

        with SqliteRunStore(self.database_path) as store:
            with self.assertRaisesRegex(RunStoreError, "does not match its run"):
                store.list_experiment_memberships(
                    self.manifest.experiment_id,
                    trial_index=self.manifest.trial_index,
                )


if __name__ == "__main__":
    unittest.main()
