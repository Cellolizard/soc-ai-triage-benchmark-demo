"""Verify that saved experiment slots produce complete cross-family pairs."""

import tempfile
import unittest
from pathlib import Path

from soc_demo.comparison_records import ComparisonError
from soc_demo.domain import ExperimentArm
from soc_demo.evaluation_reporting import evaluate_corpus_runs
from soc_demo.experiment_comparison import compare_experiment_runs
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.run_capture import capture_run
from soc_demo.scenario_profiles import load_corpus_profile
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]
MANIFEST_PATH = ROOT / "experiments/frontier-bank/cross-family-mock-v1.json"


def save_case(store, manifest, scenario_id, arm):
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
    store.save_experiment_runs(manifest, snapshots, evaluate_corpus_runs(runs))


class ExperimentComparisonTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.database_path = Path(self.temporary_directory.name) / "runs.sqlite3"
        self.manifest = load_experiment_manifest(MANIFEST_PATH)

    def test_compares_only_complete_slots_and_reports_missing_arms(self):
        with SqliteRunStore(self.database_path) as store:
            for profile_index, profile in enumerate(self.manifest.profiles):
                scenario_id = profile.scenario_ids[0]
                for arm in self.manifest.arms:
                    if profile_index == 2 and arm is ExperimentArm.LLM_ONLY:
                        continue
                    save_case(store, self.manifest, scenario_id, arm)

            result = compare_experiment_runs(
                store,
                self.manifest.experiment_id,
                trial_index=self.manifest.trial_index,
            )

        self.assertEqual(result.experiment_id, self.manifest.experiment_id)
        self.assertEqual(result.manifest_hash, self.manifest.manifest_hash)
        self.assertEqual(result.scenario_count, 12)
        self.assertEqual(result.paired_case_count, 2)
        self.assertEqual(result.incomplete_case_count, 10)
        self.assertEqual(result.comparison.pair_count, 2)
        self.assertEqual(len(result.comparison.comparisons), 10)

        cloud_case = next(
            case for case in result.cases
            if case.scenario_family.value == "compromised_cloud_workload"
        )
        self.assertFalse(cloud_case.is_complete)
        self.assertEqual(cloud_case.missing_arms, (ExperimentArm.LLM_ONLY,))
        self.assertEqual(len(cloud_case.runs), 4)
        self.assertTrue(all(run.terminal_outcome for run in cloud_case.runs))

        unrun_case = next(
            case for case in result.cases if case.scenario_id not in {
                profile.scenario_ids[0] for profile in self.manifest.profiles
            }
        )
        self.assertEqual(unrun_case.missing_arms, self.manifest.arms)

    def test_rejects_an_unregistered_experiment(self):
        with SqliteRunStore(self.database_path) as store:
            with self.assertRaisesRegex(ComparisonError, "not registered"):
                compare_experiment_runs(
                    store, "unknown-experiment", trial_index=0,
                )


if __name__ == "__main__":
    unittest.main()
