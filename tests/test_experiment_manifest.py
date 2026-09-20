"""Verify experiment manifests pin the selected scenario cohort."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.domain import ExperimentArm, RunMode, ScenarioFamily
from soc_demo.errors import WorkflowError
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.scenario_profiles import load_corpus_profile


ROOT = Path(__file__).parents[1]
PROFILE_PATHS = (
    ROOT / "profiles/frontier-bank/phishing-mock-v3.json",
    ROOT / "profiles/frontier-bank/endpoint-malware-mock-v2.json",
    ROOT / "profiles/frontier-bank/compromised-cloud-workload-mock-v1.json",
)
SCENARIO_IDS = (
    "frontier-phishing-malware-001",
    "frontier-endpoint-malware-workstation-001",
    "frontier-cloud-workload-gce-compromise-001",
)
COHORT_MANIFEST_PATH = ROOT / "experiments/frontier-bank/cross-family-mock-v1.json"


class ExperimentManifestTest(unittest.TestCase):
    def test_checked_in_manifest_pins_all_current_family_scenarios(self):
        manifest = load_experiment_manifest(COHORT_MANIFEST_PATH)

        self.assertEqual(
            tuple(len(profile.scenario_ids) for profile in manifest.profiles),
            (8, 3, 1),
        )
        self.assertEqual(
            {profile.family for profile in manifest.profiles},
            {
                ScenarioFamily.PHISHING,
                ScenarioFamily.ENDPOINT_MALWARE,
                ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD,
            },
        )

    def make_manifest(self, directory, **overrides):
        profiles = []
        for path, scenario_id in zip(PROFILE_PATHS, SCENARIO_IDS):
            profile = load_corpus_profile(path)
            profiles.append({
                "path": os.path.relpath(path, Path(directory).resolve()),
                "content_hash": profile.factories[
                    ExperimentArm.API_ONLY
                ].configuration.settings["profile"]["content_hash"],
                "scenario_ids": [scenario_id],
            })
        manifest = {
            "schema_version": 1,
            "experiment_id": "frontier-cross-family-v1",
            "run_group": "frontier-cross-family-v1",
            "trial_index": 0,
            "mode": "mock",
            "baseline_arm": "api_only",
            "arms": [arm.value for arm in ExperimentArm],
            "profiles": profiles,
        }
        manifest.update(overrides)
        path = Path(directory) / "experiment.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def test_loads_pinned_profiles_and_selected_scenarios_across_families(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)

            manifest = load_experiment_manifest(manifest_path)

        self.assertEqual(manifest.experiment_id, "frontier-cross-family-v1")
        self.assertEqual(manifest.run_group, "frontier-cross-family-v1")
        self.assertEqual(manifest.trial_index, 0)
        self.assertIs(manifest.mode, RunMode.MOCK)
        self.assertIs(manifest.baseline_arm, ExperimentArm.API_ONLY)
        self.assertEqual(manifest.arms, tuple(ExperimentArm))
        self.assertEqual(
            tuple(profile.family for profile in manifest.profiles),
            (
                ScenarioFamily.PHISHING,
                ScenarioFamily.ENDPOINT_MALWARE,
                ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD,
            ),
        )
        self.assertEqual(
            tuple(profile.scenario_ids for profile in manifest.profiles),
            tuple((scenario_id,) for scenario_id in SCENARIO_IDS),
        )

    def test_rejects_profile_content_that_does_not_match_its_pin(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["profiles"][0]["content_hash"] = "0" * 64
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "content hash"):
                load_experiment_manifest(manifest_path)

    def test_rejects_a_scenario_not_in_its_pinned_profile(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["profiles"][0]["scenario_ids"] = ["frontier-not-in-profile-001"]
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "not present in profile"):
                load_experiment_manifest(manifest_path)

    def test_rejects_a_baseline_not_selected_for_the_experiment(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(
                directory,
                arms=[ExperimentArm.LLM_ONLY.value, ExperimentArm.API_LLM.value],
            )

            with self.assertRaisesRegex(WorkflowError, "baseline_arm must be selected"):
                load_experiment_manifest(manifest_path)

    def test_rejects_profiles_with_a_different_trial_index(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory, trial_index=1)

            with self.assertRaisesRegex(WorkflowError, "trial_index must match"):
                load_experiment_manifest(manifest_path)

    def test_rejects_duplicate_profile_references(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["profiles"][1]["path"] = data["profiles"][0]["path"]
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "profile paths must be unique"):
                load_experiment_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
