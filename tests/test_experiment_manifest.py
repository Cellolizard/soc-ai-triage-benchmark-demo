"""Verify experiment manifests pin the selected scenario cohort."""

import hashlib
import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.arm_capabilities import LEGACY_ARMS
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
COHORT_DOCUMENT = json.loads(COHORT_MANIFEST_PATH.read_text(encoding="utf-8"))
PINNED_INPUTS = {
    Path(entry["path"]).name: entry["input_hashes"]
    for entry in COHORT_DOCUMENT["profiles"]
}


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
        self.assertEqual(
            manifest.profile_setting_overrides,
            (
                "corpus_execution", "decision_postprocessors", "decision_routing",
                "max_mcp_tool_calls", "mock_script_version", "payment_max_age_ms",
                "profile",
            ),
        )
        self.assertEqual(len(manifest.manifest_hash), 64)
        self.assertEqual(
            hashlib.sha256(manifest.manifest_json.encode("utf-8")).hexdigest(),
            manifest.manifest_hash,
        )
        self.assertEqual(
            json.dumps(json.loads(manifest.manifest_json), sort_keys=True, separators=(",", ":")),
            manifest.manifest_json,
        )
        self.assertTrue(all(profile.inputs for profile in manifest.profiles))

    def make_manifest(self, directory, **overrides):
        profiles = []
        for path, scenario_id in zip(PROFILE_PATHS, SCENARIO_IDS):
            profile = load_corpus_profile(path)
            input_hashes = dict(PINNED_INPUTS[path.name])
            for profile_entry in profile.entries:
                if profile_entry.scenario.scenario_id != scenario_id:
                    relative_path = Path(
                        os.path.relpath(profile_entry.path, path.parent)
                    ).as_posix()
                    input_hashes.pop(relative_path, None)
            profiles.append({
                "path": os.path.relpath(path, Path(directory).resolve()),
                "content_hash": profile.factories[
                    ExperimentArm.API_ONLY
                ].configuration.settings["profile"]["content_hash"],
                "profile_id": profile.profile_id,
                "profile_version": profile.version,
                "scenario_family": profile.family.value,
                "scenario_ids": [scenario_id],
                "input_hashes": input_hashes,
            })
        manifest = {
            "schema_version": 4,
            "experiment_id": "frontier-cross-family-v1",
            "run_group": "frontier-cross-family-v1",
            "trial_index": 0,
            "mode": "mock",
            "baseline_arm": "api_only",
            "arms": [arm.value for arm in LEGACY_ARMS],
            "profile_setting_overrides": [
                "corpus_execution", "decision_postprocessors", "decision_routing",
                "max_mcp_tool_calls", "mock_script_version", "payment_max_age_ms",
                "profile",
            ],
            "profiles": profiles,
        }
        manifest.update(overrides)
        path = Path(directory) / "experiment.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def copy_cohort_fixture(self, directory):
        root = Path(directory) / "fixture"
        for name in ("profiles", "scenarios", "sops", "mock_scripts", "experiments"):
            shutil.copytree(ROOT / name, root / name)
        return root / "experiments/frontier-bank/cross-family-mock-v1.json"

    def test_loads_pinned_profiles_and_selected_scenarios_across_families(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)

            manifest = load_experiment_manifest(manifest_path)

        self.assertEqual(manifest.experiment_id, "frontier-cross-family-v1")
        self.assertEqual(manifest.run_group, "frontier-cross-family-v1")
        self.assertEqual(manifest.trial_index, 0)
        self.assertIs(manifest.mode, RunMode.MOCK)
        self.assertIs(manifest.baseline_arm, ExperimentArm.API_ONLY)
        self.assertEqual(manifest.arms, LEGACY_ARMS)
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

    def test_rejects_profile_setting_override_not_present_in_a_profile(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(
                directory, profile_setting_overrides=["not_a_profile_setting"],
            )

            with self.assertRaisesRegex(WorkflowError, "not present in profile settings"):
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

    def test_rejects_ground_truth_drift_not_in_scenario_fingerprint(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.copy_cohort_fixture(directory)
            scenario_path = (
                Path(directory)
                / "fixture/scenarios/frontier-bank/phishing/malware-delivery-clear.json"
            )
            scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
            scenario["ground_truth"]["judgments"][0]["rationale"] += " Revised."
            scenario_path.write_text(json.dumps(scenario), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "input content hash"):
                load_experiment_manifest(manifest_path)

    def test_rejects_mock_script_drift_even_when_json_behavior_is_unchanged(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.copy_cohort_fixture(directory)
            script_path = (
                Path(directory)
                / "fixture/mock_scripts/frontier-bank/phishing-v3.json"
            )
            script_path.write_text(
                script_path.read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(WorkflowError, "input content hash"):
                load_experiment_manifest(manifest_path)

    def test_manifest_hash_uses_canonical_json_and_tracks_semantic_changes(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.copy_cohort_fixture(directory)
            manifest = load_experiment_manifest(manifest_path)
            document = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_path.write_text(
                json.dumps(document, sort_keys=True, indent=2),
                encoding="utf-8",
            )

            reformatted = load_experiment_manifest(manifest_path)

            self.assertEqual(reformatted.manifest_hash, manifest.manifest_hash)
            self.assertEqual(reformatted.manifest_json, manifest.manifest_json)
            document["run_group"] = "changed-run-group"
            manifest_path.write_text(json.dumps(document), encoding="utf-8")
            changed = load_experiment_manifest(manifest_path)

        self.assertNotEqual(changed.manifest_hash, manifest.manifest_hash)

    def test_rejects_duplicate_profile_references(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["profiles"][1]["path"] = data["profiles"][0]["path"]
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "profile paths must be unique"):
                load_experiment_manifest(manifest_path)

    def test_rejects_profile_metadata_that_does_not_match_the_profile(self):
        with TemporaryDirectory() as directory:
            manifest_path = self.make_manifest(directory)
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            data["profiles"][0]["scenario_family"] = "endpoint_malware"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "profile metadata"):
                load_experiment_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
