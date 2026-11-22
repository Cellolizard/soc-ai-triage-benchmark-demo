"""Verify the manifest-based command saves cross-profile run memberships."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from soc_demo.cli import main
from soc_demo.domain import ExperimentArm
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.live_providers import maximum_provider_calls
from soc_demo.provider_environment import ProviderEnvironmentError
from soc_demo.scenario_profiles import load_corpus_profile
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]
MANIFEST_PATH = ROOT / "experiments/frontier-bank/cross-family-mock-v1.json"


class ExperimentCliTest(unittest.TestCase):
    def test_manifest_command_runs_selected_cases_across_profiles(self):
        manifest = load_experiment_manifest(MANIFEST_PATH)
        selected_scenarios = tuple(profile.scenario_ids[0] for profile in manifest.profiles)

        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "experiment.sqlite3"
            relative_database = os.path.relpath(database, Path.cwd())
            reports = []
            for arm in manifest.arms:
                output = io.StringIO()
                arguments = [
                    "experiment",
                    "--manifest", str(MANIFEST_PATH),
                    "--database", relative_database,
                    "--arm", arm.value,
                ]
                for scenario_id in selected_scenarios:
                    arguments.extend(("--scenario", scenario_id))
                with redirect_stdout(output):
                    self.assertEqual(main(arguments), 0)
                reports.append(json.loads(output.getvalue()))

            report = json.loads(output.getvalue())
            with SqliteRunStore(database, read_only=True) as store:
                memberships = store.list_experiment_memberships(
                    manifest.experiment_id,
                    trial_index=manifest.trial_index,
                )

        self.assertEqual(report["experiment_id"], manifest.experiment_id)
        self.assertEqual(report["database"], str(Path(relative_database).absolute()))
        self.assertEqual(report["run_count"], len(selected_scenarios))
        self.assertEqual(
            report["experiment_run_count"],
            len(selected_scenarios) * len(manifest.arms),
        )
        self.assertEqual(report["paired_case_count"], len(selected_scenarios))
        self.assertEqual(report["declared_scenario_count"], 12)
        self.assertEqual(report["incomplete_case_count"], 9)
        self.assertEqual(report["comparison_status"], "waiting_for_all_arms")
        self.assertEqual(report["comparison"]["pair_count"], len(selected_scenarios))
        self.assertEqual(len(memberships), len(selected_scenarios) * len(manifest.arms))
        self.assertEqual(
            [item["paired_case_count"] for item in reports],
            [0] * (len(manifest.arms) - 1) + [len(selected_scenarios)],
        )

    def test_environment_wait_is_visible_and_failure_stops_provider_setup(self):
        errors = io.StringIO()

        def fail_environment(path):
            self.assertIn("Loading provider settings", errors.getvalue())
            raise ProviderEnvironmentError("Mounted environment timed out")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {}, clear=True),
            patch("soc_demo.cli.load_provider_environment", side_effect=fail_environment),
            patch("soc_demo.cli.create_live_provider_clients") as create_clients,
            redirect_stderr(errors),
        ):
            result = main([
                "experiment", "--manifest",
                str(ROOT / "experiments/frontier-bank/cross-family-decision-live-v1.json"),
                "--database", str(Path(directory) / "live.sqlite3"),
                "--scenario", "frontier-endpoint-malware-workstation-001",
                "--arm", ExperimentArm.API_GEMINI_DECISION.value,
                "--max-provider-calls", "1", "--confirm-live-provider-calls",
            ])
        self.assertEqual(result, 1)
        self.assertIn("Mounted environment timed out", errors.getvalue())
        create_clients.assert_not_called()

    def test_live_preflight_sums_selected_profile_request_limits(self):
        original = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        selected_profiles = original["profiles"]
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "live-experiment.json"
            original["experiment_id"] = "cross-family-live-preflight-test"
            original["run_group"] = "cross-family-live-preflight-test"
            original["mode"] = "live"
            for entry in selected_profiles:
                profile_path = (MANIFEST_PATH.parent / entry["path"]).resolve()
                entry["path"] = os.path.relpath(
                    profile_path, manifest_path.parent.resolve(),
                )
            manifest_path.write_text(json.dumps(original), encoding="utf-8")
            manifest = load_experiment_manifest(manifest_path)
            selected_scenarios = tuple(
                profile.scenario_ids[0] for profile in manifest.profiles
            )
            expected_calls = sum(
                maximum_provider_calls(
                    (ExperimentArm.LLM_ONLY,),
                    1,
                    load_corpus_profile(profile.path).assembly.max_mcp_tool_calls,
                )
                for profile in manifest.profiles
            )
            arguments = [
                "experiment", "--manifest", str(manifest_path),
                "--database", str(Path(directory) / "live.sqlite3"),
                "--arm", ExperimentArm.LLM_ONLY.value,
                "--max-provider-calls", str(expected_calls),
                "--confirm-live-provider-calls",
            ]
            for scenario_id in selected_scenarios:
                arguments.extend(("--scenario", scenario_id))
            errors = io.StringIO()

            with (
                patch("soc_demo.cli._load_live_provider_environment",
                      return_value=("GEMINI_API_KEY",)) as environment,
                patch("soc_demo.cli.create_live_provider_clients") as create_clients,
                redirect_stderr(errors),
                self.assertRaises(SystemExit) as raised,
            ):
                main(arguments)

        self.assertEqual(raised.exception.code, 2)
        self.assertIn(f"at most {expected_calls} provider requests", errors.getvalue())
        self.assertIn("missing live provider settings", errors.getvalue())
        environment.assert_called_once_with((ExperimentArm.LLM_ONLY,))
        create_clients.assert_not_called()


if __name__ == "__main__":
    unittest.main()
