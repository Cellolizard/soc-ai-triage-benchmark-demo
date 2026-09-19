"""Verify the corpus CLI saves reproducible paired runs."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soc_demo.cli import main
from soc_demo.domain import ExperimentArm, RunMode
from soc_demo.gemini import GeminiClientConfig
from soc_demo.live_providers import LiveProviderClients, ProviderCallBudget
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.sqlite_runs import SqliteRunStore
from soc_demo.typesafe import TypeSafeClientConfig, TypeSafeProviderError


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"


class PhishingCorpusCliTest(unittest.TestCase):
    def test_command_saves_all_arms_and_pairs_the_selected_case(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            output = io.StringIO()

            with patch("soc_demo.cli.create_live_provider_clients") as create_clients:
                with redirect_stdout(output):
                    result = main([
                        "phishing-corpus",
                        "--profile", str(PROFILE_PATH),
                        "--database", str(database),
                        "--scenario", "frontier-phishing-malware-001",
                    ])
            create_clients.assert_not_called()

            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertTrue(report["saved"])
            self.assertEqual(report["run_count"], len(ExperimentArm))
            self.assertEqual(report["comparison"]["pair_count"], 1)
            evaluation_summary = report["evaluation_summary"]
            self.assertEqual(evaluation_summary["scenario_count"], 1)
            self.assertEqual(evaluation_summary["evaluation_count"], len(ExperimentArm))
            self.assertEqual(evaluation_summary["labeled_judgment_count"], 4)
            self.assertEqual(evaluation_summary["possible_judgment_count"], 7)
            self.assertLess(evaluation_summary["judgment_label_coverage"], 1.0)
            self.assertTrue(evaluation_summary["limitations"])
            api_accuracy = next(
                item for item in evaluation_summary["criteria"]
                if item["arm"] == ExperimentArm.API_ONLY.value
                and item["criterion"] == "judgment_accuracy"
            )
            self.assertEqual(api_accuracy["evaluated_run_count"], 1)
            self.assertEqual(api_accuracy["sample_count"], 4)
            self.assertIsNotNone(api_accuracy["mean_score"])
            self.assertTrue(database.is_file())
            with SqliteRunStore(database, read_only=True) as store:
                summaries = store.list_runs()
                self.assertEqual({item.arm for item in summaries}, set(ExperimentArm))
                for summary in summaries:
                    self.assertEqual(len(store.list_evaluations(summary.run_id)), 1)
                llm_summary = next(
                    item for item in summaries if item.arm is ExperimentArm.LLM_ONLY
                )
                snapshot = store.get(llm_summary.run_id)
                self.assertTrue(snapshot.to_dict()["investigation_config"]["mcp_tool_definitions"])

    def test_generic_corpus_command_dispatches_the_profile_family(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            output = io.StringIO()

            with redirect_stdout(output):
                result = main([
                    "corpus",
                    "--profile", str(PROFILE_PATH),
                    "--database", str(database),
                    "--scenario", "frontier-phishing-malware-001",
                    "--arm", ExperimentArm.API_ONLY.value,
                ])

            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(report["scenario_family"], "phishing")
            self.assertEqual(report["run_count"], 1)
            self.assertEqual(report["comparison_status"], "waiting_for_all_arms")

    def test_live_mode_requires_explicit_scope_and_confirmation_before_client_setup(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            arguments = [
                "phishing-corpus", "--mode", "live", "--profile", str(PROFILE_PATH),
                "--database", str(database), "--scenario", "frontier-phishing-credential-001",
                "--arm", ExperimentArm.API_LLM.value,
            ]
            with patch("soc_demo.cli.create_live_provider_clients") as create_clients:
                with self.assertRaises(SystemExit) as result:
                    main(arguments)

            self.assertEqual(result.exception.code, 2)
            create_clients.assert_not_called()
            self.assertFalse(database.exists())

    def test_live_cli_persists_a_scripted_injection_without_network_access(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        clients = LiveProviderClients(
            ProviderCallBudget(1),
            GeminiClientConfig("local-test-key", model="gemini-test", max_output_tokens=256),
            TypeSafeClientConfig("local-test-key", model="jev-test"),
            model_client_override=profile.assembly.model_client_for,
            typesafe_client_override=profile.assembly.typesafe_client_for,
        )
        arguments = [
            "phishing-corpus", "--mode", RunMode.LIVE.value,
            "--confirm-live-provider-calls", "--max-provider-calls", "1",
            "--run-group", "credential-live-cli-1", "--profile", str(PROFILE_PATH),
            "--scenario", "frontier-phishing-credential-001",
            "--arm", ExperimentArm.API_LLM.value,
        ]
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            output = io.StringIO()
            with patch("soc_demo.cli.create_live_provider_clients", return_value=clients):
                with redirect_stdout(output):
                    result = main([*arguments, "--database", str(database)])

            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertEqual(report["mode"], RunMode.LIVE.value)
            self.assertEqual(report["comparison_status"], "waiting_for_all_arms")
            self.assertEqual(report["provider_call_budget"], {"limit": 1, "used": 1})
            self.assertNotIn("local-test-key", output.getvalue())
            with SqliteRunStore(database, read_only=True) as store:
                summary, = store.list_runs()
                self.assertIs(summary.mode, RunMode.LIVE)

    def test_live_cli_explains_a_typesafe_token_limit_failure(self):
        class TokenLimitedTypeSafeClient:
            version = "mock-typesafe-provider-v1"

            def evaluate(self, request):
                raise TypeSafeProviderError(400, "max_tokens_exceeded")

        clients = LiveProviderClients(
            ProviderCallBudget(1),
            typesafe_config=TypeSafeClientConfig("local-test-key", model="jev-test"),
            typesafe_client_override=lambda experiment_input: TokenLimitedTypeSafeClient(),
        )
        arguments = [
            "phishing-corpus", "--mode", RunMode.LIVE.value,
            "--confirm-live-provider-calls", "--max-provider-calls", "1",
            "--run-group", "typesafe-token-limit-1", "--profile", str(PROFILE_PATH),
            "--scenario", "frontier-phishing-credential-001",
            "--arm", ExperimentArm.API_TYPESAFE.value,
        ]
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            output = io.StringIO()
            with patch("soc_demo.cli.create_live_provider_clients", return_value=clients):
                with redirect_stdout(output):
                    result = main([*arguments, "--database", str(database)])

        report = json.loads(output.getvalue())
        self.assertEqual(result, 1)
        self.assertEqual(len(report["failures"]), 1)
        self.assertEqual(report["failures"][0]["code"], "provider_max_tokens_exceeded")
        self.assertIn("max_tokens_exceeded", report["failures"][0]["message"])
        self.assertIn("full SOP context", report["failures"][0]["message"])
        self.assertNotIn("local-test-key", output.getvalue())

    def test_live_cli_rejects_a_saved_run_group_before_provider_setup(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        clients = LiveProviderClients(
            ProviderCallBudget(1),
            GeminiClientConfig("local-test-key", model="gemini-test", max_output_tokens=256),
            TypeSafeClientConfig("local-test-key", model="jev-test"),
            model_client_override=profile.assembly.model_client_for,
            typesafe_client_override=profile.assembly.typesafe_client_for,
        )
        arguments = [
            "phishing-corpus", "--mode", RunMode.LIVE.value,
            "--confirm-live-provider-calls", "--max-provider-calls", "1",
            "--run-group", "credential-live-duplicate-1", "--profile", str(PROFILE_PATH),
            "--scenario", "frontier-phishing-credential-001",
            "--arm", ExperimentArm.API_LLM.value,
        ]
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            with patch("soc_demo.cli.create_live_provider_clients", return_value=clients):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main([*arguments, "--database", str(database)]), 0)

            with patch("soc_demo.cli.create_live_provider_clients") as create_clients:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    main([*arguments, "--database", str(database)])

            self.assertEqual(result.exception.code, 2)
            create_clients.assert_not_called()


if __name__ == "__main__":
    unittest.main()
