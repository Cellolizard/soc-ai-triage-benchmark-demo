"""Verify the corpus CLI saves reproducible paired runs."""

import errno
import io
import json
import os
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.cli import (
    _load_live_provider_environment,
    _saved_run_ids_by_scenario,
    main,
)
from soc_demo.domain import ExperimentArm, RunMode
from soc_demo.gemini import GeminiClientConfig
from soc_demo.live_providers import (
    LiveProviderClients, ProviderCallBudget, create_live_provider_clients,
)
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.run_records import RunSummary
from soc_demo.scenario_mock_typesafe import ScenarioMockTypeSafeClient
from soc_demo.sqlite_runs import SqliteRunStore
from soc_demo.typesafe import TypeSafeClientConfig, TypeSafeProviderError


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"


class PhishingCorpusCliTest(unittest.TestCase):
    def test_saved_run_pairing_uses_exact_group_and_trial(self):
        class SummaryStore:
            def __init__(self, summaries):
                self.summaries = summaries

            def list_runs(self, **kwargs):
                return self.summaries if kwargs["offset"] == 0 else ()

        def summary(group, trial):
            return RunSummary(
                run_id=(
                    f"{group}-api_only-trial-{trial}-"
                    f"{'a' * 64}"
                ),
                scenario_id="frontier-phishing-credential-001",
                arm=ExperimentArm.API_ONLY,
                mode=RunMode.MOCK,
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:00:00+00:00",
                terminal_outcome="completed",
                total_latency_ms=0,
                total_known_cost_usd="0",
                unknown_charge_count=0,
                unknown_duration_count=0,
            )

        summaries = (
            summary("cohort-1", 0),
            summary("cohort-1", 1),
            summary("cohort-1-extra", 1),
        )
        grouped = _saved_run_ids_by_scenario(
            SummaryStore(summaries),
            "cohort-1",
            RunMode.MOCK,
            {"frontier-phishing-credential-001"},
            trial_index=1,
        )

        self.assertEqual(
            grouped["frontier-phishing-credential-001"][ExperimentArm.API_ONLY],
            [summaries[1].run_id],
        )

    def test_live_cli_explains_missing_provider_settings_before_client_setup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "runs.sqlite3"
            error_output = io.StringIO()
            arms = (ExperimentArm.API_LLM_TYPESAFE,)
            arguments = [
                "phishing-corpus", "--mode", "live", "--confirm-live-provider-calls",
                "--profile", str(PROFILE_PATH), "--database", str(database),
                "--run-group", "missing-live-settings", "--scenario",
                "frontier-phishing-credential-001",
            ]
            arguments.extend(("--arm", arms[0].value, "--max-provider-calls", "2"))

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("soc_demo.cli.Path.cwd", return_value=root),
                patch("soc_demo.cli.create_live_provider_clients") as create_clients,
                redirect_stderr(error_output),
            ):
                with self.assertRaises(SystemExit) as raised:
                    main(arguments)

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("GEMINI_API_KEY", error_output.getvalue())
        self.assertIn("GEMINI_MODEL", error_output.getvalue())
        self.assertIn("GEMINI_MAX_OUTPUT_TOKENS", error_output.getvalue())
        self.assertIn("TYPESAFE_API_KEY", error_output.getvalue())
        self.assertIn("unlock 1Password", error_output.getvalue())
        create_clients.assert_not_called()

    def test_live_cli_loads_mounted_dotenv_before_provider_setup(self):
        class ProviderSetupReached(Exception):
            pass

        profile = PROFILE_PATH
        scenario_id = "frontier-phishing-credential-001"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "TYPESAFE_API_KEY=mounted-test-key\n", encoding="utf-8",
            )
            database = root / "runs.sqlite3"
            captured = {}
            error_output = io.StringIO()

            def create_clients(arms, maximum_calls):
                clients = create_live_provider_clients(arms, maximum_calls)
                captured["api_key"] = clients.typesafe_config.api_key
                raise ProviderSetupReached

            with (
                patch.dict(os.environ, {}, clear=True),
                patch("soc_demo.cli.create_live_provider_clients", side_effect=create_clients),
                patch("soc_demo.cli.Path.cwd", return_value=root),
                redirect_stderr(error_output),
            ):
                with self.assertRaises(ProviderSetupReached):
                    main([
                        "corpus", "--mode", "live", "--confirm-live-provider-calls",
                        "--profile", str(profile), "--database", str(database),
                        "--run-group", "dotenv-provider-setup", "--scenario", scenario_id,
                        "--arm", ExperimentArm.API_TYPESAFE.value,
                        "--max-provider-calls", "1",
                    ])

        self.assertEqual(captured["api_key"], "mounted-test-key")

    def test_live_environment_preserves_process_credentials_without_reading_dotenv(self):
        with patch.dict(os.environ, {"TYPESAFE_API_KEY": "process-test-key"}, clear=True):
            with patch("soc_demo.cli.load_dotenv") as load_dotenv:
                _load_live_provider_environment((ExperimentArm.API_TYPESAFE,))

        load_dotenv.assert_not_called()

    def test_live_environment_reads_a_mounted_pipe_without_a_tty(self):
        with TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            os.mkfifo(env_path)
            writer_errors = []

            def write_environment():
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    try:
                        descriptor = os.open(
                            env_path,
                            os.O_WRONLY | os.O_NONBLOCK,
                        )
                    except OSError as error:
                        if error.errno != errno.ENXIO:
                            writer_errors.append(error)
                            return
                        time.sleep(0.01)
                        continue
                    try:
                        os.write(descriptor, b"TYPESAFE_API_KEY=mounted-pipe-key\n")
                    finally:
                        os.close(descriptor)
                    return
                writer_errors.append(TimeoutError("dotenv reader did not open the pipe"))

            writer = threading.Thread(target=write_environment, daemon=True)
            writer.start()
            with (
                patch.dict(os.environ, {}, clear=True),
                patch("soc_demo.cli.Path.cwd", return_value=Path(directory)),
                patch("soc_demo.cli.sys.stdin", io.StringIO()),
                patch("soc_demo.cli.sys.stdout", io.StringIO()),
            ):
                missing = _load_live_provider_environment((ExperimentArm.API_TYPESAFE,))
                self.assertEqual(missing, ())
                self.assertEqual(os.environ["TYPESAFE_API_KEY"], "mounted-pipe-key")

            writer.join(timeout=1)

        self.assertFalse(writer.is_alive())
        self.assertEqual(writer_errors, [])

    def test_command_saves_all_arms_and_pairs_the_selected_case(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            relative_database = Path(os.path.relpath(database, Path.cwd()))
            output = io.StringIO()

            with patch("soc_demo.cli.create_live_provider_clients") as create_clients:
                with redirect_stdout(output):
                    result = main([
                        "phishing-corpus",
                        "--profile", str(PROFILE_PATH),
                        "--database", str(relative_database),
                        "--scenario", "frontier-phishing-malware-001",
                    ])
            create_clients.assert_not_called()

            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertTrue(report["saved"])
            self.assertEqual(report["database"], str(relative_database.absolute()))
            self.assertEqual(report["run_count"], len(LEGACY_ARMS))
            self.assertEqual(report["trial_index"], 0)
            self.assertEqual(report["comparison"]["pair_count"], 1)
            evaluation_summary = report["evaluation_summary"]
            self.assertEqual(evaluation_summary["scenario_count"], 1)
            self.assertEqual(evaluation_summary["evaluation_count"], len(LEGACY_ARMS))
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
                self.assertEqual({item.arm for item in summaries}, set(LEGACY_ARMS))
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
            with (
                patch.dict(os.environ, {
                    "GEMINI_API_KEY": "local-test-key",
                    "GEMINI_MODEL": "gemini-test",
                    "GEMINI_MAX_OUTPUT_TOKENS": "256",
                }, clear=True),
                patch("soc_demo.cli.create_live_provider_clients", return_value=clients),
            ):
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
            with (
                patch.dict(os.environ, {"TYPESAFE_API_KEY": "local-test-key"}, clear=True),
                patch("soc_demo.cli.create_live_provider_clients", return_value=clients),
            ):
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
            with (
                patch.dict(os.environ, {
                    "GEMINI_API_KEY": "local-test-key",
                    "GEMINI_MODEL": "gemini-test",
                    "GEMINI_MAX_OUTPUT_TOKENS": "256",
                }, clear=True),
                patch("soc_demo.cli.create_live_provider_clients", return_value=clients),
            ):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main([*arguments, "--database", str(database)]), 0)

            with patch("soc_demo.cli.create_live_provider_clients") as create_clients:
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    main([*arguments, "--database", str(database)])

            self.assertEqual(result.exception.code, 2)
            create_clients.assert_not_called()

    def test_live_cli_allows_a_run_group_that_only_matches_another_prefix(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        def create_clients(arms, maximum_calls):
            return LiveProviderClients(
                ProviderCallBudget(maximum_calls),
                GeminiClientConfig(
                    "local-test-key", model="gemini-test", max_output_tokens=256,
                ),
                model_client_override=profile.assembly.model_client_for,
            )
        base_arguments = [
            "phishing-corpus", "--mode", RunMode.LIVE.value,
            "--confirm-live-provider-calls", "--max-provider-calls", "1",
            "--profile", str(PROFILE_PATH),
            "--scenario", "frontier-phishing-credential-001",
            "--arm", ExperimentArm.API_LLM.value,
        ]
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            reports = []
            with (
                patch.dict(os.environ, {
                    "GEMINI_API_KEY": "local-test-key",
                    "GEMINI_MODEL": "gemini-test",
                    "GEMINI_MAX_OUTPUT_TOKENS": "256",
                }, clear=True),
                patch(
                    "soc_demo.cli.create_live_provider_clients",
                    side_effect=create_clients,
                ),
            ):
                for run_group in (
                    "credential-live-prefix-1-extra",
                    "credential-live-prefix-1",
                ):
                    output = io.StringIO()
                    with redirect_stdout(output):
                        result = main([
                            *base_arguments,
                            "--run-group", run_group,
                            "--database", str(database),
                        ])
                    self.assertEqual(result, 0, output.getvalue())
                    reports.append(json.loads(output.getvalue()))

            self.assertEqual(
                [item["run_group"] for item in reports],
                ["credential-live-prefix-1-extra", "credential-live-prefix-1"],
            )
            with SqliteRunStore(database, read_only=True) as store:
                self.assertEqual(len(store.list_runs(mode=RunMode.LIVE)), 2)

    def test_corpus_cli_pairs_saved_arms_across_repeated_run_group_invocations(self):
        arms = (
            ExperimentArm.API_ONLY,
            ExperimentArm.LLM_ONLY,
            ExperimentArm.API_LLM,
            ExperimentArm.API_TYPESAFE,
            ExperimentArm.API_LLM_TYPESAFE,
        )
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            reports = []
            original_evaluate = ScenarioMockTypeSafeClient.evaluate

            def evaluate_with_one_provider_failure(client, request):
                if client.arm is ExperimentArm.API_TYPESAFE:
                    raise TypeSafeProviderError(400, "max_tokens_exceeded")
                return original_evaluate(client, request)

            for arm in arms:
                output = io.StringIO()
                arguments = [
                    "corpus",
                    "--profile", str(PROFILE_PATH),
                    "--database", str(database),
                    "--run-group", "persisted-arm-pairing-1",
                    "--scenario", "frontier-phishing-credential-001",
                    "--arm", arm.value,
                ]
                if arm is ExperimentArm.API_TYPESAFE:
                    with (
                        patch.object(
                            ScenarioMockTypeSafeClient,
                            "evaluate",
                            evaluate_with_one_provider_failure,
                        ),
                        redirect_stdout(output),
                    ):
                        result = main(arguments)
                else:
                    with redirect_stdout(output):
                        result = main(arguments)
                self.assertEqual(result, int(arm is ExperimentArm.API_TYPESAFE))
                reports.append(json.loads(output.getvalue()))

        self.assertEqual(
            [item["comparison_status"] for item in reports],
            ["waiting_for_all_arms"] * (len(arms) - 1) + ["complete"],
        )
        self.assertEqual(reports[-1]["comparison"]["pair_count"], 1)
        self.assertEqual(reports[-1]["run_count"], 1)
        api_typesafe = next(
            item for item in reports[-1]["comparison"]["comparisons"]
            if item["arm"] == ExperimentArm.API_TYPESAFE.value
        )
        self.assertEqual(api_typesafe["metrics"]["terminal_outcome"], "failed")


if __name__ == "__main__":
    unittest.main()
