"""Verify read-only dashboard interactions and measurement coverage."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from soc_demo.bec_profile import bec_investigation
from soc_demo.bec_replay import run_bec_replay
from soc_demo.cli import main
from soc_demo.demo import DEMO_VERSION, run_demo
from soc_demo.domain import ExperimentArm
from soc_demo.human_tasks import HumanLaborRate, HumanTaskStatus
from soc_demo.run_capture import capture_run
from soc_demo.sqlite_runs import SqliteRunStore
from test_api_typesafe_investigation import run_investigation as run_typesafe_investigation
from test_sqlite_runs import make_evaluation, make_snapshot


_HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None
ROOT = Path(__file__).parents[1]


def bec_snapshot(config):
    replay = run_bec_replay(ROOT / "scenarios/frontier-bank/phishing",
                            ROOT / "sops/frontier-bank/requirements.json", investigation=config)
    return capture_run(replay.experiment_input, replay.triage_result, investigation_config=config)


def table_with(app, column):
    return next(item.value for item in app.dataframe if column in item.value.columns)


def inspect_run(app, run_id):
    app.radio[0].set_value("Inspect run").run()
    return app.selectbox(key="inspect_run").set_value(run_id).run()


class DashboardCommandTest(unittest.TestCase):
    def test_optional_launcher_preserves_local_read_only_defaults(self):
        with (
            patch("soc_demo.cli.importlib.util.find_spec", return_value=None),
            patch("soc_demo.cli.subprocess.call") as launch,
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(main(["dashboard"]), 1)
            launch.assert_not_called()
        with (
            patch("soc_demo.cli.importlib.util.find_spec", return_value=object()),
            patch("soc_demo.cli.subprocess.call", return_value=0) as launch,
        ):
            self.assertEqual(
                main(["dashboard", "--database", "runs with spaces.db", "--port", "8510"]), 0,
            )
            command = launch.call_args.args[0]
            self.assertIn("--server.address=127.0.0.1", command)
            self.assertIn("--browser.gatherUsageStats=false", command)
            self.assertIn("--server.headless=true", command)
            self.assertIn("--server.port=8510", command)
            self.assertEqual(command[-3:], ["--", "--database", "runs with spaces.db"])


@unittest.skipUnless(_HAS_STREAMLIT, "Install the dashboard extra to run UI tests")
class DashboardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from streamlit.testing.v1.app_test import TMP_DIR

        # AppTest creates a module-level temporary directory for generated scripts.
        cls.addClassCleanup(TMP_DIR.cleanup)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "runs.sqlite3"

    def app(self):
        from streamlit.testing.v1 import AppTest

        for target in (
            "soc_demo.experiment.ExperimentRunner.run",
            "soc_demo.http_transport.UrllibJsonTransport.post",
            "soc_demo.sqlite_runs.SqliteRunStore.save_many",
        ):
            guard = patch(target, side_effect=AssertionError("The viewer must not execute or save"))
            guard.start()
            self.addCleanup(guard.stop)
        app = AppTest.from_string(
            f"from soc_demo.dashboard import main\nmain({str(self.path)!r})",
            default_timeout=15,
        ).run()
        self.assertFalse(app.exception)
        return app

    def test_missing_empty_and_invalid_databases_remain_unchanged(self):
        empty = self.path.with_name("empty.sqlite3")
        with SqliteRunStore(empty):
            pass
        invalid = self.path.with_name("invalid.sqlite3")
        invalid.write_bytes(b"not a database")
        before = {path: path.read_bytes() for path in self.path.parent.iterdir()}
        app = self.app()
        self.assertFalse(self.path.exists())
        self.assertFalse(app.dataframe)
        app.text_input(key="database").set_value(str(empty)).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.dataframe)
        app.text_input(key="database").set_value(str(invalid)).run()
        self.assertTrue(app.error)
        self.assertFalse(app.exception)
        self.assertEqual({path: path.read_bytes() for path in self.path.parent.iterdir()}, before)

    def test_pairing_baseline_and_page_changes_do_not_reuse_stale_results(self):
        with SqliteRunStore(self.path) as store:
            run_demo(store)
            run_demo(store, run_group="second")
        before = self.path.read_bytes()
        app = self.app()
        app.radio[0].set_value("Compare runs").run()
        selected = [f"{DEMO_VERSION}-{arm}" for arm in ("api_only", "api_llm")]
        app.multiselect(key="compare_runs").set_value(selected).run()
        self.assertFalse(app.error)
        table = app.dataframe[1].value.set_index("Architecture")
        self.assertEqual(table.loc["API + LLM", "Total cost delta (USD)"], "0.00014")
        app.selectbox(key="baseline").set_value(ExperimentArm.API_LLM).run()
        table = app.dataframe[1].value.set_index("Architecture")
        self.assertEqual(table.loc["API-only", "Time delta (ms)"], "-100")
        app.multiselect(key="compare_runs").set_value([*selected, "second-api_only"]).run()
        self.assertTrue(app.error)
        self.assertEqual(len(app.dataframe), 1)
        app.multiselect(key="compare_runs").set_value(selected).run()
        app.number_input(key="page").set_value(2).run()
        self.assertFalse(app.dataframe)
        app.number_input(key="page").set_value(1).run()
        self.assertEqual(app.multiselect(key="compare_runs").value, [])
        self.assertEqual(len(app.dataframe), 1)
        app.multiselect(key="compare_runs").set_value(selected).run()
        app.text_input(key="database").set_value(str(self.path.with_name("missing.db"))).run()
        app.text_input(key="database").set_value(str(self.path)).run()
        self.assertEqual(app.multiselect(key="compare_runs").value, [])
        app.radio[0].set_value("Inspect run").run()
        app.selectbox(key="inspect_run").set_value(selected[1]).run()
        self.assertFalse(app.exception)
        self.assertEqual(self.path.read_bytes(), before)

    def test_overview_aggregates_compatible_scenarios_and_labeled_evaluations(self):
        output = StringIO()
        with redirect_stderr(StringIO()), redirect_stdout(output):
            result = main([
                "phishing-corpus",
                "--profile", str(ROOT / "profiles/frontier-bank/phishing-mock-v2.json"),
                "--database", str(self.path),
                "--scenario", "frontier-phishing-malware-001",
                "--scenario", "frontier-phishing-credential-001",
                "--scenario", "frontier-phishing-cloud-privileged-001",
            ])
        self.assertEqual(result, 0)
        before = self.path.read_bytes()

        app = self.app()

        self.assertEqual(app.radio[0].value, "Overview")
        comparison = table_with(app, "Mean Δ time (ms)")
        self.assertEqual(len(comparison), len(ExperimentArm))
        self.assertEqual(set(comparison["Paired cases"]), {3})
        mean_costs = table_with(app, "Mean known cost / case (USD)")
        self.assertTrue(
            mean_costs["Mean known cost / case (USD)"].astype(str)
            .str.fullmatch(r"\d+\.\d{6}").all()
        )
        self.assertEqual(
            comparison.set_index("Architecture").loc["API-only", "Mean Δ time (ms)"],
            0,
        )
        evaluation = table_with(app, "Judgment score")
        self.assertEqual(len(evaluation), len(ExperimentArm))
        self.assertTrue(any("labeled assessment answers" in item.value for item in app.warning))
        scenario_rows = next(
            item.value for item in app.dataframe
            if {"Scenario", "Action success / dispatch"}.issubset(item.value.columns)
        )
        cloud_actions = scenario_rows.loc[
            scenario_rows["Scenario"] == "frontier-phishing-cloud-privileged-001",
            "Action success / dispatch",
        ]
        self.assertEqual(set(cloud_actions), {"1 / 1"})
        self.assertFalse(app.exception)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_run_keeps_unknown_totals_and_exact_known_costs(self):
        with SqliteRunStore(self.path) as store:
            store.save_many((
                make_snapshot(ExperimentArm.API_ONLY, run_id="baseline"),
                make_snapshot(ExperimentArm.LLM_ONLY, run_id="failed", failed=True),
            ))
        app = self.app()
        inspect_run(app, "failed")
        timing = app.dataframe[1].value.set_index("Measurement")
        cost = app.dataframe[2].value.set_index("Category")
        self.assertEqual(timing.loc["Execution total", "Milliseconds"], "Unavailable")
        self.assertEqual(cost.loc["Total", "USD"], "Unavailable")
        self.assertEqual(cost.loc["Known subtotal", "USD"], "0.024")
        app.radio[0].set_value("Compare runs").run()
        app.multiselect(key="compare_runs").set_value(["baseline", "failed"]).run()
        table = app.dataframe[1].value.set_index("Architecture")
        self.assertEqual(table.loc["LLM-only", "Outcome"], "failed")
        self.assertEqual(table.loc["LLM-only", "Time delta (ms)"], "Unavailable")
        self.assertEqual(table.loc["LLM-only", "Total cost delta (USD)"], "Unavailable")
        self.assertEqual(table.loc["LLM-only", "Known cost (USD)"], "0.024")
        self.assertFalse(app.exception)

    def test_saved_evaluation_is_inspectable_without_changing_the_run_database(self):
        snapshot = make_snapshot()
        evaluation = make_evaluation(snapshot, passed=False)
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
            store.save_evaluation(evaluation)
        before = self.path.read_bytes()

        app = self.app()
        inspect_run(app, snapshot.summary.run_id)

        criteria = table_with(app, "Criterion")
        self.assertEqual(criteria.iloc[0]["Criterion"], "judgment_accuracy")
        self.assertEqual(criteria.iloc[0]["Result"], "Fail")
        self.assertEqual(criteria.iloc[0]["Score"], 0.0)
        self.assertTrue(any("frontier-label-1" in item.value for item in app.caption))
        self.assertEqual(self.path.read_bytes(), before)

    def test_investigation_inspection_separates_collection_and_findings_without_writes(self):
        snapshot = bec_snapshot(bec_investigation())
        with SqliteRunStore(self.path) as store:
            store.save_many((snapshot, make_snapshot(ExperimentArm.API_ONLY, run_id="legacy")))
        before = self.path.read_bytes()
        app = self.app()
        inspect_run(app, snapshot.summary.run_id)
        tasks = table_with(app, "Collection status")
        self.assertEqual(tasks.iloc[0]["Collection status"], "completed")
        self.assertEqual(tasks.iloc[0]["Queue (ms)"], 60_000)
        self.assertEqual(tasks.iloc[0]["Handling (ms)"], 120_000)
        self.assertEqual(tasks.iloc[0]["External wait (ms)"], 60_000)
        self.assertEqual(tasks.iloc[0]["Labor (USD)"], "2")
        findings = table_with(app, "Event")
        self.assertEqual(findings.iloc[0]["Finding"], "failed")
        self.assertEqual(findings.iloc[0]["Event"], "event-bec-pending-message")
        task = snapshot.to_dict()["triage_result"]["investigation"]["task_results"][0]
        self.assertIn(task, [json.loads(item.value) for item in app.json])
        app.selectbox(key="inspect_run").set_value("legacy").run()
        self.assertFalse(app.exception)
        self.assertFalse(any("Collection status" in item.value.columns for item in app.dataframe))
        self.assertNotIn(task, [json.loads(item.value) for item in app.json])
        self.assertEqual(self.path.read_bytes(), before)

    def test_investigation_nonresponse_and_empty_failure_do_not_invent_evidence_or_cost(self):
        config = bec_investigation()
        unanswered = replace(config, scripts=tuple(replace(
            script, outcome=HumanTaskStatus.NO_RESPONSE, observation=None,
            labor_rate=HumanLaborRate("fraud_operations", None, None),
        ) for script in config.scripts))
        snapshot = bec_snapshot(unanswered)
        stopped = bec_snapshot(replace(config, max_human_tasks=0))
        with SqliteRunStore(self.path) as store:
            store.save_many((snapshot, stopped))
        before = self.path.read_bytes()
        app = self.app()
        inspect_run(app, snapshot.summary.run_id)
        tasks = table_with(app, "Collection status")
        self.assertEqual(tasks.iloc[0]["Collection status"], "no_response")
        self.assertEqual(tasks.iloc[0]["Labor (USD)"], "Unavailable")
        self.assertEqual(table_with(app, "Event").iloc[0]["Finding"], "unknown")
        task = snapshot.to_dict()["triage_result"]["investigation"]["task_results"][0]
        self.assertIsNone(task["evidence_event"])
        self.assertIn(task, [json.loads(item.value) for item in app.json])
        app.selectbox(key="inspect_run").set_value(stopped.summary.run_id).run()
        self.assertFalse(app.exception)
        self.assertFalse(any("Collection status" in item.value.columns for item in app.dataframe))
        self.assertNotIn(task, [json.loads(item.value) for item in app.json])
        self.assertTrue(app.warning)
        self.assertEqual(self.path.read_bytes(), before)

    def test_resumable_mcp_turns_and_results_are_inspectable_without_execution(self):
        with SqliteRunStore(self.path) as store:
            run_demo(store)
        before = self.path.read_bytes()
        app = self.app()
        inspect_run(app, f"{DEMO_VERSION}-llm_only")

        activity = table_with(app, "Requested tools").set_index("Turn")
        self.assertIn("lookup_url_lookup", activity.loc[1, "Requested tools"])
        self.assertEqual(activity.loc[1, "Completed calls"], 1)
        self.assertEqual(activity.loc[2, "Completed calls"], 0)
        details = next(
            json.loads(item.value) for item in app.json
            if '"mcp_tool_executions"' in item.value
        )
        execution = details["mcp_tool_executions"][0]
        self.assertEqual(execution["tool_call"]["name"], "lookup_url_lookup")
        self.assertTrue(execution["released_to_model"])
        self.assertIn("output", execution)
        self.assertEqual(self.path.read_bytes(), before)

        app.selectbox(key="inspect_run").set_value(f"{DEMO_VERSION}-api_only").run()
        self.assertFalse(any(
            "Requested tools" in item.value.columns for item in app.dataframe
        ))
        self.assertEqual(self.path.read_bytes(), before)

    def test_resumable_typesafe_turns_show_answers_and_unknown_failures(self):
        experiment_input, _, configuration, result = run_typesafe_investigation(
            include_second=False,
            client_exception=True,
        )
        snapshot = capture_run(
            experiment_input,
            result,
            investigation_config=configuration,
        )
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
        before = self.path.read_bytes()

        app = self.app()
        inspect_run(app, snapshot.summary.run_id)

        self.assertFalse(app.exception)
        table = table_with(app, "Answer summary").set_index("Turn")
        self.assertEqual(table.loc[1, "Answer summary"], "is_malicious=0.1")
        self.assertEqual(table.loc[1, "Recorded answers"], "1 / 1")
        self.assertEqual(table.loc[1, "Latency (ms)"], "15")
        self.assertEqual(table.loc[1, "Status"], "Complete")
        self.assertEqual(table.loc[2, "Answer summary"], "Unavailable")
        self.assertEqual(table.loc[2, "Recorded answers"], "0 / 1")
        self.assertEqual(table.loc[2, "Latency (ms)"], "Unavailable")
        self.assertEqual(table.loc[2, "Status"], "No valid response")

        app.selectbox(key=f"typesafe_turn_{snapshot.content_hash}").set_value(1).run()
        details = tuple(json.loads(item.value) for item in app.json)
        self.assertTrue(any(
            isinstance(document.get("request"), dict)
            and document["request"].get("call_id") == "typesafe-assessment-turn-1"
            for document in details
        ))
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
