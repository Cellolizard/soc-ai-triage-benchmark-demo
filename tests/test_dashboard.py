"""Verify read-only dashboard interactions and measurement coverage."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.bec_profile import bec_investigation
from soc_demo.bec_replay import run_bec_replay
from soc_demo.cli import main
from soc_demo.demo import DEMO_VERSION, run_demo
from soc_demo.domain import ExperimentArm, ScenarioFamily
from soc_demo.evaluation_reporting import evaluate_corpus_runs
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.human_tasks import HumanLaborRate, HumanTaskStatus
from soc_demo.run_capture import capture_run
from soc_demo.scenario_profiles import load_corpus_profile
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

    def test_decision_call_counts_keep_google_separate_from_jev(self):
        from soc_demo.dashboard_overview import _tool_activity

        snapshot = SimpleNamespace(to_dict=lambda: {"triage_result": {
            "experiment_run": {"enrichment_attempts": [{}, {}]},
            "model_requests": [{}], "model_responses": [],
            "typesafe_requests": [{}],
            "decision_calls": [
                {"request": {"service": "google_decisions"}, "response": None},
                {"request": {"service": "google_decisions"}, "response": {}},
            ],
        }})
        result = _tool_activity((snapshot,))
        self.assertIn("TS1", result)
        self.assertIn("GD2", result)
        self.assertNotIn("TS3", result)

    def test_decision_cost_series_preserve_each_service_subtotal(self):
        from soc_demo.dashboard_overview import _cost_option

        cost = SimpleNamespace(
            enrichment_cost_usd="0.01", analyst_cost_usd="0.02", llm_cost_usd="0.03",
            typesafe_cost_usd="0.07", other_cost_usd="0",
            decision_model_costs={"google_decisions": "0.003"},
        )
        report = SimpleNamespace(
            summaries=(SimpleNamespace(arm=ExperimentArm.API_GEMINI_DECISION),),
            comparisons=(SimpleNamespace(arm=ExperimentArm.API_GEMINI_DECISION,
                                         metrics=SimpleNamespace(cost=cost)),),
        )
        option = _cost_option(report)
        series = {item["name"]: item["data"] for item in option["series"]}
        self.assertEqual(series["TypeSafe"], [0.07])
        self.assertEqual(series["Gemini Decision"], [0.003])
        self.assertEqual(option["xAxis"]["data"], ["API + Gemini\nDecision"])

    def test_quality_matrix_uses_legacy_five_or_new_seven_axes(self):
        from soc_demo.dashboard_overview import _quality_matrix_option

        store = SimpleNamespace(get=lambda _: None)
        legacy_row = SimpleNamespace(scenario_id="case", arm=ExperimentArm.API_ONLY,
                                     run_id="legacy", terminal_outcome="completed")
        google_row = SimpleNamespace(scenario_id="case", arm=ExperimentArm.API_GEMINI_DECISION,
                                     run_id="google", terminal_outcome="failed")
        legacy = _quality_matrix_option(store, (legacy_row,), ("case",),
                                        (ExperimentArm.API_ONLY,), "judgment_accuracy")
        google = _quality_matrix_option(store, (legacy_row, google_row), ("case",),
                                        tuple(ExperimentArm), "judgment_accuracy")
        self.assertEqual(len(legacy["xAxis"]["data"]), 5)
        self.assertEqual(len(google["xAxis"]["data"]), 7)
        self.assertIn("API + Gemini\nDecision", google["xAxis"]["data"])

    def test_tradeoff_keeps_failed_work_and_discloses_partial_cost_coverage(self):
        from soc_demo.dashboard_overview import _architecture_tradeoff_option

        report = SimpleNamespace(
            summaries=(SimpleNamespace(
                arm=ExperimentArm.API_TYPESAFE,
                aggregate=SimpleNamespace(
                    average_latency_ms=500,
                    average_known_cost_usd="0.01",
                    latency_sample_count=2,
                    run_count=2,
                    failed_run_count=1,
                    unknown_charge_count=1,
                ),
            ),),
            comparisons=tuple(
                SimpleNamespace(
                    arm=ExperimentArm.API_TYPESAFE,
                    metrics=SimpleNamespace(cost=SimpleNamespace(
                        unknown_charge_count=unknown,
                    )),
                ) for unknown in (0, 1)
            ),
        )

        option = _architecture_tradeoff_option(report)

        point = option["series"][0]["data"][0]
        self.assertEqual(point["value"], [0.5, 0.01])
        self.assertIn("1/2 failed", point["name"])
        self.assertIn("1/2 priced", point["name"])
        self.assertIn("1 unpriced charges", point["name"])
        self.assertIn("1/2 failed", option["aria"]["label"]["description"])

    def test_overview_status_text_uses_readable_state_names(self):
        from soc_demo.dashboard_overview import _status_text

        self.assertEqual(
            _status_text({"pending_review": 2, "completed": 1}),
            "completed (1) · pending review (2)",
        )

    def test_action_success_uses_dispatched_denominator(self):
        from soc_demo.dashboard_overview import _action_dispatch_outcome

        metrics = (
            SimpleNamespace(
                action_success_count=1, action_dispatch_count=1, action_attempt_count=2,
            ),
            SimpleNamespace(
                action_success_count=0, action_dispatch_count=1, action_attempt_count=1,
            ),
        )

        self.assertEqual(_action_dispatch_outcome(metrics), "1 / 2")

    def test_action_status_chart_separates_blocked_and_skipped_attempts(self):
        from soc_demo.dashboard_overview import (
            _action_attempt_status, _action_status_option,
        )

        report = SimpleNamespace(summaries=(
            SimpleNamespace(
                arm=ExperimentArm.API_ONLY,
                aggregate=SimpleNamespace(
                    action_success_count=2,
                    action_failure_count=1,
                    action_blocked_count=3,
                    action_skipped_count=4,
                ),
            ),
            SimpleNamespace(
                arm=ExperimentArm.API_LLM,
                aggregate=SimpleNamespace(
                    action_success_count=0,
                    action_failure_count=0,
                    action_blocked_count=0,
                    action_skipped_count=0,
                ),
            ),
        ))

        option = _action_status_option(report)
        series = {item["name"]: item["data"] for item in option["series"]}

        self.assertEqual(option["xAxis"]["name"], "Action attempts")
        self.assertEqual(option["yAxis"]["data"], ["API-only", "API + LLM"])
        self.assertEqual(series["Successful"], [2, 0])
        self.assertEqual(series["Failed"], [1, 0])
        self.assertEqual(series["Blocked"], [3, 0])
        self.assertEqual(series["Skipped"], [4, 0])
        self.assertEqual(
            _action_attempt_status((SimpleNamespace(
                action_attempt_count=10, action_blocked_count=3,
            ),), "action_blocked_count"),
            "3 / 10",
        )
        self.assertEqual(
            _action_attempt_status((SimpleNamespace(
                action_attempt_count=0, action_blocked_count=0,
            ),), "action_blocked_count"),
            "0 attempts",
        )
        self.assertIsNone(_action_status_option(SimpleNamespace(summaries=(
            SimpleNamespace(
                arm=ExperimentArm.API_ONLY,
                aggregate=SimpleNamespace(
                    action_success_count=0,
                    action_failure_count=0,
                    action_blocked_count=0,
                    action_skipped_count=0,
                ),
            ),
        ))))

    def test_case_metric_chart_aligns_architectures_and_preserves_metric_gaps(self):
        from soc_demo.dashboard_overview import (
            _case_axis_labels, _case_metric_option,
        )

        def observation(scenario_id, elapsed_ms, unknown_duration, cost, unknown_charges, outcome):
            return SimpleNamespace(
                scenario_id=scenario_id,
                total_latency_ms=elapsed_ms,
                unknown_duration_count=unknown_duration,
                cost=SimpleNamespace(
                    total_known_cost_usd=cost,
                    unknown_charge_count=unknown_charges,
                ),
                terminal_outcome=outcome,
            )

        report = SimpleNamespace(
            summaries=(
                SimpleNamespace(arm=ExperimentArm.API_ONLY),
                SimpleNamespace(arm=ExperimentArm.API_LLM),
            ),
            comparisons=(
                SimpleNamespace(
                    arm=ExperimentArm.API_ONLY,
                    metrics=observation("case-a", 1500, 0, "0", 1, "completed"),
                ),
                SimpleNamespace(
                    arm=ExperimentArm.API_LLM,
                    metrics=observation("case-a", 1500, 0, "0.03", 0, "completed"),
                ),
                SimpleNamespace(
                    arm=ExperimentArm.API_ONLY,
                    metrics=observation("case-b", 0, 1, "0.02", 0, "failed"),
                ),
                SimpleNamespace(
                    arm=ExperimentArm.API_LLM,
                    metrics=observation("case-b", 2100, 0, "0.01", 2, "completed"),
                ),
            ),
        )

        elapsed = _case_metric_option(report, "elapsed_time")
        elapsed_series = {item["name"]: item for item in elapsed["series"]}
        self.assertEqual(elapsed["xAxis"]["type"], "log")
        self.assertEqual(elapsed["xAxis"]["name"], "Elapsed time (seconds)")
        self.assertEqual(elapsed["yAxis"]["data"], ["case-a", "case-b"])
        self.assertEqual(elapsed["legend"]["type"], "plain")
        self.assertEqual(
            elapsed_series["API-only"]["data"],
            [{"name": "case-a · completed", "value": [1.5, "case-a"]}],
        )
        self.assertNotEqual(
            elapsed_series["API-only"]["symbolOffset"],
            elapsed_series["API + LLM"]["symbolOffset"],
        )

        cost = _case_metric_option(report, "known_cost")
        cost_series = {item["name"]: item for item in cost["series"]}
        self.assertEqual(cost["xAxis"]["type"], "value")
        self.assertEqual(cost["xAxis"]["name"], "Known cost per case (USD)")
        self.assertEqual(
            cost_series["API-only"]["data"][0]["value"], [0.0, "case-a"],
        )
        self.assertNotEqual(
            cost_series["API-only"]["data"][0]["symbol"],
            cost_series["API-only"]["data"][1]["symbol"],
        )
        self.assertEqual(
            cost_series["API + LLM"]["data"][1]["name"],
            "case-b · completed · 2 unpriced charges",
        )
        self.assertEqual(
            _case_axis_labels((
                "frontier-endpoint-malware-workstation-001",
                "frontier-endpoint-malware-workstation-002",
                "frontier-cloud-workload-gce-compromise-001",
                "frontier-phishing-bec-pending-001",
            )),
            (
                "Endpoint · workstation · 001",
                "Endpoint · workstation · 002",
                "Cloud · gce-compromise",
                "Phishing · bec-pending",
            ),
        )

    def test_zero_required_actions_are_inapplicable_without_hiding_missing_evaluations(self):
        from soc_demo.comparison import compare_runs
        from soc_demo.comparison_records import ComparisonPair
        from soc_demo.dashboard_overview import (
            _aggregate_quality_option, _quality_matrix_option,
        )

        profile = load_corpus_profile(
            ROOT / "profiles/frontier-bank/dlp-exfiltration-mock-v2.json",
        )
        scenario_id = "frontier-dlp-blocked-upload-001"
        arms = (ExperimentArm.API_ONLY, ExperimentArm.API_LLM)
        runs = profile.run(scenario_ids=(scenario_id,), arms=arms)
        snapshots = tuple(
            capture_run(run.experiment_input, run.triage_result, run.action_result)
            for run in runs
        )
        evaluation = evaluate_corpus_runs((runs[0],))[0]
        pair = ComparisonPair(scenario_id, tuple(s.summary.run_id for s in snapshots))
        with tempfile.TemporaryDirectory() as directory:
            with SqliteRunStore(Path(directory) / "coverage.sqlite3") as store:
                store.save_many(snapshots)
                store.save_evaluation(evaluation)
                report = compare_runs(store, (pair,), baseline_arm=arms[0])
                matrix = _quality_matrix_option(
                    store, store.list_runs(), (scenario_id,), arms,
                    "required_action_coverage",
                )
                aggregate = _aggregate_quality_option(store, report)
                self.assertEqual(store.list_evaluations(snapshots[0].summary.run_id),
                                 (evaluation,))

        cells = matrix["series"][0]["data"]
        self.assertEqual(cells[0]["name"], "N/A · no required actions")
        self.assertEqual(cells[0]["value"][2], -1)
        self.assertEqual(cells[LEGACY_ARMS.index(arms[1])]["name"], "Unscored")
        self.assertIn(scenario_id, matrix["aria"]["label"]["description"])
        self.assertIn("0 proposals", cells[0]["tooltip"]["formatter"])
        points = dict(zip(aggregate["yAxis"]["data"],
                          aggregate["series"][1]["data"], strict=True))
        self.assertEqual(points["API-only"]["name"], "N/A · no required actions")
        self.assertIsNone(points["API-only"]["value"])
        self.assertIn("Unscored", points["API + LLM"]["name"])

    def test_family_quality_chart_preserves_saved_evaluation_percentages(self):
        from soc_demo.comparison import compare_runs
        from soc_demo.comparison_records import ComparisonPair
        from soc_demo.dashboard_overview import _family_metric_option, _quality_points

        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/phishing-mock-v3.json")
        runs = profile.run(scenario_ids=("frontier-phishing-malware-001",),
                           arms=(ExperimentArm.API_ONLY, ExperimentArm.API_LLM))
        snapshots = tuple(capture_run(run.experiment_input, run.triage_result, run.action_result)
                          for run in runs)
        evaluations = evaluate_corpus_runs(runs)
        pair = ComparisonPair(runs[0].entry.scenario.scenario_id,
                              tuple(snapshot.summary.run_id for snapshot in snapshots))
        with tempfile.TemporaryDirectory() as directory:
            with SqliteRunStore(Path(directory) / "family.sqlite3") as store:
                store.save_many(snapshots)
                store.save_evaluations(evaluations)
                report = compare_runs(store, (pair,), baseline_arm=ExperimentArm.API_ONLY)
                option = _family_metric_option(((ScenarioFamily.PHISHING, report),),
                    "judgment_accuracy", {ScenarioFamily.PHISHING: _quality_points(store, report)})
        series = {item["name"]: item["data"][0] for item in option["series"]}
        for run, evaluation in zip(runs, evaluations, strict=True):
            score = next(item.score for item in evaluation.criteria
                         if item.criterion == "judgment_accuracy")
            self.assertGreater(score, 0)
            self.assertLess(score, 1)
            label = "API-only" if run.experiment_input.spec.configuration.arm is ExperimentArm.API_ONLY else "API + LLM"
            self.assertEqual(series[label]["value"], round(score * 100, 1))

    def test_family_metric_chart_shows_family_values_units_and_coverage_gaps(self):
        from soc_demo.dashboard_overview import _family_metric_option

        arms = (ExperimentArm.API_ONLY, ExperimentArm.API_LLM)

        def family_report(elapsed_by_arm, cost_by_arm, effort_by_arm, unpriced_by_arm):
            summaries = []
            comparisons = []
            for arm in arms:
                elapsed, elapsed_samples = elapsed_by_arm[arm]
                summaries.append(SimpleNamespace(
                    arm=arm,
                    aggregate=SimpleNamespace(
                        average_latency_ms=elapsed,
                        latency_sample_count=elapsed_samples,
                        average_known_cost_usd=cost_by_arm[arm],
                    ),
                ))
                comparisons.append(SimpleNamespace(
                    arm=arm,
                    metrics=SimpleNamespace(
                        human_handling_ms=effort_by_arm[arm],
                        cost=SimpleNamespace(
                            unknown_charge_count=unpriced_by_arm[arm],
                        ),
                    ),
                ))
            return SimpleNamespace(
                summaries=tuple(summaries), comparisons=tuple(comparisons), pair_count=1,
            )

        phishing = family_report(
            {arms[0]: (1200, 1), arms[1]: (1500, 1)},
            {arms[0]: "0.50", arms[1]: "0.60"},
            {arms[0]: 120000, arms[1]: 180000},
            {arms[0]: 2, arms[1]: 0},
        )
        endpoint = family_report(
            {arms[0]: (None, 0), arms[1]: (2100, 1)},
            {arms[0]: "0.15", arms[1]: "0.20"},
            {arms[0]: 180000, arms[1]: 240000},
            {arms[0]: 0, arms[1]: 1},
        )
        quality = {
            ScenarioFamily.PHISHING: {
                arms[0]: {
                    "judgment_accuracy": {"value": 75.0, "label": "75% · 3/4"},
                },
                arms[1]: {
                    "judgment_accuracy": {"value": 100.0, "label": "100% · 4/4"},
                },
            },
            ScenarioFamily.ENDPOINT_MALWARE: {
                arms[0]: {
                    "judgment_accuracy": {"value": None, "label": "Unscored · 0/1"},
                },
                arms[1]: {
                    "judgment_accuracy": {"value": 50.0, "label": "50% · 1/2"},
                },
            },
        }
        reports = (
            (ScenarioFamily.PHISHING, phishing),
            (ScenarioFamily.ENDPOINT_MALWARE, endpoint),
        )

        quality_option = _family_metric_option(
            reports, "judgment_accuracy", quality,
        )
        quality_series = {item["name"]: item for item in quality_option["series"]}
        self.assertEqual(
            quality_option["xAxis"]["data"], ["Phishing", "Endpoint malware"],
        )
        self.assertEqual(quality_option["yAxis"]["max"], 100)
        self.assertEqual(
            quality_series["API-only"]["data"],
            [
                {"name": "75% · 3/4", "value": 75.0},
                {"name": "Unscored · 0/1", "value": None},
            ],
        )

        elapsed_option = _family_metric_option(reports, "elapsed_time", quality)
        elapsed_series = {item["name"]: item for item in elapsed_option["series"]}
        self.assertEqual(elapsed_option["yAxis"]["name"], "Mean elapsed (seconds)")
        self.assertEqual(
            [item["value"] for item in elapsed_series["API-only"]["data"]],
            [1.2, None],
        )

        effort_option = _family_metric_option(reports, "analyst_effort", quality)
        effort_series = {item["name"]: item for item in effort_option["series"]}
        self.assertEqual(
            [item["value"] for item in effort_series["API-only"]["data"]], [2.0, 3.0],
        )

        cost_option = _family_metric_option(reports, "known_cost", quality)
        cost_series = {item["name"]: item for item in cost_option["series"]}
        self.assertEqual(
            cost_option["yAxis"]["name"], "Known cost subtotal per case (USD)",
        )
        self.assertEqual(
            cost_series["API-only"]["data"][0],
            {"name": "0/1 priced · 2 unpriced charges", "value": 0.5},
        )

    def test_cost_coverage_counts_only_runs_without_unknown_charges(self):
        from soc_demo.dashboard_overview import _priced_case_coverage

        metrics = (
            SimpleNamespace(cost=SimpleNamespace(unknown_charge_count=0)),
            SimpleNamespace(cost=SimpleNamespace(unknown_charge_count=2)),
            SimpleNamespace(cost=SimpleNamespace(unknown_charge_count=0)),
        )

        self.assertEqual(_priced_case_coverage(metrics), "2 / 3")
        self.assertEqual(_priced_case_coverage(()), "Unavailable")

    def test_overview_deltas_show_baseline_sign_and_complete_pair_counts(self):
        from soc_demo.dashboard_overview import _overview_delta_rows

        report = SimpleNamespace(
            baseline_arm=ExperimentArm.API_ONLY,
            pair_count=2,
            summaries=(
                SimpleNamespace(
                    arm=ExperimentArm.API_ONLY,
                    mean_execution_latency_delta_ms=0,
                    latency_pair_count=2,
                    mean_known_cost_delta_usd="0",
                    mean_total_cost_delta_usd="0",
                    cost_pair_count=1,
                ),
                SimpleNamespace(
                    arm=ExperimentArm.API_LLM,
                    mean_execution_latency_delta_ms=-1234.5,
                    latency_pair_count=1,
                    mean_known_cost_delta_usd="-0.001234",
                    mean_total_cost_delta_usd=None,
                    cost_pair_count=0,
                ),
                SimpleNamespace(
                    arm=ExperimentArm.API_TYPESAFE,
                    mean_execution_latency_delta_ms=-1000,
                    latency_pair_count=2,
                    mean_known_cost_delta_usd="-8.25",
                    mean_total_cost_delta_usd="1.345302",
                    cost_pair_count=1,
                ),
            ),
        )

        rows = {row["Architecture"]: row for row in _overview_delta_rows(report)}

        self.assertEqual(rows["API-only"]["Mean time delta / case"], "+0.0 s · 2/2")
        self.assertEqual(
            rows["API-only"]["Mean known cost delta / case"], "+$0.000000 · 2 subtotal pairs · 1/2 fully priced",
        )
        self.assertEqual(rows["API + LLM"]["Mean time delta / case"], "−1.2 s · 1/2")
        self.assertEqual(
            rows["API + LLM"]["Mean known cost delta / case"], "−$0.001234 · 2 subtotal pairs · 0/2 fully priced",
        )
        self.assertEqual(rows["API + LLM"]["Mean total cost delta / case"], "Unavailable · 0/2 fully priced")
        self.assertEqual(rows["API + TypeSafe"]["Mean total cost delta / case"], "+$1.345302 · 1/2 fully priced")
        self.assertTrue(rows["API + TypeSafe"]["Mean known cost delta / case"].startswith("−$8.250000"))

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
            "soc_demo.sqlite_runs.SqliteRunStore.save_experiment_runs",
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
            summaries = store.list_runs()
            selected = [
                next(summary.run_id for summary in summaries
                     if summary.run_id.startswith(f"{DEMO_VERSION}-")
                     and summary.arm is arm)
                for arm in (ExperimentArm.API_ONLY, ExperimentArm.API_LLM)
            ]
            second_api_run = next(
                summary.run_id for summary in summaries
                if summary.run_id.startswith("second-")
                and summary.arm is ExperimentArm.API_ONLY
            )
        before = self.path.read_bytes()
        app = self.app()
        app.radio[0].set_value("Compare runs").run()
        app.multiselect(key="compare_runs").set_value(selected).run()
        self.assertFalse(app.error)
        table = app.dataframe[1].value.set_index("Architecture")
        self.assertEqual(table.loc["API + LLM", "Known cost delta (USD)"], "0.00014")
        self.assertEqual(table.loc["API + LLM", "Total cost delta (USD)"], "Unavailable")
        app.selectbox(key="baseline").set_value(ExperimentArm.API_LLM).run()
        table = app.dataframe[1].value.set_index("Architecture")
        self.assertEqual(table.loc["API-only", "Time delta (ms)"], "0")
        app.multiselect(key="compare_runs").set_value([*selected, second_api_run]).run()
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
                "--profile", str(ROOT / "profiles/frontier-bank/phishing-mock-v3.json"),
                "--database", str(self.path),
                "--scenario", "frontier-phishing-malware-001",
                "--scenario", "frontier-phishing-credential-001",
                "--scenario", "frontier-phishing-cloud-privileged-001",
            ])
        self.assertEqual(result, 0)
        before = self.path.read_bytes()

        app = self.app()

        self.assertEqual(app.radio[0].value, "Overview")
        self.assertFalse(app.metric)
        headings = [item.value for item in app.subheader]
        self.assertLess(
            headings.index("Architecture-level overview"),
            headings.index("Architecture outcomes"),
        )
        self.assertLess(
            headings.index("Architecture outcomes"),
            headings.index("Case-level comparison"),
        )
        self.assertIn("Run status", table_with(app, "Run status").columns)
        comparison = table_with(app, "Mean Δ time (ms)")
        self.assertEqual(len(comparison), len(LEGACY_ARMS))
        self.assertEqual(set(comparison["Paired scenarios"]), {"3"})
        self.assertEqual(set(comparison["Complete timing pairs"]), {"3"})
        mean_costs = next(
            item.value for item in app.dataframe
            if {"Mean known cost / case (USD)", "Paired scenarios"}.issubset(
                item.value.columns
            )
        )
        self.assertTrue(
            mean_costs["Mean known cost / case (USD)"].astype(str)
            .str.fullmatch(r"\d+\.\d{6}").all()
        )
        self.assertEqual(
            comparison.set_index("Architecture").loc["API-only", "Mean Δ time (ms)"],
            "0.0",
        )
        outcomes = table_with(app, "Proposals")
        self.assertEqual(len(outcomes), len(LEGACY_ARMS))
        self.assertEqual(len(outcomes.columns), 7)
        self.assertIn("Action success / dispatch", outcomes.columns)
        self.assertIn("Blocked / attempts", outcomes.columns)
        self.assertIn("Skipped / attempts", outcomes.columns)
        self.assertTrue(
            all(value != "Unavailable" for value in outcomes["Judgment"])
        )
        efficiency = table_with(app, "Fully priced cases")
        timing = table_with(app, "Modeled handling")
        self.assertEqual(len(efficiency), len(LEGACY_ARMS))
        self.assertEqual(len(efficiency.columns), 5)
        self.assertIn("Mean total cost delta / case", efficiency.columns)
        self.assertEqual(len(timing.columns), 4)
        self.assertEqual(
            set(timing["Mean time delta / case"].str.rsplit(" · ", n=1).str[-1]),
            {"3/3"},
        )

        from soc_demo.comparison import compare_runs
        from soc_demo.dashboard_overview import (
            _ARM_LABELS, _action_status_option, _aggregate_quality_option,
            _architecture_tradeoff_option, _elapsed_time_option,
            _make_pairs, _measurement_rows, _priced_case_coverage,
            _quality_matrix_option,
        )

        with SqliteRunStore(self.path, read_only=True) as store:
            run_rows = store.list_runs(limit=100)
            scenario_ids = tuple(sorted({row.scenario_id for row in run_rows}))
            pairs, incomplete = _make_pairs(
                run_rows, scenario_ids, LEGACY_ARMS, ("chart-check", "0"),
            )
            self.assertFalse(incomplete)
            report = compare_runs(store, pairs, baseline_arm=ExperimentArm.API_ONLY)
            aggregate_quality = _aggregate_quality_option(store, report)
            action_status = _action_status_option(report)
            architecture_tradeoff = _architecture_tradeoff_option(report)
            elapsed = _elapsed_time_option(report)
            quality = _quality_matrix_option(
                store, run_rows, scenario_ids, LEGACY_ARMS, "judgment_accuracy",
            )
            coverage_by_arm = {
                _ARM_LABELS[arm]: _priced_case_coverage([
                    store.get(row.run_id).metrics for row in run_rows if row.arm is arm
                ])
                for arm in LEGACY_ARMS
            }
        self.assertEqual(
            efficiency.set_index("Architecture")["Fully priced cases"].to_dict(),
            coverage_by_arm,
        )
        self.assertEqual(aggregate_quality["xAxis"]["name"], "Score (%)")
        self.assertEqual(len(aggregate_quality["series"]), 2)
        self.assertTrue(all(
            "/" in point["name"]
            for series in aggregate_quality["series"] for point in series["data"]
        ))
        self.assertTrue(all(
            "/" in point["label"]["formatter"]
            for series in aggregate_quality["series"] for point in series["data"]
        ))
        self.assertIsNotNone(action_status)
        partial_report = replace(
            report,
            summaries=tuple(
                replace(summary, latency_pair_count=2, cost_pair_count=1)
                if summary.arm is ExperimentArm.API_LLM else summary
                for summary in report.summaries
            ),
        )
        partial_row = next(
            row for row in _measurement_rows(partial_report)
            if row["Architecture"] == "API + LLM"
        )
        self.assertEqual(partial_row["Paired scenarios"], "3")
        self.assertEqual(partial_row["Complete timing pairs"], "2")
        self.assertEqual(partial_row["Complete cost pairs"], "1")
        self.assertEqual(architecture_tradeoff["xAxis"]["name"], "Mean elapsed (seconds)")
        self.assertEqual(
            architecture_tradeoff["yAxis"]["name"], "Mean known cost per case (USD)",
        )
        self.assertEqual(len(architecture_tradeoff["series"]), len(LEGACY_ARMS))
        self.assertTrue(all(
            len(series["data"]) == 1
            and len(series["data"][0]["value"]) == 2
            for series in architecture_tradeoff["series"]
        ))
        self.assertEqual(elapsed["xAxis"]["type"], "category")
        self.assertEqual(elapsed["yAxis"]["type"], "log")
        self.assertIn("log scale", elapsed["yAxis"]["name"])
        self.assertTrue(all(item["type"] == "scatter" for item in elapsed["series"]))
        self.assertTrue(any(
            isinstance(point, dict)
            and len(point.get("value", ())) == 2
            and point["value"][1] > 0
            for series in elapsed["series"] for point in series["data"]
        ))
        self.assertEqual(quality["xAxis"]["name"], "Architecture")
        self.assertEqual(quality["yAxis"]["type"], "category")
        self.assertTrue(any(
            "% ·" in cell["name"] for cell in quality["series"][0]["data"]
        ))

        self.assertTrue(any(
            "authored labels" in item.value and "missing" in item.value
            for item in app.caption
        ))
        scenario_rows = next(
            item.value for item in app.dataframe
            if {"Scenario", "Action success / dispatch"}.issubset(item.value.columns)
        )
        cloud_actions = scenario_rows.loc[
            scenario_rows["Scenario"] == "frontier-phishing-cloud-privileged-001",
            "Action success / dispatch",
        ]
        self.assertEqual(set(cloud_actions), {"1 / 1"})
        app.multiselect(key="overview_arms").set_value(
            (ExperimentArm.API_ONLY, ExperimentArm.LLM_ONLY),
        ).run()
        outcomes = table_with(app, "Run status").set_index("Architecture")
        self.assertEqual(outcomes.loc["API + LLM", "Run status"], "Not selected")
        self.assertFalse(app.exception)
        self.assertEqual(self.path.read_bytes(), before)

    def test_saved_manifest_drives_cross_profile_comparison_and_shows_unrun_cases(self):
        manifest = load_experiment_manifest(
            ROOT / "experiments/frontier-bank/cross-family-mock-v1.json",
        )
        scenario_ids = (
            "frontier-phishing-credential-001",
            "frontier-endpoint-malware-workstation-001",
        )
        with SqliteRunStore(self.path) as store:
            for scenario_id in scenario_ids:
                pinned_profile = next(
                    profile for profile in manifest.profiles
                    if scenario_id in profile.scenario_ids
                )
                profile = load_corpus_profile(pinned_profile.path)
                runs = profile.run(
                    scenario_ids=(scenario_id,),
                    arms=manifest.arms,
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
                store.save_experiment_runs(
                    manifest, snapshots, evaluate_corpus_runs(runs),
                )

        before = self.path.read_bytes()
        app = self.app()
        source_label = next(
            option for option in app.selectbox(key="overview_group").options
            if option.startswith(f"Experiment · {manifest.experiment_id} · trial 0")
        )
        self.assertNotIn(
            f"Run group · {manifest.run_group} · trial 0",
            app.selectbox(key="overview_group").options,
        )
        app.selectbox(key="overview_group").set_value(source_label).run()

        self.assertFalse(app.error)
        provenance = next((
            value for item in app.json
            if "source" in (value := json.loads(item.value))
        ), None)
        self.assertIsNotNone(provenance)
        self.assertEqual(provenance["source"]["manifest_sha256"], manifest.manifest_hash)
        self.assertEqual(provenance["source"]["id"], manifest.experiment_id)
        self.assertEqual(provenance["source"]["trial_index"], manifest.trial_index)
        self.assertEqual(provenance["evaluator_version"], "ground-truth-evaluator-v2")
        comparison = table_with(app, "Mean Δ time (ms)")
        self.assertEqual(set(comparison["Paired scenarios"]), {"2"})
        family_rows = table_with(app, "Family")
        self.assertEqual(
            set(family_rows["Family"]), {"Endpoint malware", "Phishing"},
        )
        self.assertEqual(len(family_rows), 2 * len(LEGACY_ARMS))
        self.assertEqual(set(family_rows["Paired cases"]), {1})
        family_metric = app.selectbox(key="overview_family_metric")
        self.assertEqual(family_metric.value, "elapsed_time")
        family_caption = " ".join(item.value for item in app.caption)
        self.assertIn("each represented family equal weight", family_caption)
        self.assertNotIn("weight each complete case equally", family_caption)
        family_macro = table_with(app, "Equal-family mean elapsed (s)")
        self.assertEqual(len(family_macro), len(LEGACY_ARMS))
        self.assertEqual(set(family_macro["Families with time"]), {"2/3"})
        self.assertEqual(set(family_macro["Families with effort"]), {"2/3"})
        self.assertEqual(set(family_macro["Families with known subtotals"]), {"2/3"})
        self.assertTrue(
            family_macro["Equal-family judgment accuracy"].str.contains("2/3").all()
        )
        for _, macro_row in family_macro.iterrows():
            arm_rows = family_rows.loc[
                family_rows["Architecture"] == macro_row["Architecture"]
            ]
            family_times = [float(value) for value in arm_rows["Mean elapsed (s)"]]
            macro_time = float(
                macro_row["Equal-family mean elapsed (s)"].split(" s", 1)[0]
            )
            self.assertLessEqual(
                abs(macro_time - sum(family_times) / len(family_times)), 0.051,
            )
            family_scores = [
                float(value.split("%", 1)[0]) for value in arm_rows["Judgment accuracy"]
            ]
            macro_score = float(
                macro_row["Equal-family judgment accuracy"].split("%", 1)[0]
            )
            self.assertLessEqual(
                abs(macro_score - sum(family_scores) / len(family_scores)), 0.051,
            )
            family_effort = [
                float(value.split(" ·", 1)[0])
                for value in arm_rows["Analyst effort / case (min)"]
            ]
            macro_effort = float(
                macro_row["Equal-family analyst effort (min)"].split(" min", 1)[0]
            )
            self.assertLessEqual(
                abs(macro_effort - sum(family_effort) / len(family_effort)), 0.006,
            )
            self.assertTrue(
                arm_rows["Mean known cost / case (USD)"].str.startswith("$").all()
            )

        excluded = next(
            item.value for item in app.dataframe
            if "Missing or duplicate architectures" in item.value.columns
        )
        cloud_case = excluded.loc[
            excluded["Scenario"] == "frontier-cloud-workload-gce-compromise-001"
        ]
        self.assertEqual(len(cloud_case), 1)
        self.assertIn("LLM-only", cloud_case.iloc[0]["Missing or duplicate architectures"])

        app.multiselect(key="overview_families").set_value([
            ScenarioFamily.ENDPOINT_MALWARE,
        ]).run()
        app.selectbox(key="overview_family_metric").set_value("judgment_accuracy").run()
        filtered = table_with(app, "Family")
        self.assertEqual(set(filtered["Family"]), {"Endpoint malware"})
        filtered_macro = table_with(app, "Equal-family mean elapsed (s)")
        self.assertEqual(set(filtered_macro["Families with time"]), {"1/1"})

        self.assertFalse(app.exception)
        self.assertEqual(self.path.read_bytes(), before)

    def test_architecture_outcomes_use_the_complete_pair_cohort(self):
        profile = str(ROOT / "profiles/frontier-bank/phishing-mock-v3.json")
        run_group = "paired-cohort-check"
        common_args = ["phishing-corpus", "--profile", profile,
                       "--database", str(self.path), "--run-group", run_group]
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            result = main([
                *common_args,
                "--scenario", "frontier-phishing-malware-001",
                "--scenario", "frontier-phishing-credential-001",
                "--scenario", "frontier-phishing-cloud-privileged-001",
            ])
        self.assertEqual(result, 0)
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            result = main([
                *common_args,
                "--scenario", "frontier-phishing-legitimate-001",
                "--arm", ExperimentArm.API_ONLY.value,
            ])
        self.assertEqual(result, 0)

        from soc_demo.dashboard_overview import _make_pairs, _mean_with_coverage

        with SqliteRunStore(self.path, read_only=True) as store:
            run_rows = store.list_runs(limit=100)
            scenario_ids = tuple(sorted({row.scenario_id for row in run_rows}))
            pairs, incomplete = _make_pairs(
                run_rows, scenario_ids, LEGACY_ARMS, (run_group, "0"),
            )
            self.assertEqual(len(pairs), 3)
            self.assertEqual(len(incomplete), 1)
            paired_run_ids = {run_id for pair in pairs for run_id in pair.run_ids}
            paired_api_runs = [
                row for row in run_rows
                if row.run_id in paired_run_ids and row.arm is ExperimentArm.API_ONLY
            ]
            expected_time = _mean_with_coverage(
                [store.get(row.run_id).metrics.total_latency_ms for row in paired_api_runs],
                len(paired_api_runs), suffix="s", divisor=1000,
            )
            all_api_runs = [
                row for row in run_rows if row.arm is ExperimentArm.API_ONLY
            ]
            unpaired_time = _mean_with_coverage(
                [store.get(row.run_id).metrics.total_latency_ms for row in all_api_runs],
                len(all_api_runs), suffix="s", divisor=1000,
            )
        self.assertNotEqual(expected_time, unpaired_time)

        app = self.app()
        timing = table_with(app, "End-to-end").set_index("Architecture")
        self.assertEqual(timing.loc["API-only", "End-to-end"], expected_time)

    def test_overview_label_coverage_uses_saved_scenario_contract(self):
        from types import SimpleNamespace

        from soc_demo.dashboard_overview import _label_coverage

        snapshot = SimpleNamespace(to_dict=lambda: {
            "experiment_input": {
                "decision_contract": {
                    "questions": [
                        {"question_id": "execution"},
                        {"question_id": "host_scope"},
                    ],
                },
                "scenario": {
                    "ground_truth": {
                        "judgments": [{"question_id": "execution"}],
                        "required_actions": [],
                    },
                },
            },
        })
        row = SimpleNamespace(scenario_id="endpoint-malware", run_id="run-1")
        store = SimpleNamespace(get=lambda run_id: snapshot if run_id == "run-1" else None)

        label_counts, required_counts, labeled_total, possible_labels = _label_coverage(
            store, (row,), ("endpoint-malware",),
        )

        self.assertEqual(label_counts, {"endpoint-malware": 1})
        self.assertEqual(required_counts, {"endpoint-malware": 0})
        self.assertEqual(labeled_total, 1)
        self.assertEqual(possible_labels, 2)

    def test_partial_overview_discloses_failed_and_unrun_architectures(self):
        scenario_id = "frontier-phishing-cloud-privileged-001"
        arms = (ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE)
        snapshots = tuple(
            make_snapshot(
                arm,
                run_id=f"partial-{arm.value}-trial-0-scenario-1",
                scenario_id=scenario_id,
                failed=arm is ExperimentArm.API_TYPESAFE,
            )
            for arm in arms
        )
        with SqliteRunStore(self.path) as store:
            store.save_many(snapshots)

        app = self.app()

        outcomes = table_with(app, "Run status").set_index("Architecture")
        self.assertEqual(len(outcomes), len(LEGACY_ARMS))
        self.assertTrue(outcomes.loc["API + TypeSafe", "Run status"].startswith("failed"))
        self.assertNotIn(
            outcomes.loc["API + LLM + TypeSafe", "Run status"],
            {"Not run", "Not selected", "failed"},
        )
        efficiency = table_with(app, "Calls / case").set_index("Architecture")
        self.assertIn("TS1", efficiency.loc["API + TypeSafe", "Calls / case"])
        self.assertEqual(
            outcomes.loc["API + TypeSafe", "Action success / dispatch"], "0 dispatched",
        )
        unrun = outcomes.loc["API-only", "Run status"]
        self.assertEqual(unrun, "Not run")
        captions = " ".join(item.value for item in app.caption)
        self.assertIn("1 comparison pair", captions)
        self.assertIn("2/5 architectures recorded", captions)
        self.assertIn("Not run:", captions)

        from soc_demo.comparison import compare_runs
        from soc_demo.dashboard_overview import (
            _aggregate_quality_option, _labor_option, _make_pairs,
            _quality_matrix_option,
        )

        with SqliteRunStore(self.path, read_only=True) as store:
            rows = store.list_runs(limit=100)
            pairs, incomplete = _make_pairs(
                rows, (scenario_id,), arms, ("partial", "0"),
            )
            self.assertFalse(incomplete)
            report = compare_runs(store, pairs, baseline_arm=arms[0])
            aggregate_quality = _aggregate_quality_option(store, report)
            zero_labor_report = replace(report, comparisons=tuple(
                replace(item, metrics=replace(
                    item.metrics, human_queue_ms=0, human_handling_ms=0,
                )) for item in report.comparisons
            ))
            labor = _labor_option(zero_labor_report)
            option = _quality_matrix_option(
                store, rows, (scenario_id,),
                (ExperimentArm.API_TYPESAFE,), "judgment_accuracy",
            )
        self.assertIsNone(labor)
        self.assertTrue(all(
            point["value"] is None and point["name"].startswith("Unscored")
            for series in aggregate_quality["series"] for point in series["data"]
        ))
        self.assertEqual(option["xAxis"]["data"], [
            "API-only", "LLM-only", "API + LLM", "API + LLM\n+ TypeSafe", "API + TypeSafe",
        ])
        cells = {cell["name"] for cell in option["series"][0]["data"]}
        self.assertIn("Not run", cells)
        self.assertIn("Not selected", cells)
        self.assertIn("Unscored", cells)
        self.assertFalse(app.exception)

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
            llm_run_id = store.list_runs(arm=ExperimentArm.LLM_ONLY)[0].run_id
            api_only_run_id = store.list_runs(arm=ExperimentArm.API_ONLY)[0].run_id
        before = self.path.read_bytes()
        app = self.app()
        inspect_run(app, llm_run_id)

        activity = table_with(app, "Requested tools").set_index("Turn")
        self.assertIn("lookup_url_reputation", activity.loc[1, "Requested tools"])
        self.assertEqual(activity.loc[1, "Completed calls"], 1)
        self.assertEqual(activity.loc[2, "Completed calls"], 0)
        details = next(
            json.loads(item.value) for item in app.json
            if '"mcp_tool_executions"' in item.value
        )
        execution = details["mcp_tool_executions"][0]
        self.assertEqual(execution["tool_call"]["name"], "lookup_url_reputation")
        self.assertTrue(execution["released_to_model"])
        self.assertIn("output", execution)
        self.assertEqual(self.path.read_bytes(), before)

        app.selectbox(key="inspect_run").set_value(api_only_run_id).run()
        self.assertFalse(any(
            "Requested tools" in item.value.columns for item in app.dataframe
        ))
        self.assertEqual(self.path.read_bytes(), before)


    def test_google_activity_without_investigation_preserves_missing_provider_fields(self):
        from test_decision_comparison import make_google_snapshot

        snapshot = make_google_snapshot()
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
        before = self.path.read_bytes()
        app = self.app()
        inspect_run(app, snapshot.summary.run_id)
        self.assertFalse(app.exception)
        activity = table_with(app, "Service")
        self.assertEqual(activity.iloc[0]["Service"], "Gemini Decision")
        self.assertEqual(activity.iloc[0]["Requested model"], "gemini-decision-eap")
        self.assertEqual(activity.iloc[0]["Reported model"], "Unavailable")
        self.assertEqual(activity.iloc[0]["Provider response ID"], "Unavailable")
        self.assertEqual(activity.iloc[0]["Known cost (USD)"], "0.003")
        self.assertEqual(activity.iloc[0]["Tokens (input/output)"], "100 / 0")
        costs = table_with(app, "Category").set_index("Category")
        self.assertEqual(costs.loc["Gemini Decision", "USD"], "0.003")
        self.assertEqual(costs.loc["TypeSafe", "USD"], "0")
        self.assertEqual(self.path.read_bytes(), before)

    def test_seven_arm_overview_reports_google_and_jev_activity_in_separate_rows(self):
        from test_decision_comparison import seven_snapshots

        snapshots = seven_snapshots(failed_google=True)
        with SqliteRunStore(self.path) as store:
            store.save_many(snapshots)
        before = self.path.read_bytes()
        app = self.app()
        self.assertFalse(app.exception)
        outcomes = table_with(app, "Run status").set_index("Architecture")
        self.assertEqual(len(outcomes), 7)
        self.assertTrue(outcomes.loc["API + Gemini Decision", "Run status"].startswith("failed"))
        activity = table_with(app, "Calls / case").set_index("Architecture")
        self.assertIn("GD1", activity.loc["API + Gemini Decision", "Calls / case"])
        self.assertIn("TS0", activity.loc["API + Gemini Decision", "Calls / case"])
        self.assertIn("TS1", activity.loc["API + TypeSafe", "Calls / case"])
        self.assertIn("7/7 architectures recorded", " ".join(item.value for item in app.caption))
        self.assertEqual(self.path.read_bytes(), before)

    def test_decision_activity_displays_reported_model_and_provider_id_when_recorded(self):
        from test_decision_comparison import make_google_snapshot

        snapshot = make_google_snapshot(reported_model="reported-decision-model", reported_id="provider-id")
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
        app = self.app()
        inspect_run(app, snapshot.summary.run_id)
        activity = table_with(app, "Service")
        self.assertEqual(activity.iloc[0]["Requested model"], "gemini-decision-eap")
        self.assertEqual(activity.iloc[0]["Reported model"], "reported-decision-model")
        self.assertEqual(activity.iloc[0]["Provider response ID"], "provider-id")

    def test_google_failure_without_investigation_keeps_unknowns_visible(self):
        from test_decision_comparison import make_google_snapshot

        snapshot = make_google_snapshot(failed=True)
        with SqliteRunStore(self.path) as store:
            store.save(snapshot)
        app = self.app()
        inspect_run(app, snapshot.summary.run_id)
        self.assertFalse(app.exception)
        activity = table_with(app, "Service")
        self.assertEqual(activity.iloc[0]["Status"], "No valid response")
        self.assertEqual(activity.iloc[0]["Latency (ms)"], "Unavailable")
        self.assertEqual(activity.iloc[0]["Tokens (input/output)"], "Unavailable")
        self.assertEqual(activity.iloc[0]["Charge coverage"], "Unknown charge")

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
