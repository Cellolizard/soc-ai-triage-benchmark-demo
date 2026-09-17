"""Verify read-only dashboard interactions and measurement coverage."""

import importlib.util
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from soc_demo.cli import main
from soc_demo.demo import DEMO_VERSION, run_demo
from soc_demo.domain import ExperimentArm
from soc_demo.sqlite_runs import SqliteRunStore
from test_sqlite_runs import make_snapshot


_HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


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

    def test_failed_run_keeps_unknown_totals_and_exact_known_costs(self):
        with SqliteRunStore(self.path) as store:
            store.save_many((
                make_snapshot(ExperimentArm.API_ONLY, run_id="baseline"),
                make_snapshot(ExperimentArm.LLM_ONLY, run_id="failed", failed=True),
            ))
        app = self.app()
        app.selectbox(key="inspect_run").set_value("failed").run()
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


if __name__ == "__main__":
    unittest.main()
