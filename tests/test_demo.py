"""Verify the offline demo through persistence and paired comparison."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from soc_demo.cli import main
from soc_demo.demo import DEMO_VERSION, run_demo
from soc_demo.domain import ExperimentArm, SchemaError
from soc_demo.models import ModelError
from soc_demo.sqlite_runs import SqliteRunStore


class DemoTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "demo.sqlite3"

    def test_five_arms_run_offline_and_keep_shared_controls(self):
        with (
            patch.dict(os.environ, {"SOC_DEMO_MODE": "live", "GEMINI_API_KEY": "unused-secret"}),
            patch("socket.socket", side_effect=AssertionError("Network access is forbidden")),
            patch("time.sleep", side_effect=AssertionError("Logical time must not sleep")),
            SqliteRunStore(self.path) as store,
        ):
            report = run_demo(store)
            self.assertEqual(report.measurement_basis, "scripted_mock")
            self.assertEqual(report.comparison.pair_count, 1)
            self.assertEqual(report.comparison.baseline_arm, ExperimentArm.API_ONLY)
            self.assertEqual(len(store.list_runs()), 5)
            rows = {row.arm: row for row in report.comparison.comparisons}
            self.assertEqual(set(rows), set(ExperimentArm))
            for arm, row in rows.items():
                with self.subTest(arm=arm):
                    snapshot = store.get(row.run_id)
                    document = snapshot.to_dict()
                    inputs = document["experiment_input"]
                    configuration = inputs["spec"]["configuration"]
                    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
                    self.assertEqual(
                        inputs["spec"]["configuration_ref"]["content_hash"],
                        hashlib.sha256(encoded.encode()).hexdigest(),
                    )
                    self.assertEqual(configuration["mode"], "mock")
                    self.assertEqual(configuration["settings"]["assumptions"], report.assumptions)
                    self.assertEqual(row.metrics.terminal_outcome, "ready_for_action")
                    self.assertEqual(row.metrics.review_completed_count, 1)
                    self.assertEqual(row.metrics.human_queue_ms, 60000)
                    self.assertEqual(row.metrics.human_handling_ms, 120000)
                    self.assertEqual(row.metrics.cost.analyst_cost_usd, "2.5")
                    self.assertEqual(row.metrics.enrichment_call_count, 1)
                    self.assertEqual(row.metrics.action_attempt_count, 0)
                    self.assertEqual(row.metrics.unknown_duration_count, 0)
                    self.assertEqual(row.metrics.cost.unknown_charge_count, 0)
                    self.assertIsNone(document["action_result"])
                    self.assertNotIn("unused-secret", snapshot.document_json)
            expected_deltas = {
                ExperimentArm.API_ONLY: (0, "0"),
                ExperimentArm.API_LLM: (100, "0.00014"),
                ExperimentArm.API_TYPESAFE: (100, "0.00014"),
                ExperimentArm.LLM_ONLY: (200, "0.00028"),
                ExperimentArm.API_LLM_TYPESAFE: (200, "0.00028"),
            }
            for arm, (latency, cost) in expected_deltas.items():
                self.assertEqual(rows[arm].execution_latency_delta_ms, latency)
                self.assertEqual(rows[arm].total_cost_delta_usd, cost)

    def test_llm_only_collects_evidence_through_tools(self):
        with SqliteRunStore(self.path) as store:
            run_demo(store)
            snapshot = store.get(f"{DEMO_VERSION}-llm_only")
            llm = snapshot.to_dict()["triage_result"]
            enriched = store.get(f"{DEMO_VERSION}-api_llm").to_dict()["triage_result"]
            validated = store.get(f"{DEMO_VERSION}-api_llm_typesafe").to_dict()["triage_result"]
        self.assertEqual(snapshot.schema_version, 3)
        investigation = llm["investigation"]
        self.assertEqual([turn["turn_index"] for turn in investigation["turns"]], [0, 1])
        executions = investigation["mcp_tool_executions"]
        self.assertEqual(len(executions), 1)
        self.assertEqual(executions[0]["tool_call"]["name"], "lookup_url_lookup")
        self.assertTrue(executions[0]["released_to_model"])
        self.assertEqual(len(llm["model_requests"]), 2)
        first, second = llm["model_requests"]
        self.assertEqual(set(first["input"]), {"case", "sop", "tool_results"})
        self.assertEqual(first["input"]["tool_results"], [])
        self.assertTrue(first["tools"])
        self.assertNotIn("enrichment", first["input"])
        self.assertTrue(second["input"]["tool_results"])
        self.assertEqual(len(enriched["model_requests"]), 1)
        api_request = enriched["model_requests"][0]
        self.assertTrue(api_request["input"]["enrichment"])
        self.assertEqual(api_request["tools"], [])
        self.assertEqual(first["input"]["sop"], api_request["input"]["sop"])
        request = validated["typesafe_requests"][0]
        self.assertEqual(request["call_id"], "typesafe-sop-check")
        self.assertIn("candidate", request["state"])
        self.assertIn("sop", request["state"])

    def test_run_groups_are_repeatable_and_separate(self):
        with SqliteRunStore(self.path) as store:
            original = run_demo(store)
        with SqliteRunStore(self.path) as reopened:
            self.assertEqual(run_demo(reopened), original)
            other = run_demo(reopened, run_group="second-demo")
            self.assertEqual(len(reopened.list_runs()), 10)
            self.assertTrue(
                {row.run_id for row in original.comparison.comparisons}.isdisjoint(
                    row.run_id for row in other.comparison.comparisons
                )
            )

    def test_invalid_run_group_does_not_save_runs(self):
        with SqliteRunStore(self.path) as store:
            for value in (None, "", "two words", "../escape", "a" * 65):
                with self.subTest(value=value), self.assertRaises(SchemaError):
                    run_demo(store, run_group=value)
            self.assertEqual(store.list_runs(), ())

    def test_cli_writes_json_and_reports_conflicts_without_a_traceback(self):
        arguments = ["demo", "--database", str(self.path), "--run-group", "cli-run"]
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(arguments), 0)
        document = json.loads(output.getvalue())
        self.assertEqual(document["measurement_basis"], "scripted_mock")
        self.assertEqual(document["comparison"]["mode"], "mock")
        with SqliteRunStore(self.path) as store:
            saved_llm = store.get("cli-run-llm_only")
            before = tuple(store.get(row.run_id) for row in store.list_runs())
        self.assertEqual(saved_llm.schema_version, 3)
        self.assertEqual(
            len(saved_llm.to_dict()["triage_result"]["investigation"]["mcp_tool_executions"]),
            1,
        )
        error = StringIO()
        with patch("soc_demo.demo._MODEL_LATENCY_MS", 101), redirect_stderr(error):
            self.assertEqual(main(arguments), 1)
        self.assertIn("Choose a new --run-group", error.getvalue())
        self.assertNotIn("Traceback", error.getvalue())
        with SqliteRunStore(self.path) as store:
            self.assertEqual(tuple(store.get(row.run_id) for row in store.list_runs()), before)

    def test_cli_reports_database_errors(self):
        self.path.write_text("not a database", encoding="utf-8")
        error = StringIO()
        with redirect_stderr(error):
            self.assertEqual(main(["demo", "--database", str(self.path)]), 1)
        self.assertIn("Could not open run database", error.getvalue())
        self.assertEqual(self.path.read_text(encoding="utf-8"), "not a database")

    def test_cli_retains_failed_runs_and_returns_a_failure_exit_code(self):
        output = StringIO()
        with (
            patch(
                "soc_demo.scripted.ScriptedModelClient.generate",
                side_effect=ModelError("Synthetic provider failure"),
            ),
            redirect_stdout(output),
        ):
            self.assertEqual(main(["demo", "--database", str(self.path)]), 1)
        document = json.loads(output.getvalue())
        self.assertEqual(
            sum(item["aggregate"]["failed_run_count"]
                for item in document["comparison"]["summaries"]),
            3,
        )
        with SqliteRunStore(self.path) as store:
            self.assertEqual(len(store.list_runs()), 5)

    def test_module_entry_point_works_outside_repository(self):
        source = Path(__file__).resolve().parents[1] / "src"
        result = subprocess.run(
            [sys.executable, "-m", "soc_demo", "demo", "--database", str(self.path)],
            cwd=self.path.parent,
            env={**os.environ, "PYTHONPATH": str(source)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        document = json.loads(result.stdout)
        self.assertEqual(len(document["comparison"]["comparisons"]), 5)


if __name__ == "__main__":
    unittest.main()
