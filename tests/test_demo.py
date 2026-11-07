"""Verify the offline demo through persistence and paired comparison."""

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

from soc_demo.arm_capabilities import LEGACY_ARMS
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
            self.assertEqual(set(rows), set(LEGACY_ARMS))
            for arm, row in rows.items():
                with self.subTest(arm=arm):
                    snapshot = store.get(row.run_id)
                    document = snapshot.to_dict()
                    inputs = document["experiment_input"]
                    configuration = inputs["spec"]["configuration"]
                    configuration_ref = inputs["spec"]["configuration_ref"]
                    self.assertEqual(configuration_ref["artifact_id"],
                                     configuration["configuration_id"])
                    self.assertEqual(len(configuration_ref["content_hash"]), 64)
                    self.assertEqual(configuration["mode"], "mock")
                    self.assertEqual(
                        configuration["settings"]["profile"]["profile_id"],
                        report.assumptions["profile_id"],
                    )
                    if arm in {
                        ExperimentArm.API_LLM,
                        ExperimentArm.API_TYPESAFE,
                        ExperimentArm.API_LLM_TYPESAFE,
                    }:
                        self.assertIn("decision_routing", configuration["settings"])
                    self.assertEqual(row.metrics.terminal_outcome, "pending_review")
                    self.assertEqual(row.metrics.review_completed_count, 1)
                    self.assertGreater(row.metrics.human_queue_ms, 0)
                    self.assertGreater(row.metrics.human_handling_ms, 0)
                    self.assertGreater(row.metrics.enrichment_call_count, 0)
                    self.assertEqual(row.metrics.action_attempt_count, 0)
                    self.assertIsNone(document["action_result"])
                    self.assertNotIn("unused-secret", snapshot.document_json)

    def test_llm_only_collects_evidence_through_tools(self):
        with SqliteRunStore(self.path) as store:
            run_demo(store)
            snapshots = {
                row.arm: store.get(row.run_id).to_dict()
                for row in store.list_runs()
            }
        llm_snapshot = snapshots[ExperimentArm.LLM_ONLY]
        llm = llm_snapshot["triage_result"]
        self.assertEqual(llm_snapshot["schema_version"], 3)
        investigation = llm["investigation"]
        self.assertEqual([turn["turn_index"] for turn in investigation["turns"]], [0, 1])
        executions = investigation["mcp_tool_executions"]
        self.assertEqual(len(executions), 1)
        self.assertEqual(executions[0]["tool_call"]["name"], "lookup_url_reputation")
        self.assertTrue(executions[0]["released_to_model"])
        self.assertEqual(len(llm["model_requests"]), 2)
        first, second = llm["model_requests"]
        self.assertEqual(
            set(first["input"]), {"case", "sop", "decision_contract", "tool_results"},
        )
        self.assertEqual(first["input"]["tool_results"], [])
        self.assertTrue(first["tools"])
        self.assertNotIn("enrichment", first["input"])
        self.assertTrue(second["input"]["tool_results"])
        sop_inputs = [first["input"]["sop"]]
        for arm in (ExperimentArm.API_LLM, ExperimentArm.API_TYPESAFE,
                    ExperimentArm.API_LLM_TYPESAFE):
            triage = snapshots[arm]["triage_result"]
            request = (
                triage["typesafe_requests"][0]
                if arm is not ExperimentArm.API_LLM else triage["model_requests"][0]
            )
            if arm is ExperimentArm.API_LLM:
                sop_inputs.append(request["input"]["sop"])
            else:
                sop_inputs.append(request["state"]["sop"])
                self.assertNotIn("candidate", request["state"])
        self.assertTrue(all(item == sop_inputs[0] for item in sop_inputs))
        self.assertIn("content_markdown", json.dumps(sop_inputs[0]))

    def test_hybrid_demo_routes_decisions_without_candidate_validation(self):
        with SqliteRunStore(self.path) as store:
            report = run_demo(store)
            row = next(
                item for item in report.comparison.comparisons
                if item.arm is ExperimentArm.API_LLM_TYPESAFE
            )
            snapshot = store.get(row.run_id).to_dict()

        hybrid = snapshot["triage_result"]
        llm_request, = hybrid["model_requests"]
        typesafe_request, = hybrid["typesafe_requests"]
        self.assertEqual(llm_request["call_id"], "routed-llm-assessment")
        self.assertEqual(typesafe_request["call_id"], "routed-typesafe-assessment")
        self.assertEqual(
            [item["question_id"] for item in llm_request["input"]["decision_contract"]["questions"]],
            ["message_assessment", "privileged_access_exposure"],
        )
        self.assertEqual(
            list(typesafe_request["questions"]),
            ["application_access_exposure", "privileged_access_exposure"],
        )
        self.assertNotIn("candidate", typesafe_request["state"])
        self.assertNotIn("sop_compliant", typesafe_request["questions"])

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
            llm_run = next(row for row in store.list_runs() if row.arm is ExperimentArm.LLM_ONLY)
            saved_llm = store.get(llm_run.run_id)
            before = tuple(store.get(row.run_id) for row in store.list_runs())
        self.assertEqual(saved_llm.schema_version, 3)
        self.assertEqual(
            len(saved_llm.to_dict()["triage_result"]["investigation"]["mcp_tool_executions"]),
            1,
        )
        error = StringIO()
        with (
            patch(
                "soc_demo.scenario_mock_model.ScenarioMockModelClient.generate",
                side_effect=ModelError("Synthetic provider failure"),
            ),
            redirect_stderr(error),
        ):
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
                "soc_demo.scenario_mock_model.ScenarioMockModelClient.generate",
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
