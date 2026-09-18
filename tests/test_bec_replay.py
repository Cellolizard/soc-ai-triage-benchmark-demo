"""Verify a corpus replay accounts for evidence acquisition and preserves uncertainty."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soc_demo.api_investigation import ApiOnlyInvestigationComponent
from soc_demo.bec_profile import bec_investigation
from soc_demo.bec_replay import run_bec_replay
from soc_demo.cli import main
from soc_demo.domain import RunMode
from soc_demo.errors import WorkflowError
from soc_demo.human_tasks import HumanTaskStatus
from soc_demo.metrics import calculate_run_metrics, trace_from_triage
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]
CORPUS = ROOT / "scenarios/frontier-bank/phishing"
SOP = ROOT / "sops/frontier-bank/requirements.json"


class BecReplayTest(unittest.TestCase):
    def test_replay_collects_the_signoff_and_accounts_for_elapsed_time_and_labor(self):
        run = run_bec_replay(CORPUS, SOP)
        result = run.triage_result
        self.assertIsNone(result.failure)
        self.assertEqual(result.experiment_run.mode, RunMode.MOCK)
        decision = result.experiment_run.decisions[0]
        findings = {item.question_id: item for item in decision.judgments}
        self.assertEqual(findings["instruction_verification"].value, "failed")
        self.assertEqual(findings["financial_exposure"].value, "pending")
        self.assertEqual(findings["message_assessment"].value, "undetermined")
        task, = result.investigation.task_results
        self.assertEqual(task.status, HumanTaskStatus.COMPLETED)
        self.assertNotIn(task.evidence_event, run.experiment_input.scenario.case.events)
        self.assertIn(task.evidence_event.event_id,
                      [ref.reference_id
                       for ref in findings["instruction_verification"].evidence_refs])
        self.assertEqual(datetime.fromisoformat(task.request.requested_at),
                         datetime.fromisoformat("2026-09-18T11:00:00.230+00:00"))
        self.assertEqual(datetime.fromisoformat(task.completed_at),
                         datetime.fromisoformat("2026-09-18T11:04:00.230+00:00"))
        metrics = calculate_run_metrics(trace_from_triage(result))
        self.assertEqual(metrics.total_latency_ms, 540_240)
        self.assertEqual(metrics.human_handling_ms, 300_000)
        self.assertEqual(Decimal(task.labor_cost_usd), Decimal("2"))
        self.assertEqual(Decimal(metrics.cost.analyst_cost_usd), Decimal("5.75"))
        self.assertEqual(Decimal(metrics.cost.total_known_cost_usd), Decimal("5.76"))
        self.assertEqual(metrics.cost.unknown_charge_count, 2)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 4)
        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(result.status, "pending_review")
        repeated = run_bec_replay(CORPUS, SOP)
        self.assertEqual(run.experiment_input.spec.run_id, repeated.experiment_input.spec.run_id)
        self.assertEqual(result.experiment_run.decisions,
                         repeated.triage_result.experiment_run.decisions)

    def test_unanswered_collection_remains_unknown_and_changes_the_pinned_run(self):
        original = run_bec_replay(CORPUS, SOP)
        config = bec_investigation()
        missing = replace(config, scripts=tuple(replace(
            script, outcome=HumanTaskStatus.NO_RESPONSE, observation=None,
        ) for script in config.scripts))
        run = run_bec_replay(CORPUS, SOP, investigation=missing)
        self.assertIsNone(run.triage_result.failure)
        judgment = next(item for item in run.triage_result.experiment_run.decisions[0].judgments
                        if item.question_id == "instruction_verification")
        self.assertEqual(judgment.value, "unknown")
        self.assertEqual(judgment.event_findings[0].value, "unknown")
        self.assertEqual(run.triage_result.investigation.task_results[0].status,
                         HumanTaskStatus.NO_RESPONSE)
        self.assertIn("instruction_verification",
                      run.triage_result.experiment_run.review_requests[0].reason)
        self.assertNotEqual(original.experiment_input.spec.configuration_ref,
                            run.experiment_input.spec.configuration_ref)
        self.assertNotEqual(original.experiment_input.spec.run_id, run.experiment_input.spec.run_id)
        metrics = calculate_run_metrics(trace_from_triage(run.triage_result))
        self.assertEqual(Decimal(metrics.cost.analyst_cost_usd), Decimal("5.75"))

    def test_cli_reports_findings_and_metrics_without_persisting_an_investigation(self):
        output = io.StringIO()
        with patch("soc_demo.cli.SqliteRunStore", side_effect=AssertionError("must not save")):
            with redirect_stdout(output):
                status = main(["bec-replay", "--corpus", str(CORPUS), "--sop", str(SOP)])
        self.assertEqual(status, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["mode"], "mock")
        self.assertEqual(report["findings"]["instruction_verification"], "failed")
        self.assertEqual(report["metrics"]["total_latency_ms"], 540_240)
        self.assertFalse(report["saved"])
        self.assertEqual(report["tasks"][0]["status"], "completed")
        output, errors = io.StringIO(), io.StringIO()
        missing = SOP.with_name("missing-replay-sop.json")
        with redirect_stdout(output), redirect_stderr(errors):
            status = main(["bec-replay", "--corpus", str(CORPUS), "--sop", str(missing)])
        self.assertEqual(status, 1)
        self.assertEqual(output.getvalue(), "")
        self.assertIn(missing.name, errors.getvalue())

    def test_changed_instruction_cannot_reuse_the_profiles_recorded_signoff(self):
        payload = json.loads((CORPUS / "bec-pending.json").read_text(encoding="utf-8"))
        payload["case"]["events"][0]["payload"]["beneficiary"] = "another-beneficiary"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "changed.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(WorkflowError, "subject"):
                run_bec_replay(Path(directory), SOP)

    def test_cli_explicit_save_retains_a_repeatable_mock_snapshot(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "bec.sqlite3"
            args = ["bec-replay", "--corpus", str(CORPUS), "--sop", str(SOP),
                    "--database", str(database)]
            with (
                patch.dict("os.environ", {"SOC_DEMO_MODE": "live", "GEMINI_API_KEY": "unused"}),
                patch("socket.socket", side_effect=AssertionError("must not call providers")),
            ):
                for _ in range(2):
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(main(args), 0)
                    report = json.loads(output.getvalue())
                    self.assertTrue(report["saved"])
                    self.assertEqual(report["database"], str(database))
                    self.assertEqual(report["mode"], "mock")
                    with SqliteRunStore(database, read_only=True) as store:
                        self.assertEqual(len(store.list_runs()), 1)
                        snapshot = store.get(report["run_id"])
                    self.assertEqual(snapshot.schema_version, 2)
                    self.assertEqual(report["snapshot_hash"], snapshot.content_hash)
                    self.assertEqual(snapshot.to_dict()["triage_result"]["investigation"][
                        "task_results"], report["tasks"])

    def test_cli_save_errors_do_not_claim_success_or_change_existing_content(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "bec.sqlite3"
            args = ["bec-replay", "--corpus", str(CORPUS), "--database", str(database)]
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                status = main([*args, "--sop", str(SOP.with_name("missing.json"))])
            self.assertEqual(status, 1)
            self.assertFalse(database.exists())
            self.assertEqual(output.getvalue(), "")
            self.assertIn("missing.json", errors.getvalue())

            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([*args, "--sop", str(SOP)]), 0)
            before = database.read_bytes()
            replay = run_bec_replay(CORPUS, SOP)
            changed = replace(replay, triage_result=replace(
                replay.triage_result, analyst_version="changed-reviewer",
            ))
            output, errors = io.StringIO(), io.StringIO()
            with (patch("soc_demo.cli.run_bec_replay", return_value=changed),
                  redirect_stdout(output), redirect_stderr(errors)):
                self.assertEqual(main([*args, "--sop", str(SOP)]), 1)
            self.assertEqual(output.getvalue(), "")
            self.assertIn("--run-group", errors.getvalue())
            self.assertEqual(database.read_bytes(), before)

            invalid = Path(directory) / "invalid.sqlite3"
            invalid.write_bytes(b"not a database")
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                status = main(["bec-replay", "--corpus", str(CORPUS), "--sop", str(SOP),
                               "--database", str(invalid)])
            self.assertEqual(status, 1)
            self.assertEqual(output.getvalue(), "")
            self.assertTrue(errors.getvalue())
            self.assertEqual(invalid.read_bytes(), b"not a database")

    def test_cli_saves_completed_work_when_a_later_turn_fails(self):
        original = ApiOnlyInvestigationComponent.advance

        def advance(component, context):
            if context.turn_index > 0:
                raise RuntimeError("synthetic interruption")
            return original(component, context)

        with TemporaryDirectory() as directory:
            database = Path(directory) / "failed.sqlite3"
            output = io.StringIO()
            with (patch.object(ApiOnlyInvestigationComponent, "advance", advance),
                  redirect_stdout(output)):
                status = main(["bec-replay", "--corpus", str(CORPUS), "--sop", str(SOP),
                               "--database", str(database)])
            self.assertEqual(status, 1)
            report = json.loads(output.getvalue())
            self.assertTrue(report["saved"])
            with SqliteRunStore(database, read_only=True) as store:
                saved = store.get(report["run_id"])
            self.assertEqual(saved.summary.terminal_outcome, "failed")
            self.assertEqual(saved.summary.unknown_duration_count, 1)
            self.assertEqual(saved.to_dict()["triage_result"]["investigation"][
                "task_results"][0]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
