"""Verify saved investigations preserve acquired evidence and accountable work."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from soc_demo.bec_profile import bec_investigation
from soc_demo.bec_replay import run_bec_replay
from soc_demo.comparison import compare_runs
from soc_demo.comparison_records import ComparisonError
from soc_demo.domain import EnrichmentAttempt, EvidenceRef, EvidenceStatus, ExperimentArm, to_dict
from soc_demo.failures import RunFailure
from soc_demo.human_tasks import HumanLaborRate, HumanTaskStatus
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.sqlite_runs import SqliteRunStore
from test_comparison import LookupStore, pair_for
from test_human_tasks import at
from test_investigation import Component, inputs, run, turn


ROOT = Path(__file__).parents[1]


def bec_snapshot():
    replay = run_bec_replay(ROOT / "scenarios/frontier-bank/phishing",
                            ROOT / "sops/frontier-bank/requirements.json")
    return capture_run(replay.experiment_input, replay.triage_result,
                       investigation_config=bec_investigation()), replay


class InvestigationSnapshotTest(unittest.TestCase):
    def test_bec_round_trip_preserves_runtime_evidence_without_running_decisions(self):
        snapshot, replay = bec_snapshot()
        with patch("soc_demo.experiment.ExperimentRunner.run",
                   side_effect=AssertionError("loading must not run decisions")):
            with TemporaryDirectory() as directory:
                path = Path(directory) / "runs.sqlite3"
                with SqliteRunStore(path) as store:
                    store.save(snapshot)
                with SqliteRunStore(path, read_only=True) as store:
                    restored = store.get(snapshot.summary.run_id)
                    self.assertEqual(store.list_runs(), (snapshot.summary,))
        self.assertEqual(restored, snapshot)
        self.assertEqual(restored.schema_version, 2)
        document = restored.to_dict()
        self.assertEqual(document["investigation_config"], to_dict(bec_investigation()))
        self.assertEqual(document["triage_result"]["investigation"],
                         to_dict(replay.triage_result.investigation))
        self.assertEqual(document["experiment_input"]["scenario"],
                         to_dict(replay.experiment_input.scenario))
        self.assertEqual(document["triage_result"]["experiment_run"]["decisions"],
                         [to_dict(item) for item in replay.triage_result.experiment_run.decisions])
        self.assertEqual(restored.metrics, snapshot.metrics)

    def test_unsuccessful_tasks_and_later_failures_keep_work_and_unknowns(self):
        for outcome in ("no_response", "failed", "timed_out", "later_failure"):
            with self.subTest(outcome=outcome):
                experiment_input, intent, config = inputs()
                script = config.scripts[0]
                if outcome in {"no_response", "failed"}:
                    script = replace(
                        script, outcome=HumanTaskStatus(outcome), observation=None,
                        error_code="source_unavailable" if outcome == "failed" else None,
                    )
                script = replace(script, labor_rate=HumanLaborRate("fraud_operations", None, None))
                config = replace(config, scripts=(script,))
                if outcome == "timed_out":
                    intent = replace(intent, timeout_ms=40)

                def advance(context):
                    if context.turn_index == 0:
                        return turn(context, intent=intent)
                    if outcome == "later_failure":
                        raise RuntimeError("component unavailable")
                    return turn(context)

                result = run(experiment_input, Component(advance), config)
                snapshot = capture_run(experiment_input, result, investigation_config=config)
                restored = RunSnapshot(snapshot.document_json)
                self.assertEqual(restored.to_dict()["triage_result"]["investigation"],
                                 to_dict(result.investigation))
                self.assertEqual(restored.metrics.human_handling_ms,
                                 20 if outcome == "timed_out" else 30)
                self.assertEqual(restored.metrics.cost.unknown_charge_count,
                                 2 if outcome == "later_failure" else 1)
                self.assertEqual(restored.metrics.unknown_duration_count,
                                 1 if outcome == "later_failure" else 0)

    def test_capture_requires_the_matching_configuration_and_cannot_downgrade(self):
        snapshot, replay = bec_snapshot()
        for config in (None, replace(bec_investigation(), max_human_tasks=2)):
            with self.subTest(config=config), self.assertRaises(RunFormatError):
                capture_run(replay.experiment_input, replay.triage_result,
                            investigation_config=config)
        document = snapshot.to_dict()
        document["schema_version"] = 1
        del document["investigation_config"]
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))
        document = snapshot.to_dict()
        document["investigation_config"]["scripts"][0]["worker_id"] = "another-worker"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_legacy_schema_two_configurations_may_omit_mcp_defaults(self):
        snapshot, _ = bec_snapshot()
        document = snapshot.to_dict()
        document["investigation_config"].pop("max_mcp_tool_calls")
        document["investigation_config"].pop("mcp_tool_definitions")

        restored = RunSnapshot(json.dumps(document))

        self.assertEqual(restored.schema_version, 2)
        self.assertNotIn("max_mcp_tool_calls", restored.to_dict()["investigation_config"])

    def test_saved_tasks_must_reconcile_with_scripts_and_the_shared_timeline(self):
        snapshot, _ = bec_snapshot()
        changes = (
            ("observation", lambda task: task["evidence_event"]["payload"]["observation"][
                "attestation"].update(response="confirmed")),
            ("run", lambda task: task["request"].update(run_id="another-run")),
            ("completion", lambda task: task.update(completed_at="2026-09-18T11:03:00+00:00")),
            ("labor", lambda task: task.update(labor_cost_usd="0")),
            ("span", lambda task: task["stage_spans"][0].update(duration_ms=0)),
        )
        for name, change in changes:
            with self.subTest(change=name):
                document = snapshot.to_dict()
                change(document["triage_result"]["investigation"]["task_results"][0])
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(document))
        document = snapshot.to_dict()
        span = next(item for item in document["triage_result"]["stage_spans"]
                    if item["kind"] == "human_task_wait")
        span["record_ids"] = []
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_saved_findings_use_delivered_evidence_not_later_scenario_events(self):
        experiment_input, intent, config = inputs()
        component = Component(lambda context: turn(
            context, intent=intent if context.turn_index == 0 else None, duration=100,
        ))
        result = run(experiment_input, component, config)
        snapshot = capture_run(experiment_input, result, investigation_config=config)
        for reference_id in ("undelivered-event", "missing-evidence"):
            document = snapshot.to_dict()
            document["triage_result"]["experiment_run"]["decisions"][0]["evidence_refs"] = [
                {"source_type": "event", "reference_id": reference_id},
            ]
            with self.subTest(reference_id=reference_id), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))
        document = snapshot.to_dict()
        document["triage_result"]["investigation"]["turn_offsets_ms"][1] = 400
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_matching_totals_cannot_hide_omitted_task_or_review_labor(self):
        snapshot, _ = bec_snapshot()
        for amount in ("0", "2"):
            document = snapshot.to_dict()
            document["triage_result"]["cost"]["analyst_cost_usd"] = amount
            document["metrics"]["cost"]["analyst_cost_usd"] = amount
            with self.subTest(amount=amount), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))

    def test_enrichment_fits_decision_turns_and_future_observations_remain_failure_only(self):
        experiment_input, intent, config = inputs()
        attempt = EnrichmentAttempt(
            "lookup-1", "fixture", "treasury", "instruction_lookup", "payment-1",
            at(0), at(100), EvidenceStatus.AVAILABLE, 1, 100, cost_usd=0,
        )
        component = Component(lambda context: turn(
            context, intent=intent, duration=100, enrichment_attempts=(attempt,),
        ) if context.turn_index == 0 else turn(
            context, refs=(EvidenceRef("enrichment", attempt.attempt_id),),
        ))
        result = run(experiment_input, component, config)
        snapshot = capture_run(experiment_input, result, investigation_config=config)
        for changes in (
            {"observed_at": at(10_000)},
            {"attempted_at": at(150), "observed_at": at(250)},
        ):
            document = snapshot.to_dict()
            document["triage_result"]["experiment_run"]["enrichment_attempts"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))

        component = Component(lambda context: turn(
            context, intent=intent, duration=100,
        ) if context.turn_index == 0 else turn(
            context, duration=100, decision=None,
            enrichment_attempts=(replace(attempt, attempted_at=at(300), observed_at=at(10_000)),),
            failure=RunFailure("turn-1", "source_failure", "SourceError"),
        ))
        result = run(experiment_input, component, config)
        self.assertEqual(result.failure.code, "source_failure")
        restored = RunSnapshot(capture_run(
            experiment_input, result, investigation_config=config,
        ).document_json)
        self.assertEqual(restored.summary.terminal_outcome, "failed")
        saved_attempts = restored.to_dict()["triage_result"]["experiment_run"]["enrichment_attempts"]
        self.assertEqual(saved_attempts,
                         [to_dict(item) for item in result.experiment_run.enrichment_attempts])

    def test_paired_investigations_require_matching_acquisition_controls(self):
        def snapshot_for(arm, task_limit):
            experiment_input, _, config = inputs(arm)
            experiment_input = replace(experiment_input, spec=replace(
                experiment_input.spec, run_id=arm.value,
            ))
            config = replace(config, max_human_tasks=task_limit)
            result = run(experiment_input, Component(lambda context: turn(context)), config)
            return capture_run(experiment_input, result, investigation_config=config)

        baseline = snapshot_for(ExperimentArm.API_ONLY, 1)
        for task_limit in (1, 2):
            snapshots = (baseline, snapshot_for(ExperimentArm.LLM_ONLY, task_limit))
            store = LookupStore(snapshots)
            if task_limit == 1:
                report = compare_runs(store, (pair_for("paired", snapshots),),
                                      baseline_arm=ExperimentArm.API_ONLY)
                self.assertEqual(report.comparisons[1].execution_latency_delta_ms, 0)
            else:
                with self.assertRaisesRegex(ComparisonError, "investigation_config"):
                    compare_runs(store, (pair_for("paired", snapshots),),
                                 baseline_arm=ExperimentArm.API_ONLY)


if __name__ == "__main__":
    unittest.main()
