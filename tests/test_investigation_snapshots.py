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
from soc_demo.experiment import ScriptedAnalyst
from soc_demo.failures import RunFailure
from soc_demo.human_tasks import HumanLaborRate, HumanTaskStatus
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.sqlite_runs import SqliteRunStore
from test_comparison import LookupStore, pair_for
from test_human_tasks import at
from test_investigation import Component, inputs, run, turn
from test_llm_only import make_llm_input
from test_llm_only_investigation import ToolThenDecisionClient, investigation_config


ROOT = Path(__file__).parents[1]


def bec_snapshot():
    replay = run_bec_replay(ROOT / "scenarios/frontier-bank/phishing",
                            ROOT / "sops/frontier-bank/requirements.json")
    return capture_run(replay.experiment_input, replay.triage_result,
                       investigation_config=bec_investigation()), replay


def mcp_snapshot():
    from soc_demo.llm_only_investigation import run_llm_only_investigation

    experiment_input = make_llm_input()
    configuration = investigation_config()
    client = ToolThenDecisionClient()
    result = run_llm_only_investigation(
        experiment_input, client, ScriptedAnalyst({}), configuration,
    )
    return capture_run(
        experiment_input, result, investigation_config=configuration,
    ), result


class InvestigationSnapshotTest(unittest.TestCase):
    def test_mcp_snapshot_round_trip_preserves_model_input_without_replay(self):
        snapshot, result = mcp_snapshot()

        self.assertEqual(snapshot.schema_version, 3)
        document = snapshot.to_dict()
        execution = document["triage_result"]["investigation"]["mcp_tool_executions"][0]
        attempt = document["triage_result"]["experiment_run"]["enrichment_attempts"][0]
        self.assertEqual(execution["tool_call"]["call_id"], "lookup-1")
        self.assertEqual(execution["tool_call"]["arguments"], {
            "target": "https://example.invalid/login",
        })
        self.assertEqual(execution["attempt_id"], attempt["attempt_id"])
        self.assertEqual(execution["output"]["attempt_id"], attempt["attempt_id"])
        self.assertEqual(execution["response_id"], "response-1")
        self.assertEqual(execution["model_call_id"], "llm-decision")
        self.assertEqual(execution["turn_index"], 0)
        self.assertEqual(execution["call_ordinal"], 0)
        self.assertTrue(execution["released_to_model"])
        self.assertEqual(result.investigation.turn_offsets_ms, (0, 90))

        with patch("soc_demo.mcp.MockMcpServer.call",
                   side_effect=AssertionError("loading must not execute MCP tools")):
            with patch("soc_demo.experiment.ExperimentRunner.run",
                       side_effect=AssertionError("loading must not run decisions")):
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "runs.sqlite3"
                    with SqliteRunStore(path) as store:
                        store.save(snapshot)
                    with SqliteRunStore(path, read_only=True) as store:
                        restored = store.get(snapshot.summary.run_id)

        self.assertEqual(restored, snapshot)

    def test_mcp_snapshot_rejects_broken_execution_links(self):
        snapshot, _ = mcp_snapshot()
        changes = (
            lambda execution: execution["tool_call"].update(call_id="other-call"),
            lambda execution: execution["tool_call"]["arguments"].update(
                target="https://attacker.invalid/",
            ),
            lambda execution: execution["output"].update(response={"status": "changed"}),
            lambda execution: execution.update(response_id="missing-response"),
            lambda execution: execution.update(model_call_id="missing-call"),
            lambda execution: execution.update(attempt_id="missing-attempt"),
            lambda execution: execution.update(turn_index=99),
            lambda execution: execution.update(released_to_model=False),
        )
        for change in changes:
            document = snapshot.to_dict()
            change(document["triage_result"]["investigation"]["mcp_tool_executions"][0])
            with self.subTest(change=change), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))

    def test_schema_three_snapshot_without_model_call_id_remains_readable(self):
        snapshot, _ = mcp_snapshot()
        document = snapshot.to_dict()
        execution = document["triage_result"]["investigation"]["mcp_tool_executions"][0]
        execution.pop("model_call_id", None)
        second_request = document["triage_result"]["model_requests"][1]
        second_request["input"]["previous_response_id"] = "response-1"
        second_request["input"].pop("previous_call_id")

        restored = RunSnapshot(json.dumps(document))

        self.assertEqual(restored.schema_version, 3)

    def test_mcp_snapshot_requires_every_executed_attempt_to_be_linked(self):
        snapshot, _ = mcp_snapshot()
        document = snapshot.to_dict()
        document["triage_result"]["investigation"]["mcp_tool_executions"] = []

        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

        document = snapshot.to_dict()
        document["schema_version"] = 2
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

        document = snapshot.to_dict()
        del document["triage_result"]["investigation"]["turns"]
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_mcp_snapshot_reconciles_attempt_cost_with_recorded_cost(self):
        snapshot, _ = mcp_snapshot()
        document = snapshot.to_dict()
        attempt = document["triage_result"]["experiment_run"]["enrichment_attempts"][0]
        changed_cost = attempt["cost_usd"] + 0.01
        attempt["cost_usd"] = changed_cost
        document["triage_result"]["investigation"]["mcp_tool_executions"][0][
            "output"
        ]["cost_usd"] = changed_cost

        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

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
                         {
                             key: value for key, value in to_dict(
                                 replay.triage_result.investigation,
                             ).items() if key not in {"turns", "mcp_tool_executions"}
                         })
        self.assertEqual(document["experiment_input"]["scenario"],
                         to_dict(replay.experiment_input.scenario))
        self.assertEqual(document["triage_result"]["experiment_run"]["decisions"],
                         [to_dict(item) for item in replay.triage_result.experiment_run.decisions])
        self.assertEqual(restored.metrics, snapshot.metrics)

    def test_mcp_snapshot_keeps_serial_multi_call_order_and_model_context(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation
        from test_llm_only_investigation import ToolThenDecisionClient

        experiment_input = make_llm_input()
        configuration = investigation_config(limit=2)
        client = ToolThenDecisionClient(calls=(
            ("lookup-1", "https://example.invalid/login"),
            ("lookup-2", "https://example.invalid/login"),
        ))
        result = run_llm_only_investigation(
            experiment_input, client, ScriptedAnalyst({}), configuration,
        )
        snapshot = capture_run(
            experiment_input, result, investigation_config=configuration,
        )

        executions = snapshot.to_dict()["triage_result"]["investigation"][
            "mcp_tool_executions"
        ]
        self.assertEqual([item["call_ordinal"] for item in executions], [0, 1])
        self.assertEqual([item["tool_call"]["call_id"] for item in executions],
                         ["lookup-1", "lookup-2"])
        self.assertEqual(
            client.requests[1].input["tool_results"],
            [
                {"tool_call_id": item["tool_call"]["call_id"],
                 "tool_name": item["tool_call"]["name"], "output": item["output"]}
                for item in executions
            ],
        )

    def test_mcp_snapshot_preserves_failed_call_without_result_or_attempt(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        configuration = investigation_config()
        result = run_llm_only_investigation(
            experiment_input, ToolThenDecisionClient(extra_arguments={"unexpected": True}),
            ScriptedAnalyst({}), configuration,
        )
        snapshot = capture_run(
            experiment_input, result, investigation_config=configuration,
        )
        execution = snapshot.to_dict()["triage_result"]["investigation"][
            "mcp_tool_executions"
        ][0]

        self.assertEqual(snapshot.summary.terminal_outcome, "failed")
        self.assertEqual(execution["status"], "failed")
        self.assertIsNone(execution["attempt_id"])
        self.assertIsNone(execution["output"])
        self.assertFalse(execution["released_to_model"])

        document = snapshot.to_dict()
        document["triage_result"]["investigation"]["mcp_tool_executions"][0][
            "attempt_id"
        ] = "fabricated-attempt"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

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
                expected_investigation = to_dict(result.investigation)
                expected_investigation.pop("turns")
                expected_investigation.pop("mcp_tool_executions")
                self.assertEqual(
                    restored.to_dict()["triage_result"]["investigation"],
                    expected_investigation,
                )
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
        saved_attempts = restored.to_dict()["triage_result"]["experiment_run"][
            "enrichment_attempts"
        ]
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
