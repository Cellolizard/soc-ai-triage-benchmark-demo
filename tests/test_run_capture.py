"""Verify saved run contents and format validation."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.actions import ActionExecutionService, EffectState, SimulatedActionResult
from soc_demo.domain import (
    ActionAttemptStatus, ArtifactRef, EventFinding, EvidenceRef, ExperimentArm, Judgment,
    RunMode, to_dict,
)
from soc_demo.experiment import ExperimentInput
from soc_demo.human_tasks import subject_from_event
from soc_demo.metrics import aggregate_metrics, calculate_run_metrics, trace_from_triage
from soc_demo.models import ModelError
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.sops import load_sop_bundle, resolve_sop_bundle
from test_actions import (
    AllowPolicy,
    RecordingSimulator,
    make_spec_for_actions,
    make_triage_input,
    make_workflow_result,
)
from test_workflow import TIMESTAMP, make_scenario, make_spec


class RunCaptureTest(unittest.TestCase):
    def test_retains_event_findings_and_rejects_tampered_subjects_and_citations(self):
        harness = make_harness(ExperimentArm.API_ONLY, make_scenario())
        event = harness.experiment_input.scenario.case.events[0]
        ref = EvidenceRef("event", event.event_id)
        finding = EventFinding(
            event.event_id, event.source_namespace, subject_from_event(event).content_hash,
            "required", "The policy assessed this event.", (ref,),
        )
        judgment = Judgment("finding", "review_disposition", "required", "policy", TIMESTAMP,
                            evidence_refs=(ref,), event_findings=(finding,))
        harness.policy.result = replace(harness.policy.result, decision=replace(
            harness.policy.result.decision, judgments=(judgment,),
        ))
        result = harness.run()
        self.assertIsNone(result.failure)
        snapshot = capture_run(harness.experiment_input, result)
        restored = RunSnapshot(snapshot.document_json)
        saved = restored.to_dict()["triage_result"]["experiment_run"]["decisions"][0]
        self.assertEqual(saved["judgments"][0]["event_findings"], [to_dict(finding)])
        self.assertEqual(to_dict(result.experiment_run.decisions[0]), saved)
        for changes in (
            {"content_hash": "0" * 64},
            {"evidence_refs": [{"source_type": "enrichment", "reference_id": "missing"}]},
        ):
            document = snapshot.to_dict()
            saved_judgment = document["triage_result"]["experiment_run"]["decisions"][0][
                "judgments"
            ][0]
            saved_judgment["event_findings"][0].update(changes)
            if "evidence_refs" in changes:
                saved_judgment["evidence_refs"] = changes["evidence_refs"]
            with self.subTest(changes=changes), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))

    def test_legacy_judgments_can_omit_event_findings(self):
        harness = make_harness(ExperimentArm.API_ONLY, make_scenario())
        judgment = Judgment(
            "judgment", "review_disposition", "unknown", "policy", TIMESTAMP,
        )
        harness.policy.result = replace(harness.policy.result, decision=replace(
            harness.policy.result.decision, judgments=(judgment,),
        ))
        snapshot = capture_run(harness.experiment_input, harness.run())
        document = snapshot.to_dict()
        del document["triage_result"]["experiment_run"]["decisions"][0]["judgments"][0][
            "event_findings"
        ]
        restored = RunSnapshot(json.dumps(document))
        self.assertEqual(restored.metrics, snapshot.metrics)
        self.assertEqual(restored.to_dict(), document)

    def test_legacy_runs_can_omit_action_gate_and_target_scope_fields(self):
        harness = make_harness(ExperimentArm.API_ONLY, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        document = snapshot.to_dict()
        run = document["triage_result"]["experiment_run"]
        run.pop("action_gate_decisions")
        for proposal in run["action_proposals"]:
            proposal.pop("target_scope")

        restored = RunSnapshot(json.dumps(document))

        self.assertEqual(restored.metrics, snapshot.metrics)
        self.assertEqual(restored.to_dict(), document)

    def test_captures_each_arm_without_changing_results(self):
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                result = harness.run()
                before = to_dict(result)

                snapshot = capture_run(harness.experiment_input, result)

                self.assertEqual(snapshot.schema_version, 1)
                self.assertEqual(snapshot.summary.arm, arm)
                self.assertEqual(snapshot.summary.mode, RunMode.MOCK)
                self.assertEqual(snapshot.summary.run_id, result.experiment_run.run_id)
                self.assertEqual(
                    snapshot.summary.total_known_cost_usd, result.cost.total_known_cost_usd
                )
                self.assertEqual(
                    snapshot.metrics,
                    calculate_run_metrics(
                        trace_from_triage(result, harness.experiment_input.scenario)
                    ),
                )
                self.assertEqual(to_dict(result), before)
                self.assertEqual(RunSnapshot(snapshot.document_json), snapshot)
                self.assertEqual(len(snapshot.content_hash), 64)

    def test_invalid_snapshot_reports_validation_reason(self):
        harness = make_harness(ExperimentArm.API_ONLY, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        document = snapshot.to_dict()
        document["experiment_input"]["spec"]["configuration"]["arm"] = "invalid_arm"
        document["triage_result"]["experiment_run"]["arm"] = "invalid_arm"

        with self.assertRaisesRegex(
            RunFormatError,
            r"scenario-.*?/invalid_arm is invalid: .*not a valid ExperimentArm",
        ):
            RunSnapshot(json.dumps(document))

    def test_retains_failed_metrics_and_unknown_accounting(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        harness.model.responses["llm-decision-round-1"] = ModelError("private-error-payload")

        snapshot = capture_run(harness.experiment_input, harness.run())
        restored = RunSnapshot(snapshot.document_json)

        self.assertEqual(restored.summary.terminal_outcome, "failed")
        self.assertEqual(restored.summary.unknown_charge_count, 1)
        self.assertEqual(restored.summary.unknown_duration_count, 1)
        self.assertEqual(restored.summary.total_latency_ms, 80)
        self.assertEqual(restored.summary.total_known_cost_usd, "0.024")
        self.assertEqual(len(restored.to_dict()["triage_result"]["model_requests"]), 2)
        self.assertEqual(len(restored.to_dict()["triage_result"]["model_responses"]), 1)
        self.assertNotIn("private-error-payload", restored.document_json)
        aggregate = aggregate_metrics((restored.metrics,))
        self.assertEqual(aggregate.failed_run_count, 1)
        self.assertIsNone(aggregate.average_latency_ms)

    def test_preserves_mode_for_mock_replay_and_scripted_live_runs(self):
        for mode in RunMode:
            with self.subTest(mode=mode):
                harness = make_harness(ExperimentArm.API_LLM, make_scenario(), mode=mode)
                snapshot = capture_run(harness.experiment_input, harness.run())
                self.assertEqual(snapshot.summary.mode, mode)

    def test_excludes_raw_provider_bodies_and_environment_credentials(self):
        harness = make_harness(ExperimentArm.API_LLM_TYPESAFE, make_scenario())
        for client in (harness.model, harness.typesafe):
            for call_id, response in client.responses.items():
                client.responses[call_id] = replace(
                    response, raw_response={"authorization": "private-provider-payload"}
                )
        result = harness.run()
        with patch.dict("os.environ", {"GEMINI_API_KEY": "private-environment-key"}):
            snapshot = capture_run(harness.experiment_input, result)

        self.assertNotIn("raw_response", snapshot.document_json)
        self.assertNotIn("private-provider-payload", snapshot.document_json)
        self.assertNotIn("private-environment-key", snapshot.document_json)
        self.assertEqual(
            result.model_responses[0].raw_response["authorization"], "private-provider-payload"
        )
        recorded = snapshot.to_dict()["triage_result"]
        self.assertEqual(recorded["model_responses"][0]["usage"]["input_tokens"], 100)
        self.assertEqual(
            recorded["typesafe_responses"][0]["answers"]["review_disposition"]["choice"],
            "required",
        )

    def test_captures_decimal_labor_assumptions_without_private_indexes(self):
        harness = make_harness(ExperimentArm.API_ONLY, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        cost_model = snapshot.to_dict()["experiment_input"]["spec"]["analyst_cost_model"]

        self.assertNotIn("_rates_by_tier", cost_model)
        self.assertEqual(len(cost_model["rates"]), 3)
        self.assertIsInstance(cost_model["rates"][0]["annual_loaded_cost_usd"], str)
        self.assertIsInstance(cost_model["rates"][0]["annual_workable_hours"], str)

    def test_captures_resolved_sop_text_and_requirements(self):
        bundle = load_sop_bundle({
            "bundle_id": "sop-phishing",
            "version": "1",
            "root_document_id": "phishing",
            "documents": [{
                "document_id": "phishing", "version": "1", "title": "Phishing response",
                "content_markdown": "# Phishing response\n\nReview suspicious links.\n",
            }],
            "requirements": [],
        })
        scenario = replace(
            make_scenario(),
            sop_bundle_ref=ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash),
        )
        harness = make_harness(ExperimentArm.API_LLM, scenario)
        harness.experiment_input = replace(
            harness.experiment_input, sop_bundle=resolve_sop_bundle(bundle, {})
        )
        snapshot = capture_run(harness.experiment_input, harness.run())

        saved = snapshot.to_dict()["experiment_input"]
        self.assertEqual(
            saved["sop_bundle"]["bundle"]["documents"][0]["content_markdown"],
            bundle.documents[0].content_markdown,
        )
        self.assertEqual(
            saved["spec"]["scenario_ref"]["content_hash"], scenario_fingerprint(scenario)
        )

    def test_captures_action_audit_records_and_end_to_end_metrics(self):
        scenario = make_scenario()
        experiment_input = ExperimentInput(make_spec(scenario), scenario)
        triage = make_workflow_result()
        simulator = RecordingSimulator([
            SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
        ])
        action = ActionExecutionService().execute(
            make_spec_for_actions(AllowPolicy(), simulator), make_triage_input()
        )

        snapshot = capture_run(experiment_input, triage, action)

        self.assertEqual(snapshot.to_dict()["action_result"], to_dict(action))
        self.assertEqual(snapshot.summary.terminal_outcome, "completed")
        self.assertEqual(snapshot.metrics.total_latency_ms, 1105)
        self.assertEqual(snapshot.metrics.triage_latency_ms, 1095)
        self.assertEqual(snapshot.metrics.action_success_count, 1)
        self.assertEqual(snapshot.metrics.audit_event_count, 4)

    def test_rejects_mixed_inputs_and_results(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        result = harness.run()
        for changes in ({"run_id": "other-run"}, {"seed": 99}):
            with self.subTest(changes=changes):
                altered = replace(result, experiment_run=replace(result.experiment_run, **changes))
                with self.assertRaises(RunFormatError):
                    capture_run(harness.experiment_input, altered)

    def test_rejects_action_results_that_rewrite_triage(self):
        scenario = make_scenario()
        experiment_input = ExperimentInput(make_spec(scenario), scenario)
        triage = make_workflow_result()
        simulator = RecordingSimulator([
            SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)
        ])
        action = ActionExecutionService().execute(
            make_spec_for_actions(AllowPolicy(), simulator), make_triage_input()
        )
        altered = replace(
            action, experiment_run=replace(action.experiment_run, decisions=())
        )
        with self.assertRaisesRegex(RunFormatError, "changed the triage"):
            capture_run(experiment_input, triage, altered)

    def test_returned_documents_and_metrics_cannot_mutate_the_snapshot(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        original_hash = snapshot.content_hash
        document = snapshot.to_dict()
        document["triage_result"]["model_requests"][0]["input"]["case"]["case_id"] = "changed"

        self.assertEqual(snapshot.content_hash, original_hash)
        self.assertNotEqual(snapshot.to_dict(), document)
        self.assertIsNot(snapshot.metrics, snapshot.metrics)

    def test_canonical_json_has_stable_hashes(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        pretty = json.dumps(snapshot.to_dict(), indent=2, sort_keys=False)

        self.assertEqual(RunSnapshot(pretty), snapshot)
        self.assertEqual(RunSnapshot(pretty).content_hash, snapshot.content_hash)

    def test_rejects_unknown_versions_and_inconsistent_metrics(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        for version in (0, 3, True, "1"):
            with self.subTest(version=version):
                document = snapshot.to_dict()
                document["schema_version"] = version
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(document))
        for name, value in (("run_id", "other"), ("total_latency_ms", 999)):
            with self.subTest(metric=name):
                document = snapshot.to_dict()
                document["metrics"][name] = value
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(document))

    def test_rejects_raw_provider_response_fields(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        document = capture_run(harness.experiment_input, harness.run()).to_dict()
        document["triage_result"]["model_responses"][0]["raw_response"] = {}
        with self.assertRaisesRegex(RunFormatError, "raw provider"):
            RunSnapshot(json.dumps(document))

    def test_requires_source_records_and_reconciles_all_metrics(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        snapshot = capture_run(harness.experiment_input, harness.run())
        for section, field in (
            ("experiment_input", "scenario"), ("triage_result", "stage_spans"),
            ("triage_result", "model_requests"),
        ):
            with self.subTest(missing=field):
                document = snapshot.to_dict()
                del document[section][field]
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(document))
        for field, value in (
            ("enrichment_call_count", 50), ("review_request_count", 50),
            ("human_handling_ms", 500), ("scenario_family", "endpoint_malware"),
        ):
            with self.subTest(metric=field):
                document = snapshot.to_dict()
                document["metrics"][field] = value
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(document))

    def test_rejects_changed_scenario_contents(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        document = capture_run(harness.experiment_input, harness.run()).to_dict()
        document["experiment_input"]["scenario"]["case"]["case_id"] = "changed-case"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))

    def test_rejects_invalid_duplicate_and_nonfinite_json(self):
        for text in (
            "{", "[]", '{"schema_version":1,"schema_version":1}', '{"schema_version":NaN}'
        ):
            with self.subTest(text=text), self.assertRaises(RunFormatError):
                RunSnapshot(text)


if __name__ == "__main__":
    unittest.main()
