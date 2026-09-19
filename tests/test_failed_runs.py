"""Verify partial run records and accounting after decision-stage failures."""

import json
import unittest
from dataclasses import replace
from unittest.mock import patch

from fault_support import LLM_ARMS, TYPESAFE_ARMS, make_harness
from soc_demo.domain import ExperimentArm, RunMode, to_dict, to_json
from soc_demo.errors import WorkflowError
from soc_demo.experiment import DecisionResult
from soc_demo.failures import RunFailure
from soc_demo.metrics import aggregate_metrics, calculate_run_metrics, trace_from_triage
from soc_demo.models import ModelError, NormalizedJsonOutput, ToolCall
from soc_demo.typesafe import ChoiceAnswer, TypeSafeError
from test_workflow import make_scenario


class FailedRunTest(unittest.TestCase):
    def assert_stopped(self, harness, result):
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.experiment_run.terminal_outcome, "failed")
        self.assertEqual(result.experiment_run.decisions, ())
        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(result.experiment_run.action_attempts, ())
        self.assertEqual(result.experiment_run.review_requests, ())
        self.assertEqual(result.review_bindings, ())
        self.assertEqual(result.cost.analyst_cost_usd, "0")
        self.assertEqual(harness.analyst.calls, [])
        self.assertIn(result.failure.stage_id, {span.stage_id for span in result.stage_spans})

    def test_failed_model_call_retains_completed_calls_and_known_costs(self):
        for arm in LLM_ARMS:
            cases = [("api-llm-decision", "0.01", "0", 75, 0, 1)]
            if arm is ExperimentArm.API_LLM_TYPESAFE:
                cases = [("api-llm-decision", "0.01", "0", 78, 0, 1)]
            if arm is ExperimentArm.LLM_ONLY:
                cases = [
                    ("llm-decision", "0", "0", 0, 0, 0),
                    ("llm-decision-round-1", "0.01", "0.014", 80, 1, 1),
                ]
            for call_id, enrichment_cost, model_cost, duration, responses, enrichments in cases:
                with self.subTest(arm=arm, call_id=call_id):
                    harness = make_harness(arm, make_scenario())
                    harness.model.responses[call_id] = ModelError("private-error-payload")

                    result = harness.run()

                    self.assert_stopped(harness, result)
                    self.assertEqual(result.failure.code, "provider_error")
                    self.assertEqual(result.failure.exception_type, "ModelError")
                    self.assertFalse(result.failure.duration_known)
                    self.assertEqual(result.cost.enrichment_cost_usd, enrichment_cost)
                    self.assertEqual(result.cost.llm_cost_usd, model_cost)
                    self.assertEqual(result.cost.unknown_charge_count, 1)
                    self.assertEqual(result.stage_spans[-1].end_offset_ms, duration)
                    self.assertEqual(len(result.model_requests), responses + 1)
                    self.assertEqual(len(result.model_responses), responses)
                    self.assertEqual(len(result.experiment_run.enrichment_attempts), enrichments)
                    self.assertEqual(
                        len(result.typesafe_requests),
                        int(arm is ExperimentArm.API_LLM_TYPESAFE),
                    )
                    self.assertEqual(
                        len(result.typesafe_responses),
                        int(arm is ExperimentArm.API_LLM_TYPESAFE),
                    )
                    self.assertNotIn("private-error-payload", to_json(result))
                    metrics = calculate_run_metrics(trace_from_triage(result))
                    self.assertEqual(metrics.unknown_duration_count, 1)
                    self.assertEqual(metrics.total_latency_ms, duration)

    def test_failed_typesafe_call_retains_other_executor_costs(self):
        for arm in TYPESAFE_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                call_id = next(iter(harness.typesafe.responses))
                harness.typesafe.responses[call_id] = TypeSafeError("private-error-payload")

                result = harness.run()

                self.assert_stopped(harness, result)
                combined = arm is ExperimentArm.API_LLM_TYPESAFE
                self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
                self.assertEqual(result.cost.llm_cost_usd, "0.14" if combined else "0")
                self.assertEqual(result.cost.typesafe_cost_usd, "0")
                self.assertEqual(result.cost.unknown_charge_count, 1)
                self.assertEqual(result.stage_spans[-1].end_offset_ms, 85 if combined else 75)
                self.assertEqual(len(result.model_responses), int(combined))
                self.assertEqual(len(result.typesafe_requests), 1)
                self.assertEqual(result.typesafe_responses, ())
                self.assertEqual(harness.policy.calls, [])
                self.assertFalse(result.failure.duration_known)
                self.assertNotIn("private-error-payload", to_json(result))
                if combined:
                    self.assertEqual(len(result.model_responses), 1)
                    self.assertEqual(result.typesafe_requests[0].state["decision_contract"]
                                     ["questions"][0]["question_id"], "review_disposition")

    def test_invalid_decisions_retain_usage_and_timing(self):
        for arm in LLM_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                llm_only = arm is ExperimentArm.LLM_ONLY
                call_id = "llm-decision-round-1" if llm_only else "api-llm-decision"
                response = harness.model.responses[call_id]
                output = dict(response.normalized_output.value)
                output["evidence_refs"] = [{"source_type": "enrichment", "reference_id": "absent"}]
                harness.model.responses[call_id] = replace(
                    response, normalized_output=NormalizedJsonOutput(output, json.dumps(output))
                )

                result = harness.run()

                self.assert_stopped(harness, result)
                self.assertEqual(result.failure.code, "invalid_decision")
                self.assertTrue(result.failure.duration_known)
                self.assertEqual(result.cost.llm_cost_usd, "0.154" if llm_only else "0.14")
                self.assertEqual(result.cost.unknown_charge_count, 0)
                self.assertEqual(result.stage_spans[-1].end_offset_ms, 90 if llm_only else 85)
                self.assertEqual(result.model_responses[-1], harness.model.responses[call_id])

    def test_invalid_typesafe_answers_retain_usage_and_timing(self):
        for arm in TYPESAFE_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                call_id = next(iter(harness.typesafe.responses))
                harness.typesafe.responses[call_id] = replace(
                    harness.typesafe.responses[call_id],
                    answers={"review_disposition": ChoiceAnswer(
                        "required", {"required": 1.0}, 1.0,
                    )},
                )

                result = harness.run()

                self.assert_stopped(harness, result)
                self.assertEqual(result.failure.code, "invalid_response")
                self.assertTrue(result.failure.duration_known)
                self.assertEqual(result.cost.typesafe_cost_usd, "0.07")
                self.assertEqual(result.cost.unknown_charge_count, 0)
                typesafe_span = next(
                    span for span in result.stage_spans if span.kind == "typesafe_call"
                )
                self.assertEqual(typesafe_span.duration_ms, 3)
                self.assertEqual(result.typesafe_responses[0], harness.typesafe.responses[call_id])

    def test_unrelated_model_response_is_not_charged(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        harness.model.responses["llm-decision-round-1"] = harness.model.responses["llm-decision"]

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "invalid_response")
        self.assertFalse(result.failure.duration_known)
        self.assertEqual(result.cost.llm_cost_usd, "0.014")
        self.assertEqual(result.cost.unknown_charge_count, 1)
        self.assertEqual(len(result.model_responses), 2)
        self.assertEqual(result.stage_spans[-1].duration_ms, 0)

    def test_untyped_response_is_recorded_without_unsafe_payload(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        harness.model.responses["api-llm-decision"] = {"unexpected": "private-error-payload"}

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "invalid_response")
        self.assertEqual(result.model_responses, ())
        self.assertEqual(result.cost.unknown_charge_count, 1)
        self.assertNotIn("private-error-payload", to_json(result))

    def test_live_failure_measures_elapsed_call_time_without_live_provider(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario(), mode=RunMode.LIVE)
        harness.model.responses["api-llm-decision"] = TimeoutError("private-error-payload")

        with patch("soc_demo.provider_calls.time.monotonic", side_effect=(10.0, 10.125)):
            result = harness.run()

        self.assert_stopped(harness, result)
        self.assertTrue(result.failure.duration_known)
        failed_span = next(
            span for span in result.stage_spans if span.stage_id == result.failure.stage_id
        )
        self.assertEqual(failed_span.duration_ms, 125)
        self.assertEqual(result.cost.unknown_charge_count, 1)
        metrics = calculate_run_metrics(trace_from_triage(result))
        self.assertEqual(metrics.total_latency_ms, 200)
        self.assertEqual(metrics.unknown_duration_count, 0)
        aggregate = aggregate_metrics((metrics,))
        self.assertEqual(aggregate.latency_sample_count, 1)
        self.assertEqual(aggregate.failed_run_count, 1)

    def test_mock_and_replay_failures_are_reproducible(self):
        for mode in (RunMode.MOCK, RunMode.REPLAY):
            with self.subTest(mode=mode):
                harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario(), mode=mode)
                harness.model.responses["llm-decision-round-1"] = TimeoutError("timeout")

                with patch("soc_demo.provider_calls.time.monotonic", side_effect=range(8)):
                    first = harness.run()
                    second = harness.run()

                self.assertEqual(first, second)
                self.assertFalse(first.failure.duration_known)

    def test_invalid_tool_after_successful_tool_retains_completed_enrichment(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        response = harness.model.responses["llm-decision"]
        harness.model.responses[response.call_id] = replace(
            response,
            tool_calls=response.tool_calls + (ToolCall("bad-tool", "undefined_tool", {}),),
        )

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "tool_error")
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.llm_cost_usd, "0.014")
        self.assertEqual(result.cost.unknown_charge_count, 0)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(len(result.model_requests), 1)
        self.assertEqual(result.stage_spans[-1].end_offset_ms, 80)

    def test_policy_failure_retains_all_provider_costs(self):
        for arm in TYPESAFE_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                with patch.object(harness.policy, "evaluate", side_effect=WorkflowError("invalid")):
                    result = harness.run()

                self.assert_stopped(harness, result)
                self.assertEqual(result.failure.code, "policy_error")
                self.assertTrue(result.failure.duration_known)
                self.assertEqual(result.cost.typesafe_cost_usd, "0.07")
                self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
                self.assertEqual(result.cost.unknown_charge_count, 0)
                self.assertEqual(len(result.typesafe_responses), 1)

    def test_programming_errors_are_not_converted_to_failed_runs(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        harness.model.responses["api-llm-decision"] = RuntimeError("programming error")

        with self.assertRaisesRegex(RuntimeError, "programming error"):
            harness.run()

    def test_routed_model_review_is_rejected_by_shared_workflow(self):
        for arm in (ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE):
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                response = harness.model.responses["api-llm-decision"]
                output = dict(response.normalized_output.value)
                output["reviews"] = [to_dict(replace(
                    harness.policy.result.review_specs[0], proposal_ids=(),
                ))]
                harness.model.responses["api-llm-decision"] = replace(
                    response,
                    normalized_output=NormalizedJsonOutput(output, json.dumps(output)),
                )

                result = harness.run()

                self.assert_stopped(harness, result)
                self.assertEqual(result.failure.code, "assessment_output_contains_actions")
                self.assertEqual(result.cost.llm_cost_usd, "0.14")
                self.assertEqual(
                    len(harness.typesafe.calls), int(arm is ExperimentArm.API_LLM_TYPESAFE),
                )

    def test_reused_tool_call_ids_fail_without_repeating_enrichment(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        response = harness.model.responses["llm-decision"]
        harness.model.responses["llm-decision-round-1"] = replace(
            response, call_id="llm-decision-round-1", response_id="repeated-tool"
        )

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.cost.llm_cost_usd, "0.028")
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.unknown_charge_count, 0)

    def test_reused_response_ids_do_not_discard_later_failure_records(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        response = harness.model.responses["llm-decision"]
        harness.model.responses["llm-decision-round-1"] = replace(
            response,
            call_id="llm-decision-round-1",
            tool_calls=(replace(response.tool_calls[0], call_id="second-lookup"),),
        )
        harness.model.responses["llm-decision-round-2"] = ModelError("timeout")

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "provider_error")
        self.assertEqual(len(result.model_responses), 2)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 2)
        self.assertEqual(result.cost.llm_cost_usd, "0.028")
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.unknown_charge_count, 1)

    def test_tool_round_limit_retains_charges_for_the_rejected_round(self):
        harness = make_harness(ExperimentArm.LLM_ONLY, make_scenario())
        harness.component.max_tool_rounds = 1
        response = harness.model.responses["llm-decision"]
        harness.model.responses["llm-decision-round-1"] = replace(
            response,
            call_id="llm-decision-round-1",
            response_id="exceeded-limit",
            tool_calls=(replace(response.tool_calls[0], call_id="second-lookup"),),
        )

        result = harness.run()

        self.assert_stopped(harness, result)
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(result.cost.llm_cost_usd, "0.028")
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.stage_spans[-1].end_offset_ms, 85)

    def test_failed_decision_cannot_dispatch_actions_or_reviews(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        successful = harness.component.decide(harness.experiment_input)
        failure = RunFailure(successful.stage_spans[-1].stage_id, "invalid_decision", "ModelError")

        with self.assertRaisesRegex(WorkflowError, "must not dispatch"):
            replace(successful, failure=failure)
        with self.assertRaisesRegex(WorkflowError, "recorded stage"):
            DecisionResult(decision=None, failure=failure)


if __name__ == "__main__":
    unittest.main()
