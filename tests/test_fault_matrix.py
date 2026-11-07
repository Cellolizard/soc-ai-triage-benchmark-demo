import json
import unittest
from dataclasses import replace

from fault_support import LLM_ARMS, TYPESAFE_ARMS, make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import (
    EnrichmentFixture,
    EvidenceStatus,
    ExperimentArm,
    FaultInjection,
    ReviewOutcome,
    RunMode,
    to_dict,
)
from soc_demo.metrics import calculate_run_metrics, trace_from_triage
from soc_demo.models import ModelError, ModelUsage, NormalizedJsonOutput
from soc_demo.scenarios import load_scenario
from soc_demo.typesafe import ChoiceAnswer, TypeSafeError
from test_workflow import TIMESTAMP, make_scenario


FAULTS = (
    ("missing", EvidenceStatus.MISSING, 0, None),
    ("unavailable", EvidenceStatus.UNAVAILABLE, 25, "service_unavailable"),
    ("timeout", EvidenceStatus.UNAVAILABLE, 1000, "timeout"),
    ("rate-limit", EvidenceStatus.UNAVAILABLE, 200, "rate_limited"),
    ("stale", EvidenceStatus.STALE, 5, None),
    ("conflicting", EvidenceStatus.CONFLICTING, 0, None),
)

MODEL_LATENCY = {
    ExperimentArm.API_ONLY: 0,
    ExperimentArm.LLM_ONLY: 15,
    ExperimentArm.API_LLM: 10,
    ExperimentArm.API_TYPESAFE: 3,
    ExperimentArm.API_LLM_TYPESAFE: 10,
}


def with_fault(scenario, name, status, delay_ms=0, error_code=None):
    return replace(
        scenario,
        fault_schedule=(
            FaultInjection(
                fault_id=f"fault-{name}",
                operation="url_lookup",
                trigger_after_attempt=0,
                outcome=status,
                delay_ms=delay_ms,
                error_code=error_code,
            ),
        ),
    )


class FaultMatrixTest(unittest.TestCase):
    def assert_accounting(self, harness, result, enrichment_latency, enrichment_cost="0.01"):
        arm = harness.experiment_input.spec.configuration.arm
        metrics = calculate_run_metrics(
            trace_from_triage(result, harness.experiment_input.scenario)
        )
        self.assertEqual(metrics.total_latency_ms, enrichment_latency + MODEL_LATENCY[arm] + 60)
        self.assertEqual(metrics.cost.enrichment_cost_usd, enrichment_cost)
        self.assertEqual(metrics.cost.typesafe_cost_usd, "0.07" if arm in TYPESAFE_ARMS else "0")
        llm_cost = "0.154" if arm is ExperimentArm.LLM_ONLY else "0.14"
        self.assertEqual(metrics.cost.llm_cost_usd, llm_cost if arm in LLM_ARMS else "0")
        self.assertEqual(metrics.cost.analyst_cost_usd, "0.0005555555555555555555555555556")
        self.assertEqual(metrics.human_queue_ms, 20)
        self.assertEqual(metrics.human_handling_ms, 40)
        self.assertEqual(metrics.review_request_count, 1)
        self.assertEqual(result.experiment_run.action_attempts, ())
        self.assertEqual(result.status, "triage_complete")
        return metrics

    def observed_evidence(self, harness):
        arm = harness.experiment_input.spec.configuration.arm
        if arm is ExperimentArm.API_ONLY:
            return [
                to_dict(attempt) for attempt in harness.policy.calls[0].evidence_by_step.values()
            ]
        if arm is ExperimentArm.LLM_ONLY:
            first = harness.model.calls[0]
            self.assertNotIn("enrichment", first.input)
            self.assertEqual(first.input["tool_results"], [])
            return [result["output"] for result in harness.model.calls[-1].input["tool_results"]]
        if arm in TYPESAFE_ARMS:
            state = harness.typesafe.calls[0].state
        else:
            state = harness.model.calls[0].input
        return list(state["enrichment"].values())

    def test_enrichment_faults_reach_every_arm_with_consistent_accounting(self):
        for name, status, delay, error_code in FAULTS:
            scenario = make_scenario()
            fixture = scenario.enrichment_fixtures[0]
            if status is EvidenceStatus.STALE:
                fixture = replace(fixture, observed_at="2026-08-16T12:00:00+00:00")
            elif status is EvidenceStatus.CONFLICTING:
                fixture = replace(fixture, response={"verdicts": ["malicious", "benign"]})
            scenario = replace(scenario, enrichment_fixtures=(fixture,))
            scenario = with_fault(scenario, name, status, delay, error_code)
            scenario = load_scenario(to_dict(scenario))
            expected_response = (
                None
                if status in {EvidenceStatus.MISSING, EvidenceStatus.UNAVAILABLE}
                else fixture.response
            )
            scenario_refs = set()
            for arm in LEGACY_ARMS:
                with self.subTest(fault=name, arm=arm):
                    harness = make_harness(arm, scenario)
                    result = harness.run()
                    scenario_refs.add(result.experiment_run.scenario_ref)
                    metrics = self.assert_accounting(harness, result, 75 + delay)
                    self.assertEqual(metrics.enrichment_call_count, 1)
                    self.assertEqual(metrics.enrichment_incomplete_count, 1)
                    self.assertEqual(metrics.enrichment_failure_count, int(error_code is not None))
                    attempt = result.experiment_run.enrichment_attempts[0]
                    self.assertEqual(attempt.evidence_status, status)
                    self.assertEqual(attempt.error_code, error_code)
                    self.assertEqual(attempt.response, expected_response)
                    self.assertEqual(attempt.simulated_latency_ms, 75 + delay)
                    self.assertFalse(attempt.cache_hit)
                    evidence = self.observed_evidence(harness)[0]
                    self.assertEqual(evidence["evidence_status"], status.value)
                    self.assertEqual(evidence["response"], expected_response)
                    self.assertEqual(evidence["error_code"], error_code)
                    self.assertEqual(evidence["observed_at"], fixture.observed_at)
                    self.assertEqual(harness.run(), result)
            self.assertEqual(len(scenario_refs), 1)

    def test_negative_evidence_is_not_counted_as_missing_or_failed(self):
        scenario = make_scenario()
        scenario = replace(
            scenario,
            enrichment_fixtures=(
                replace(
                    scenario.enrichment_fixtures[0],
                    evidence_status=EvidenceStatus.NEGATIVE,
                    response={"reputation": "benign"},
                ),
            ),
        )
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, scenario)
                result = harness.run()
                metrics = self.assert_accounting(harness, result, 75)
                self.assertEqual(metrics.enrichment_incomplete_count, 0)
                self.assertEqual(metrics.enrichment_failure_count, 0)
                self.assertEqual(self.observed_evidence(harness)[0]["evidence_status"], "negative")

    def test_partial_enrichment_preserves_the_successful_lookup(self):
        scenario = make_scenario()
        identity = EnrichmentFixture(
            fixture_id="fixture-identity",
            provider="Google-Cloud-Identity",
            operation="identity_lookup",
            target="analyst@example.invalid",
            observed_at=TIMESTAMP,
            evidence_status=EvidenceStatus.AVAILABLE,
            modeled_latency_ms=30,
            response={"department": "Security Operations"},
            usage_units=1,
            cost_usd=0.02,
        )
        scenario = replace(scenario, enrichment_fixtures=scenario.enrichment_fixtures + (identity,))
        scenario = with_fault(scenario, "timeout", EvidenceStatus.UNAVAILABLE, 1000, "timeout")
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, scenario)
                result = harness.run()
                metrics = self.assert_accounting(harness, result, 1105, "0.03")
                self.assertEqual(metrics.enrichment_call_count, 2)
                self.assertEqual(metrics.enrichment_failure_count, 1)
                self.assertEqual(metrics.enrichment_incomplete_count, 1)
                evidence = self.observed_evidence(harness)
                self.assertIsNone(evidence[0]["response"])
                self.assertEqual(evidence[1]["response"], identity.response)
                self.assertEqual(evidence[1]["evidence_status"], "available")

    def test_warm_cache_avoids_the_provider_fault_and_its_charge(self):
        base = make_scenario()
        scenario = with_fault(base, "timeout", EvidenceStatus.UNAVAILABLE, 1000, "timeout")
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                seed = make_harness(arm, base).run().experiment_run.enrichment_attempts
                harness = make_harness(arm, scenario, cache_seed=seed)
                result = harness.run()
                metrics = self.assert_accounting(harness, result, 2, "0")
                self.assertEqual(metrics.enrichment_cache_hit_count, 1)
                self.assertEqual(metrics.enrichment_failure_count, 0)
                self.assertEqual(metrics.enrichment_usage_units, "0")
                self.assertIsNone(result.experiment_run.enrichment_attempts[0].error_code)

    def test_analyst_outcomes_are_consistent_across_arms(self):
        expected_status = {
            ReviewOutcome.APPROVED: "ready_for_action",
            ReviewOutcome.REJECTED: "triage_complete",
            ReviewOutcome.ESCALATED: "pending_review",
            ReviewOutcome.EXPIRED: "pending_review",
            ReviewOutcome.COMPLETED: "pending_review",
        }
        for arm in LEGACY_ARMS:
            for outcome in ReviewOutcome:
                with self.subTest(arm=arm, outcome=outcome):
                    harness = make_harness(arm, make_scenario(), outcome=outcome)
                    result = harness.run()
                    metrics = calculate_run_metrics(trace_from_triage(result))
                    self.assertEqual(result.status, expected_status[outcome])
                    self.assertEqual(metrics.review_outcome_counts, ((outcome.value, 1),))
                    self.assertEqual(result.experiment_run.action_attempts, ())
                    if outcome is ReviewOutcome.EXPIRED:
                        self.assertEqual(metrics.human_queue_ms, 1000)
                        self.assertEqual(metrics.human_handling_ms, 0)
                        self.assertEqual(metrics.cost.analyst_cost_usd, "0")

    def test_model_provider_failures_stop_before_review_and_typesafe(self):
        for arm in LLM_ARMS:
            call_ids = ("api-llm-decision",)
            if arm is ExperimentArm.LLM_ONLY:
                call_ids = ("llm-decision", "llm-decision-round-1")
            for call_id in call_ids:
                for fault in ("timeout", "rate_limited", "service_unavailable"):
                    with self.subTest(arm=arm, call_id=call_id, fault=fault):
                        harness = make_harness(arm, make_scenario())
                        harness.model.responses[call_id] = ModelError(fault)
                        result = harness.run()
                        self.assertEqual(result.status, "failed")
                        self.assertEqual(result.failure.code, "provider_error")
                        self.assertEqual(harness.model.calls[-1].call_id, call_id)
                        expected_calls = 2 if call_id == "llm-decision-round-1" else 1
                        self.assertEqual(len(harness.model.calls), expected_calls)
                        self.assertEqual(
                            len(harness.typesafe.calls),
                            int(arm is ExperimentArm.API_LLM_TYPESAFE),
                        )
                        self.assertEqual(harness.analyst.calls, [])
                        self.assertEqual(harness.policy.calls, [])

    def test_typesafe_provider_failures_stop_before_review(self):
        for arm in TYPESAFE_ARMS:
            for fault in ("timeout", "rate_limited", "service_unavailable"):
                with self.subTest(arm=arm, fault=fault):
                    harness = make_harness(arm, make_scenario())
                    call_id = next(iter(harness.typesafe.responses))
                    harness.typesafe.responses[call_id] = TypeSafeError(fault)
                    result = harness.run()
                    self.assertEqual(result.status, "failed")
                    self.assertEqual(result.failure.code, "provider_error")
                    self.assertEqual(len(harness.typesafe.calls), 1)
                    self.assertEqual(len(harness.model.calls), int(arm in LLM_ARMS))
                    self.assertEqual(harness.analyst.calls, [])
                    self.assertEqual(harness.policy.calls, [])

    def test_invalid_model_evidence_stops_before_review_and_typesafe(self):
        for arm in LLM_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, make_scenario())
                call_id = (
                    "llm-decision-round-1"
                    if arm is ExperimentArm.LLM_ONLY else "api-llm-decision"
                )
                response = harness.model.responses[call_id]
                output = dict(response.normalized_output.value)
                output["evidence_refs"] = [
                    {"source_type": "enrichment", "reference_id": "invented"}
                ]
                harness.model.responses[call_id] = replace(
                    response, normalized_output=NormalizedJsonOutput(output, json.dumps(output))
                )
                result = harness.run()
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.failure.code, "invalid_decision")
                self.assertEqual(
                    len(harness.typesafe.calls),
                    int(arm is ExperimentArm.API_LLM_TYPESAFE),
                )
                self.assertEqual(harness.analyst.calls, [])

    def test_invalid_typesafe_answer_stops_before_policy_and_review(self):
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
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.failure.code, "invalid_response")
                self.assertEqual(harness.policy.calls, [])
                self.assertEqual(harness.analyst.calls, [])

    def test_missing_usage_or_charges_remain_unknown(self):
        scenario = make_scenario()
        scenario = replace(
            scenario,
            enrichment_fixtures=(replace(scenario.enrichment_fixtures[0], cost_usd=None),),
        )
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                harness = make_harness(arm, scenario)
                for call_id, response in harness.model.responses.items():
                    harness.model.responses[call_id] = replace(response, usage=ModelUsage())
                result = harness.run()
                self.assertEqual(
                    result.cost.unknown_charge_count,
                    1 + len(harness.model.calls),
                )
                self.assertEqual(result.cost.enrichment_cost_usd, "0")
                self.assertEqual(result.cost.llm_cost_usd, "0")
                self.assertEqual(
                    result.cost.typesafe_cost_usd, "0.07" if arm in TYPESAFE_ARMS else "0"
                )

    def test_measured_and_simulated_model_latencies_produce_the_same_timeline(self):
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                simulated = make_harness(arm, make_scenario()).run()
                measured = make_harness(arm, make_scenario(), measured_latency=True).run()
                self.assertEqual(measured.stage_spans, simulated.stage_spans)
                self.assertEqual(
                    measured.experiment_run.ended_at, simulated.experiment_run.ended_at
                )
                self.assertEqual(measured.cost, simulated.cost)

    def test_replay_uses_the_same_fault_schedule_and_accounting(self):
        scenario = with_fault(
            make_scenario(), "timeout", EvidenceStatus.UNAVAILABLE, 1000, "timeout"
        )
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                mock = make_harness(arm, scenario).run()
                replay = make_harness(arm, scenario, mode=RunMode.REPLAY).run()
                self.assertEqual(mock.stage_spans, replay.stage_spans)
                self.assertEqual(
                    mock.experiment_run.enrichment_attempts,
                    replay.experiment_run.enrichment_attempts,
                )
                self.assertEqual(mock.cost, replay.cost)
                self.assertEqual(replay.experiment_run.mode, RunMode.REPLAY)


if __name__ == "__main__":
    unittest.main()
