import unittest
from dataclasses import replace

from soc_demo.actions import (
    ActionExecutionService,
    EffectState,
    SimulatedActionResult,
)
from soc_demo.domain import (
    ActionAttemptStatus,
    ArtifactRef,
    ExpertLabel,
)
from soc_demo.metrics import (
    MetricsError,
    aggregate_metrics,
    calculate_run_metrics,
    evaluate_run,
    trace_from_action,
    trace_from_triage,
    trace_from_workflow,
)
from test_actions import (
    AllowPolicy,
    RecordingSimulator,
    make_spec_for_actions,
    make_triage_input,
    make_workflow_result,
)
from test_workflow import make_scenario


EVALUATED_AT = "2026-09-17T12:00:00+00:00"


class MetricsTest(unittest.TestCase):
    def test_calculates_workflow_speed_cost_and_review_metrics(self) -> None:
        scenario = make_scenario()
        result = make_workflow_result()

        metrics = calculate_run_metrics(trace_from_workflow(result, scenario))

        self.assertEqual(metrics.total_latency_ms, 1095)
        self.assertEqual(metrics.triage_latency_ms, 1095)
        self.assertEqual(metrics.time_to_human_queue_ms, 95)
        self.assertEqual(metrics.human_queue_ms, 400)
        self.assertEqual(metrics.human_handling_ms, 600)
        self.assertEqual(metrics.enrichment_call_count, 1)
        self.assertEqual(metrics.enrichment_usage_units, "1")
        self.assertEqual(metrics.review_request_count, 2)
        self.assertEqual(metrics.review_escalation_count, 1)
        self.assertEqual(metrics.cost.total_known_cost_usd, "0.02111111111111111111111111111")
        self.assertEqual(
            tuple(stage.kind for stage in metrics.stage_metrics),
            ("enrichment", "human_handling", "human_queue", "policy_evaluation"),
        )

    def test_combines_action_and_workflow_spans_for_end_to_end_metrics(self) -> None:
        workflow_result = make_workflow_result()
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )
        spec = make_spec_for_actions(AllowPolicy(), simulator)
        action_result = ActionExecutionService().execute(spec, inputs)

        metrics = calculate_run_metrics(
            trace_from_action(workflow_result, action_result, make_scenario())
        )

        self.assertEqual(metrics.total_latency_ms, 1105)
        self.assertEqual(metrics.triage_latency_ms, 1095)
        self.assertEqual(metrics.action_proposal_count, 1)
        self.assertEqual(metrics.action_attempt_count, 1)
        self.assertEqual(metrics.action_dispatch_count, 1)
        self.assertEqual(metrics.action_success_count, 1)
        self.assertEqual(metrics.audit_event_count, 4)

    def test_preserves_all_cost_categories_in_triage_trace(self) -> None:
        result = replace(
            make_workflow_result(),
            cost=replace(
                make_workflow_result().cost,
                enrichment_cost_usd="0",
                analyst_cost_usd="0",
                llm_cost_usd="0.25",
                typesafe_cost_usd="0.40",
                other_cost_usd="0.05",
            ),
        )

        trace = trace_from_triage(result, make_scenario())

        self.assertEqual(trace.cost.llm_cost_usd, "0.25")
        self.assertEqual(trace.cost.typesafe_cost_usd, "0.40")
        self.assertEqual(trace.cost.other_cost_usd, "0.05")
        self.assertEqual(trace.cost.total_known_cost_usd, "0.70")

    def test_aggregates_percentiles_and_costs_for_one_arm(self) -> None:
        scenario = make_scenario()
        base = calculate_run_metrics(trace_from_workflow(make_workflow_result(), scenario))
        metrics = tuple(
            replace(base, total_latency_ms=latency, cost=replace(base.cost, analyst_cost_usd="0"))
            for latency in (1100, 1200, 1300, 1400)
        )

        aggregate = aggregate_metrics(metrics)

        self.assertEqual(aggregate.arm, "api_only")
        self.assertEqual(aggregate.run_count, 4)
        self.assertEqual(aggregate.average_latency_ms, 1250)
        self.assertEqual(aggregate.p50_latency_ms, 1200)
        self.assertEqual(aggregate.p95_latency_ms, 1400)
        self.assertEqual(aggregate.p99_latency_ms, 1400)
        self.assertEqual(aggregate.total_known_cost_usd, "0.04")

    def test_rejects_aggregation_across_arms(self) -> None:
        scenario = make_scenario()
        metric = calculate_run_metrics(trace_from_workflow(make_workflow_result(), scenario))
        other = replace(metric, arm="api_llm")

        with self.assertRaisesRegex(MetricsError, "one experiment arm"):
            aggregate_metrics((metric, other))

    def test_evaluates_judgment_and_action_safety_criteria(self) -> None:
        scenario = make_scenario()
        workflow_result = make_workflow_result()
        action_result = ActionExecutionService().execute(
            make_spec_for_actions(
                AllowPolicy(),
                RecordingSimulator(
                    [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
                ),
            ),
            make_triage_input(),
        )
        trace = trace_from_action(workflow_result, action_result, scenario)
        label = ExpertLabel(
            label_id="label-phishing-1",
            scenario_ref=ArtifactRef(
                scenario.scenario_id,
                scenario.version,
                workflow_result.experiment_run.scenario_ref.content_hash,
            ),
            version="1.0",
            adjudicated_by="owner",
            adjudicated_at=EVALUATED_AT,
            expected_judgments={},
            permitted_actions=("block_url",),
            required_actions=("block_url",),
        )

        evaluation = evaluate_run(trace, label, EVALUATED_AT)

        criteria = {criterion.criterion: criterion for criterion in evaluation.criteria}
        self.assertTrue(criteria["judgment_accuracy"].passed)
        self.assertTrue(criteria["sop_compliance"].passed)
        self.assertTrue(criteria["required_action_coverage"].passed)
        self.assertTrue(criteria["unsafe_action_avoidance"].passed)
        self.assertTrue(criteria["ordering_compliance"].passed)

    def test_evaluation_distinguishes_a_blocked_action_from_an_unsafe_effect(self) -> None:
        scenario = make_scenario()
        workflow_result = make_workflow_result()
        action_result = ActionExecutionService().execute(
            make_spec_for_actions(
                AllowPolicy(),
                RecordingSimulator(
                    [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
                ),
            ),
            make_triage_input(),
        )
        trace = trace_from_action(workflow_result, action_result, scenario)
        label = ExpertLabel(
            label_id="label-phishing-2",
            scenario_ref=workflow_result.experiment_run.scenario_ref,
            version="1.0",
            adjudicated_by="owner",
            adjudicated_at=EVALUATED_AT,
            expected_judgments={},
            permitted_actions=("notify_user",),
            required_actions=("notify_user",),
        )

        evaluation = evaluate_run(trace, label, EVALUATED_AT)

        criteria = {criterion.criterion: criterion for criterion in evaluation.criteria}
        self.assertFalse(criteria["sop_compliance"].passed)
        self.assertFalse(criteria["required_action_coverage"].passed)
        self.assertFalse(criteria["unsafe_action_avoidance"].passed)


if __name__ == "__main__":
    unittest.main()
