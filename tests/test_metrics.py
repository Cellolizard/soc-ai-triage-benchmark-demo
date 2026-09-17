import json
import unittest
from dataclasses import replace

from soc_demo.actions import (
    ActionExecutionService,
    EffectState,
    SimulatedActionResult,
    execution_input_from_triage,
)
from soc_demo.domain import (
    ActionAttemptStatus,
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    ExpertLabel,
    GroundTruthAction,
    GroundTruthApproval,
    GroundTruthJudgment,
    Judgment,
    ReviewOutcome,
    ScenarioGroundTruth,
    to_json,
)
from soc_demo.failures import RunFailure
from soc_demo.metric_records import RunTrace, StageMetrics
from soc_demo.trace import StageSpan
from soc_demo.metrics import (
    MetricsError,
    aggregate_metrics,
    calculate_run_metrics,
    evaluate_ground_truth,
    evaluate_run,
    trace_from_action,
    trace_from_triage,
    trace_from_workflow,
)
from soc_demo.workflow import run_api_only
from test_actions import (
    AllowPolicy,
    RecordingSimulator,
    make_spec_for_actions,
    make_triage_input,
    make_workflow_result,
)
from test_workflow import (
    MaliciousUrlPolicy,
    ScriptedAnalyst,
    ScriptedResolution,
    make_scenario,
    make_spec,
)


EVALUATED_AT = "2026-09-17T12:00:00+00:00"


def make_ground_truth() -> ScenarioGroundTruth:
    action = GroundTruthAction(
        action_id="gt-block-url",
        action_name="block_url",
        target="https://example.invalid/login",
        risk=ActionRisk.HIGH,
        requires_approval=True,
        rationale="Block the confirmed malicious URL after analyst approval.",
    )
    return ScenarioGroundTruth(
        label_id="ground-truth-phishing-1",
        version="1.0",
        adjudicated_by="owner",
        adjudicated_at=EVALUATED_AT,
        judgments=(
            GroundTruthJudgment(
                question_id="is_malicious",
                accepted_values=("malicious",),
                rationale="The enrichment fixture is malicious.",
            ),
        ),
        permitted_actions=(action,),
        required_actions=(action,),
        approvals=(
            GroundTruthApproval(
                approval_id="approval-block-url",
                action_id=action.action_id,
                authority_route="tier_2",
                minimum_tier=AnalystTier.TIER_2,
                rationale="A Tier 2 review is required.",
            ),
        ),
    )


def add_malicious_judgment(result):
    decision = replace(
        result.experiment_run.decisions[0],
        judgments=(
            Judgment(
                judgment_id="ground-truth-test-judgment",
                question_id="is_malicious",
                value="malicious",
                component="test",
                created_at=result.experiment_run.started_at,
            ),
        ),
    )
    return replace(
        result,
        experiment_run=replace(result.experiment_run, decisions=(decision,)),
    )


class MetricsTest(unittest.TestCase):
    def failed_trace(self, duration_known: bool = False) -> RunTrace:
        result = make_workflow_result()
        return RunTrace(
            experiment_run=replace(
                result.experiment_run,
                terminal_outcome="failed",
                action_proposals=(),
                decisions=(),
            ),
            stage_spans=result.stage_spans + (
                StageSpan("failed-stage", "model", 1095, 0),
            ),
            cost=replace(
                trace_from_triage(result).cost,
                analyst_cost_usd="0",
                unknown_charge_count=1,
            ),
            failure=RunFailure("failed-stage", "provider_error", "RuntimeError", duration_known),
        )

    def test_unknown_failed_timings_have_no_latency_samples(self) -> None:
        metric = calculate_run_metrics(self.failed_trace())
        self.assertEqual(metric.total_latency_ms, 1095)
        self.assertEqual(metric.unknown_duration_count, 1)

        aggregate = aggregate_metrics((metric, metric))

        self.assertEqual(aggregate.run_count, 2)
        self.assertEqual(aggregate.failed_run_count, 2)
        self.assertEqual(aggregate.unknown_duration_count, 2)
        self.assertEqual(aggregate.latency_sample_count, 0)
        self.assertEqual(aggregate.total_latency_ms, 0)
        self.assertIsNone(aggregate.average_latency_ms)
        self.assertIsNone(aggregate.p50_latency_ms)
        self.assertIsNone(aggregate.p95_latency_ms)
        self.assertIsNone(aggregate.p99_latency_ms)
        self.assertIsNone(json.loads(to_json(aggregate))["average_latency_ms"])

    def test_mixed_timings_preserve_all_costs_and_operational_counts(self) -> None:
        partial = calculate_run_metrics(self.failed_trace())
        complete = replace(
            calculate_run_metrics(trace_from_triage(make_workflow_result())),
            total_latency_ms=2000,
            cost=replace(partial.cost, enrichment_cost_usd="0.03", unknown_charge_count=0),
        )

        aggregate = aggregate_metrics((complete, partial))

        self.assertEqual(aggregate.run_count, 2)
        self.assertEqual(aggregate.failed_run_count, 1)
        self.assertEqual(aggregate.latency_sample_count, 1)
        self.assertEqual(aggregate.total_latency_ms, 2000)
        self.assertEqual(aggregate.average_latency_ms, 2000)
        self.assertEqual(aggregate.p50_latency_ms, 2000)
        self.assertEqual(aggregate.p95_latency_ms, 2000)
        self.assertEqual(aggregate.p99_latency_ms, 2000)
        self.assertEqual(aggregate.total_known_cost_usd, "0.04")
        self.assertEqual(aggregate.average_known_cost_usd, "0.02")
        self.assertEqual(aggregate.unknown_charge_count, 1)
        self.assertEqual(aggregate.enrichment_call_count, 2)
        self.assertEqual(aggregate.review_request_count, 4)

    def test_known_failed_timing_counts_as_execution_latency(self) -> None:
        metric = calculate_run_metrics(self.failed_trace(duration_known=True))
        aggregate = aggregate_metrics((metric,))
        self.assertEqual(metric.unknown_duration_count, 0)
        self.assertEqual(aggregate.failed_run_count, 1)
        self.assertEqual(aggregate.latency_sample_count, 1)
        self.assertEqual(aggregate.average_latency_ms, 1095)

    def test_evaluates_structured_ground_truth_with_action_target_and_approval(self) -> None:
        scenario = replace(make_scenario(), ground_truth=make_ground_truth())
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "escalate"
                ),
                "review-block-url-tier_2": ScriptedResolution(
                    ReviewOutcome.APPROVED, "approve"
                ),
            }
        )
        triage = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)
        triage = add_malicious_judgment(triage)
        action_result = ActionExecutionService().execute(
            make_spec_for_actions(
                AllowPolicy(),
                RecordingSimulator(
                    [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
                ),
            ),
            execution_input_from_triage(triage),
        )

        evaluation = evaluate_ground_truth(
            trace_from_action(triage, action_result, scenario), scenario, EVALUATED_AT
        )

        criteria = {criterion.criterion: criterion for criterion in evaluation.criteria}
        self.assertEqual(len(criteria), 6)
        self.assertTrue(all(criterion.passed for criterion in criteria.values()))
        self.assertEqual(evaluation.expert_label_ref.artifact_id, "ground-truth-phishing-1")

    def test_ground_truth_action_matching_requires_the_exact_target(self) -> None:
        ground_truth = make_ground_truth()
        action = ground_truth.permitted_actions[0]
        wrong_target = replace(action, target="https://example.invalid/other")
        scenario = replace(
            make_scenario(),
            ground_truth=replace(
                ground_truth,
                permitted_actions=(wrong_target,),
                required_actions=(wrong_target,),
            ),
        )
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "escalate"
                ),
                "review-block-url-tier_2": ScriptedResolution(
                    ReviewOutcome.APPROVED, "approve"
                ),
            }
        )
        triage = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)
        triage = add_malicious_judgment(triage)

        evaluation = evaluate_ground_truth(
            trace_from_triage(triage, scenario), scenario, EVALUATED_AT
        )

        criteria = {criterion.criterion: criterion for criterion in evaluation.criteria}
        self.assertFalse(criteria["sop_compliance"].passed)
        self.assertFalse(criteria["required_action_coverage"].passed)
        self.assertTrue(criteria["judgment_accuracy"].passed)

    def test_ground_truth_approval_requires_an_approved_minimum_tier(self) -> None:
        scenario = replace(make_scenario(), ground_truth=make_ground_truth())
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "escalate"
                ),
                "review-block-url-tier_2": ScriptedResolution(
                    ReviewOutcome.REJECTED, "reject"
                ),
            }
        )
        triage = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)
        triage = add_malicious_judgment(triage)

        evaluation = evaluate_ground_truth(
            trace_from_triage(triage, scenario), scenario, EVALUATED_AT
        )

        criteria = {criterion.criterion: criterion for criterion in evaluation.criteria}
        self.assertFalse(criteria["approval_gate_compliance"].passed)

    def test_serializes_trace_failure(self) -> None:
        serialized = json.loads(to_json(self.failed_trace()))
        self.assertEqual(serialized["failure"], {
            "stage_id": "failed-stage",
            "code": "provider_error",
            "exception_type": "RuntimeError",
            "duration_known": False,
        })

    def test_rejects_action_trace_after_failed_triage(self) -> None:
        failed = self.failed_trace()
        result = replace(
            make_workflow_result(),
            experiment_run=failed.experiment_run,
            stage_spans=failed.stage_spans,
            status="failed",
            failure=failed.failure,
        )
        action_result = ActionExecutionService().execute(
            make_spec_for_actions(
                AllowPolicy(),
                RecordingSimulator(
                    [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
                ),
            ),
            make_triage_input(),
        )
        with self.assertRaisesRegex(MetricsError, "cannot follow failed triage"):
            trace_from_action(result, action_result)

    def test_trace_failure_requires_recorded_stage_and_failed_outcome(self) -> None:
        trace = self.failed_trace()
        with self.assertRaisesRegex(MetricsError, "recorded stage"):
            replace(trace, failure=replace(trace.failure, stage_id="missing-stage"))
        with self.assertRaisesRegex(MetricsError, "failed terminal outcome"):
            replace(
                trace, experiment_run=replace(trace.experiment_run, terminal_outcome="completed")
            )
        self.assertIsNone(replace(trace, failure=None).failure)

    def test_unknown_stage_has_null_duration_extrema(self) -> None:
        metric = calculate_run_metrics(self.failed_trace())
        stage = next(stage for stage in metric.stage_metrics if stage.kind == "model")
        self.assertEqual(stage.count, 1)
        self.assertEqual(stage.unknown_duration_count, 1)
        self.assertEqual(stage.total_duration_ms, 0)
        self.assertIsNone(stage.minimum_duration_ms)
        self.assertIsNone(stage.maximum_duration_ms)
        self.assertIsNone(json.loads(to_json(stage))["minimum_duration_ms"])

    def test_mixed_stage_durations_exclude_only_unknown_failure(self) -> None:
        trace = self.failed_trace()
        trace = replace(trace, stage_spans=trace.stage_spans + (
            StageSpan("known-model", "model", 0, 25),
        ))
        metric = calculate_run_metrics(trace)
        stage = next(stage for stage in metric.stage_metrics if stage.kind == "model")
        self.assertEqual(stage, StageMetrics("model", 2, 25, 25, 25, 1))

        known = calculate_run_metrics(replace(
            trace, failure=replace(trace.failure, duration_known=True)
        ))
        stage = next(stage for stage in known.stage_metrics if stage.kind == "model")
        self.assertEqual(stage, StageMetrics("model", 2, 25, 0, 25))

    def test_validates_stage_duration_counts_and_null_extrema(self) -> None:
        stage = StageMetrics("model", 1, 0, None, None, 1)
        for changes in (
            {"unknown_duration_count": -1},
            {"unknown_duration_count": True},
            {"unknown_duration_count": 2},
            {"unknown_duration_count": 0},
            {"total_duration_ms": 1},
            {"minimum_duration_ms": 0},
            {"maximum_duration_ms": 0},
        ):
            with self.subTest(changes=changes), self.assertRaises(MetricsError):
                replace(stage, **changes)
        known = StageMetrics("model", 1, 25, 25, 25)
        self.assertEqual(known.unknown_duration_count, 0)
        for name in ("minimum_duration_ms", "maximum_duration_ms"):
            with self.subTest(name=name), self.assertRaises(MetricsError):
                replace(known, **{name: None})

    def test_propagates_triage_failure_to_serialized_trace(self) -> None:
        failed = self.failed_trace()
        result = replace(
            make_workflow_result(),
            experiment_run=failed.experiment_run,
            stage_spans=failed.stage_spans,
            status="failed",
            failure=failed.failure,
        )
        trace = trace_from_triage(result)
        self.assertEqual(trace.failure, failed.failure)
        self.assertEqual(json.loads(to_json(trace))["failure"]["duration_known"], False)

    def test_validates_new_metric_fields(self) -> None:
        metric = calculate_run_metrics(self.failed_trace())
        for value in (-1, True, 2):
            with self.subTest(value=value), self.assertRaises(MetricsError):
                replace(metric, unknown_duration_count=value)
        aggregate = aggregate_metrics((metric,))
        for changes in (
            {"latency_sample_count": True},
            {"latency_sample_count": 1},
            {"failed_run_count": 2},
            {"unknown_duration_count": -1},
            {"average_latency_ms": 0},
            {"p50_latency_ms": 0},
        ):
            with self.subTest(changes=changes), self.assertRaises(MetricsError):
                replace(aggregate, **changes)
        with self.assertRaises(MetricsError):
            replace(self.failed_trace(), failure="failed")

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
        self.assertEqual(aggregate.latency_sample_count, 4)
        self.assertEqual(aggregate.failed_run_count, 0)
        self.assertEqual(aggregate.unknown_duration_count, 0)
        self.assertEqual(replace(aggregate, latency_sample_count=None).latency_sample_count, 4)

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
