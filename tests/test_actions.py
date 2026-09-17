import unittest
from dataclasses import replace

from soc_demo.actions import (
    ActionExecutionError,
    ActionExecutionInput,
    ActionExecutionService,
    ActionExecutionSpec,
    ActionPolicy,
    AuthorizationContext,
    AuthorizationDecision,
    EffectState,
    ExecutionStatus,
    SimulatedActionResult,
    execution_input_from_workflow,
)
from soc_demo.domain import (
    ActionAttemptStatus,
    ActionRisk,
    ArtifactRef,
    ReviewOutcome,
)
from test_workflow import MaliciousUrlPolicy, make_scenario, make_spec
from test_workflow import ScriptedAnalyst, ScriptedResolution


REQUIREMENT_REF = ArtifactRef("req-block-url", "1.0", "hash-req")


def make_triage_input() -> ActionExecutionInput:
    scenario = make_scenario()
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
    from soc_demo.workflow import run_api_only

    triage = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)
    return execution_input_from_workflow(triage)


class AllowPolicy:
    version = "allow-policy-v1"

    def __init__(self, qualifying_review_ids=("review-block-url-tier_2",)) -> None:
        self.qualifying_review_ids = qualifying_review_ids

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        return AuthorizationDecision(
            authorization_id="policy-decision",
            allowed=True,
            reason_code="approved_by_policy",
            effective_risk=ActionRisk.HIGH,
            required_requirement_refs=(REQUIREMENT_REF,),
            qualifying_review_ids=self.qualifying_review_ids,
            policy_rule_id="allow-approved-url",
        )


class DenyPolicy:
    version = "deny-policy-v1"

    def authorize(self, context: AuthorizationContext) -> AuthorizationDecision:
        return AuthorizationDecision(
            authorization_id="policy-decision",
            allowed=False,
            reason_code="action_not_permitted",
            effective_risk=ActionRisk.HIGH,
            policy_rule_id="deny-all-actions",
        )


class RecordingSimulator:
    version = "recording-simulator-v1"

    def __init__(self, results: list[SimulatedActionResult]) -> None:
        self.results = results
        self.calls = []

    def simulate(self, invocation):
        self.calls.append(invocation)
        return self.results[len(self.calls) - 1]


def make_spec_for_actions(
    policy: ActionPolicy,
    simulator: RecordingSimulator,
    *,
    execution_id: str = "execution-1",
    timeout_ms: int = 100,
    max_attempts: int = 1,
    retryable_error_codes: tuple[str, ...] = (),
    retry_backoff_ms: tuple[int, ...] = (),
    total_budget_ms: int | None = None,
    continue_after_failure: bool = True,
) -> ActionExecutionSpec:
    return ActionExecutionSpec(
        execution_id=execution_id,
        policy_version="action-policy-v1",
        simulator_version=simulator.version,
        action_policy=policy,
        simulator=simulator,
        proposal_ids=("proposal-block-url",),
        timeout_ms=timeout_ms,
        max_attempts=max_attempts,
        retryable_error_codes=retryable_error_codes,
        retry_backoff_ms=retry_backoff_ms,
        total_budget_ms=total_budget_ms,
        continue_after_failure=continue_after_failure,
    )


class ActionExecutionTest(unittest.TestCase):
    def test_approved_action_executes_as_a_simulation(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )
        service = ActionExecutionService()

        result = service.execute(make_spec_for_actions(AllowPolicy(), simulator), inputs)

        self.assertEqual(result.status, ExecutionStatus.COMPLETED)
        self.assertEqual(len(simulator.calls), 1)
        self.assertEqual(
            result.action_attempts[0].status,
            ActionAttemptStatus.EXECUTED,
        )
        self.assertEqual(result.action_attempts[0].result["effect_state"], "applied")
        self.assertIsNone(result.action_attempts[0].actual_latency_ms)
        self.assertEqual(result.experiment_run.action_attempts, result.action_attempts)
        self.assertTrue(
            any(event.event_type == "execution_completed" for event in result.audit_events)
        )

    def test_denied_action_does_not_call_simulator(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )

        result = ActionExecutionService().execute(
            make_spec_for_actions(DenyPolicy(), simulator), inputs
        )

        self.assertEqual(result.status, ExecutionStatus.BLOCKED)
        self.assertEqual(len(simulator.calls), 0)
        self.assertEqual(result.action_attempts[0].status, ActionAttemptStatus.BLOCKED)
        self.assertEqual(result.action_attempts[0].error_code, "action_not_permitted")

    def test_wrong_terminal_review_does_not_authorize_action(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )
        policy = AllowPolicy(("review-block-url-tier_1",))

        result = ActionExecutionService().execute(
            make_spec_for_actions(policy, simulator), inputs
        )

        self.assertEqual(result.status, ExecutionStatus.BLOCKED)
        self.assertEqual(len(simulator.calls), 0)
        self.assertEqual(result.action_attempts[0].error_code, "approval_not_terminal")

    def test_transient_failure_retries_with_backoff(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [
                SimulatedActionResult(
                    ActionAttemptStatus.FAILED,
                    8,
                    EffectState.NOT_APPLIED,
                    error_code="rate_limited",
                ),
                SimulatedActionResult(ActionAttemptStatus.EXECUTED, 8, EffectState.APPLIED),
            ]
        )
        spec = make_spec_for_actions(
            AllowPolicy(),
            simulator,
            max_attempts=2,
            retryable_error_codes=("rate_limited",),
            retry_backoff_ms=(3,),
        )

        result = ActionExecutionService().execute(spec, inputs)

        self.assertEqual(result.status, ExecutionStatus.COMPLETED)
        self.assertEqual(len(simulator.calls), 2)
        self.assertEqual(
            tuple(attempt.status for attempt in result.action_attempts),
            (ActionAttemptStatus.FAILED, ActionAttemptStatus.EXECUTED),
        )
        self.assertEqual(
            result.action_attempts[0].result["operation_key"],
            result.action_attempts[1].result["operation_key"],
        )
        self.assertTrue(any(event.event_type == "retry_scheduled" for event in result.audit_events))

    def test_timeout_preserves_effect_and_does_not_repeat_a_possible_change(self) -> None:
        inputs = make_triage_input()
        for effect in (EffectState.UNKNOWN, EffectState.APPLIED):
            for status, latency in (
                (ActionAttemptStatus.EXECUTED, 20),
                (ActionAttemptStatus.FAILED, 8),
            ):
                with self.subTest(effect=effect, status=status):
                    simulator = RecordingSimulator([
                        SimulatedActionResult(status, latency, effect, error_code="timeout")
                    ])
                    spec = make_spec_for_actions(
                        AllowPolicy(), simulator, timeout_ms=10, max_attempts=2,
                        retryable_error_codes=("timeout",), retry_backoff_ms=(3,),
                    )

                    result = ActionExecutionService().execute(spec, inputs)

                    attempt = result.action_attempts[0]
                    self.assertEqual(result.status, ExecutionStatus.FAILED)
                    self.assertEqual(attempt.status, ActionAttemptStatus.FAILED)
                    self.assertEqual(attempt.error_code, "timeout")
                    self.assertEqual(attempt.simulated_latency_ms, min(latency, 10))
                    self.assertEqual(attempt.result["effect_state"], effect.value)
                    self.assertEqual(len(simulator.calls), 1)
                    self.assertFalse(any(
                        span.kind == "retry_backoff" for span in result.stage_spans
                    ))
                    self.assertTrue(any(
                        event.event_type == "retry_not_scheduled"
                        and event.details.get("effect_state") == effect.value
                        for event in result.audit_events
                    ))

    def test_timeout_boundary_is_successful(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )

        result = ActionExecutionService().execute(
            make_spec_for_actions(AllowPolicy(), simulator, timeout_ms=10), inputs
        )

        self.assertEqual(result.action_attempts[0].status, ActionAttemptStatus.EXECUTED)

    def test_budget_exhaustion_skips_without_dispatch(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )
        spec = make_spec_for_actions(
            AllowPolicy(),
            simulator,
            total_budget_ms=inputs.triage_completion_offset_ms,
        )

        result = ActionExecutionService().execute(spec, inputs)

        self.assertEqual(result.status, ExecutionStatus.SKIPPED)
        self.assertEqual(len(simulator.calls), 0)
        self.assertEqual(result.action_attempts[0].status, ActionAttemptStatus.SKIPPED)

    def test_execution_id_retry_is_idempotent_and_conflicts_are_rejected(self) -> None:
        inputs = make_triage_input()
        simulator = RecordingSimulator(
            [SimulatedActionResult(ActionAttemptStatus.EXECUTED, 10, EffectState.APPLIED)]
        )
        spec = make_spec_for_actions(AllowPolicy(), simulator)
        service = ActionExecutionService()

        first = service.execute(spec, inputs)
        retry = service.execute(spec, inputs)

        self.assertEqual(first, retry)
        self.assertEqual(len(simulator.calls), 1)
        with self.assertRaisesRegex(ActionExecutionError, "reused"):
            service.execute(replace(spec, timeout_ms=101), inputs)

    def test_explicit_review_chain_metadata_is_required(self) -> None:
        result = make_workflow_result()
        binding = result.review_bindings[0]
        bindings_without_chain = (
            replace(binding, chain_id=None, sequence_index=None),
            *result.review_bindings[1:],
        )

        with self.assertRaisesRegex(ActionExecutionError, "explicit chain"):
            execution_input_from_workflow(
                replace(
                    result,
                    review_bindings=bindings_without_chain,
                )
            )


def make_workflow_result():
    from soc_demo.workflow import run_api_only

    scenario = make_scenario()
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
    return run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)


if __name__ == "__main__":
    unittest.main()
