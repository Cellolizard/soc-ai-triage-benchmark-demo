import unittest

from soc_demo.domain import (
    ActionProposal,
    ActionRisk,
    AnalystTier,
    DecisionRecord,
    ExperimentArm,
    ReviewOutcome,
)
from soc_demo.experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    ExperimentSpec,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
)
from soc_demo.trace import StageSpan
from test_workflow import make_configuration, make_cost_model, make_scenario, make_spec


TIMESTAMP = "2026-09-16T12:00:00+00:00"


class FixedDecisionComponent:
    version = "fixed-component-v1"

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        proposal = ActionProposal(
            proposal_id="proposal-1",
            action_name="block_url",
            target="https://example.invalid/login",
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by="fixed-component",
            created_at=TIMESTAMP,
        )
        return DecisionResult(
            decision=DecisionRecord(
                decision_id="decision-1",
                component=self.version,
                created_at=TIMESTAMP,
                proposed_action_ids=(proposal.proposal_id,),
            ),
            action_proposals=(proposal,),
            review_specs=(
                ReviewSpec(
                    review_id="review-1",
                    reason="Confirm the simulated response.",
                    permitted_responses=("approve", "reject"),
                    steps=(ReviewStep(AnalystTier.TIER_1, 10, 20),),
                    proposal_ids=(proposal.proposal_id,),
                ),
            ),
            stage_spans=(StageSpan("decision", "policy_evaluation", 0, 25),),
            completion_offset_ms=25,
            component_version=self.version,
        )


class ExperimentTest(unittest.TestCase):
    def test_runner_applies_common_review_and_result_contract_to_non_api_arm(self) -> None:
        scenario = make_scenario()
        api_only_spec = make_spec(scenario)
        spec = ExperimentSpec(
            run_id=api_only_spec.run_id,
            scenario_ref=api_only_spec.scenario_ref,
            sop_bundle_ref=api_only_spec.sop_bundle_ref,
            configuration_ref=api_only_spec.configuration_ref,
            configuration=make_configuration(arm=ExperimentArm.API_LLM),
            workflow_version=api_only_spec.workflow_version,
            policy_version=api_only_spec.policy_version,
            started_at=api_only_spec.started_at,
            analyst_cost_model=make_cost_model(),
        )
        result = ExperimentRunner().run(
            ExperimentInput(spec=spec, scenario=scenario),
            FixedDecisionComponent(),
            ScriptedAnalyst(
                {"review-1-tier_1": ScriptedResolution(ReviewOutcome.APPROVED, "approve")}
            ),
        )

        self.assertIsInstance(result, TriageResult)
        self.assertEqual(result.experiment_run.arm, ExperimentArm.API_LLM)
        self.assertEqual(result.status, "ready_for_action")
        self.assertEqual(result.cost.analyst_cost_usd, "0.0002777777777777777777777777778")
        self.assertEqual(result.stage_spans[-1].kind, "human_handling")


if __name__ == "__main__":
    unittest.main()
