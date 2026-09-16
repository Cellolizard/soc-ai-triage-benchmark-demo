import unittest

from soc_demo.api_typesafe import (
    TypeSafeDecisionError,
    TypeSafePolicyContext,
    run_api_typesafe,
)
from soc_demo.domain import (
    ActionRisk,
    ActionProposal,
    AnalystTier,
    ArtifactRef,
    DecisionRecord,
    DecisionAccessPolicy,
    EnrichmentAccess,
    EvidenceRef,
    ExperimentArm,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    TypeSafePlacement,
)
from soc_demo.experiment import (
    ExperimentInput,
    ExperimentSpec,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
)
from soc_demo.typesafe import (
    NoulAnswer,
    NoulQuestion,
    ScriptedTypeSafeClient,
    TypeSafeResponse,
    TypeSafeUsage,
)
from soc_demo.typesafe_decision import TypeSafeCostModel
from test_workflow import MaliciousUrlPolicy, make_cost_model, make_scenario, make_spec


TIMESTAMP = "2026-09-16T12:00:00+00:00"


class MaliciousUrlQuestionPlanner:
    def plan(self, state):
        return {
            "is_malicious": NoulQuestion(
                "Does the enrichment evidence indicate that the URL is malicious?",
                criteria={
                    "true": (
                        "The URL reputation evidence indicates malicious activity."
                    ),
                    "false": (
                        "The URL reputation evidence does not indicate "
                        "malicious activity."
                    ),
                },
            )
        }


class MaliciousUrlDecisionPolicy:
    def evaluate(self, context: TypeSafePolicyContext) -> PolicyResult:
        answer = context.response.answers["is_malicious"]
        if not isinstance(answer, NoulAnswer) or answer.noul < 0.9:
            return PolicyResult(
                decision=DecisionRecord(
                    decision_id="decision-typesafe-no-match",
                    component="typesafe_policy",
                    created_at=TIMESTAMP,
                    abstained=True,
                )
            )

        attempt = context.evidence_by_step["url-reputation"]
        evidence_ref = EvidenceRef("enrichment", attempt.attempt_id)
        proposal = ActionProposal(
            proposal_id="proposal-typesafe-block-url",
            action_name="block_url",
            target="https://example.invalid/login",
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by="typesafe_policy",
            created_at=TIMESTAMP,
            evidence_refs=(evidence_ref,),
        )
        return PolicyResult(
            decision=DecisionRecord(
                decision_id="decision-typesafe-phishing",
                component="typesafe_policy",
                created_at=TIMESTAMP,
                proposed_action_ids=(proposal.proposal_id,),
                evidence_refs=(evidence_ref,),
            ),
            action_proposals=(proposal,),
            review_specs=(
                ReviewSpec(
                    review_id="review-typesafe-block-url",
                    reason="Blocking a URL requires analyst approval.",
                    permitted_responses=("approve", "reject"),
                    steps=(ReviewStep(AnalystTier.TIER_1, 50, 100),),
                    proposal_ids=(proposal.proposal_id,),
                ),
            ),
        )


def make_api_typesafe_input(
    *, placement: TypeSafePlacement = TypeSafePlacement.PRIMARY_DECISION
) -> ExperimentInput:
    scenario = make_scenario()
    api_spec = make_spec(scenario)
    configuration = RunConfiguration(
        configuration_id="config-api-typesafe",
        arm=ExperimentArm.API_TYPESAFE,
        mode=RunMode.MOCK,
        cache_mode=api_spec.configuration.cache_mode,
        seed=7,
        decision_access=DecisionAccessPolicy(
            initial_context=InitialContext.STRUCTURED_ENRICHMENT,
            enrichment_access=EnrichmentAccess.PRECOMPUTED,
        ),
        typesafe_model=ModelReference("typesafe", "jev-latest"),
        typesafe_placements=(placement,),
    )
    spec = ExperimentSpec(
        run_id="run-api-typesafe-1",
        scenario_ref=api_spec.scenario_ref,
        sop_bundle_ref=api_spec.sop_bundle_ref,
        configuration_ref=ArtifactRef(
            "config-api-typesafe",
            "1.0",
            "hash-config-api-typesafe",
        ),
        configuration=configuration,
        workflow_version="workflow-v1",
        policy_version="api-typesafe-policy-v1",
        started_at=TIMESTAMP,
        analyst_cost_model=make_cost_model(),
    )
    return ExperimentInput(spec=spec, scenario=scenario)


class ApiTypeSafeTest(unittest.TestCase):
    def test_typesafe_receives_structured_enrichment_and_drives_policy(self) -> None:
        client = ScriptedTypeSafeClient(
            {
                "typesafe-primary-decision": TypeSafeResponse(
                    call_id="typesafe-primary-decision",
                    response_id="response-typesafe-1",
                    model="jev-latest",
                    answers={"is_malicious": NoulAnswer(0.99)},
                    usage=TypeSafeUsage(input_tokens=100, output_tokens=20),
                    received_at=TIMESTAMP,
                    simulated_latency_ms=18,
                )
            }
        )
        result = run_api_typesafe(
            make_api_typesafe_input(),
            client,
            MaliciousUrlPolicy(),
            MaliciousUrlQuestionPlanner(),
            MaliciousUrlDecisionPolicy(),
            ScriptedAnalyst(
                {
                    "review-typesafe-block-url-tier_1": ScriptedResolution(
                        ReviewOutcome.APPROVED,
                        "approve",
                    )
                }
            ),
            TypeSafeCostModel(input_cost_per_1k_usd="1", output_cost_per_1k_usd="2"),
        )

        request = client.calls[0]
        self.assertEqual(set(request.state), {"case", "enrichment"})
        self.assertEqual(tuple(request.questions), ("is_malicious",))
        self.assertEqual(
            request.state["enrichment"]["url-reputation"]["response"],
            {"reputation": "malicious"},
        )
        self.assertEqual(
            tuple(span.kind for span in result.stage_spans),
            (
                "enrichment",
                "typesafe_call",
                "policy_evaluation",
                "human_queue",
                "human_handling",
            ),
        )
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.typesafe_cost_usd, "0.14")
        self.assertEqual(result.status, "ready_for_action")
        self.assertEqual(len(result.typesafe_requests), 1)
        self.assertEqual(len(result.typesafe_responses), 1)

    def test_non_primary_placement_is_rejected(self) -> None:
        client = ScriptedTypeSafeClient({})

        with self.assertRaisesRegex(TypeSafeDecisionError, "PRIMARY_DECISION"):
            run_api_typesafe(
                make_api_typesafe_input(placement=TypeSafePlacement.VALIDATION),
                client,
                MaliciousUrlPolicy(),
                MaliciousUrlQuestionPlanner(),
                MaliciousUrlDecisionPolicy(),
                ScriptedAnalyst({}),
            )


if __name__ == "__main__":
    unittest.main()
