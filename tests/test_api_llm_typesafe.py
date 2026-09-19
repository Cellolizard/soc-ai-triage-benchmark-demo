import json
import unittest
from copy import deepcopy
from dataclasses import replace

from soc_demo.api_llm import LlmCostModel, run_api_llm
from soc_demo.api_llm import ApiLlmDecisionComponent
from soc_demo.api_llm_typesafe import TypeSafeValidationContext, run_api_llm_typesafe
from soc_demo.domain import (
    AnalystTier,
    ArtifactRef,
    DecisionRecord,
    EvidenceRef,
    ExperimentArm,
    Judgment,
    ModelReference,
    ReviewOutcome,
    RunMode,
    TypeSafePlacement,
)
from soc_demo.errors import WorkflowError
from soc_demo.experiment import (
    ExperimentInput,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
)
from soc_demo.metrics import calculate_run_metrics, trace_from_triage
from soc_demo.models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
)
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.scripted import ScriptedModelClient
from soc_demo.sops import load_sop_bundle, resolve_sop_bundle, sop_bundle_fingerprint
from soc_demo.typesafe import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    ScriptedTypeSafeClient,
    TypeSafeError,
    TypeSafeResponse,
    TypeSafeUsage,
)
from soc_demo.typesafe_decision import TypeSafeCostModel
from test_api_llm import TIMESTAMP, make_api_llm_input
from test_workflow import MaliciousUrlPolicy


def make_input(
    placements: tuple[TypeSafePlacement, ...] = (TypeSafePlacement.VALIDATION,),
) -> ExperimentInput:
    baseline = make_api_llm_input()
    configuration = replace(
        baseline.spec.configuration,
        configuration_id="config-api-llm-typesafe",
        arm=ExperimentArm.API_LLM_TYPESAFE,
        typesafe_model=ModelReference("typesafe", "jev-latest"),
        typesafe_placements=placements,
    )
    return replace(
        baseline,
        spec=replace(
            baseline.spec,
            configuration=configuration,
            configuration_ref=ArtifactRef(configuration.configuration_id, "1.0", "hash-config"),
        ),
    )


def make_model_response() -> ModelResponse:
    output = {
        "judgments": [],
        "evidence_refs": [{"source_type": "case", "reference_id": "case-1"}],
        "action_proposals": [
            {
                "proposal_id": "proposal-block-url",
                "action_name": "block_url",
                "target": "https://example.invalid/login",
                "risk": "high",
                "requires_approval": True,
            }
        ],
        "reviews": [
            {
                "review_id": "review-block-url",
                "reason": "Confirm the simulated URL containment action.",
                "permitted_responses": ["approve", "reject"],
                "steps": [
                    {"tier": "tier_1", "queue_delay_ms": 30, "active_handling_time_ms": 40}
                ],
                "proposal_ids": ["proposal-block-url"],
            }
        ],
        "abstained": False,
        "escalated": False,
    }
    return ModelResponse(
        call_id="api-llm-decision",
        response_id="response-llm-1",
        provider="google",
        model="gemini-test",
        status=ModelResponseStatus.COMPLETED,
        output_text=json.dumps(output),
        normalized_output=NormalizedJsonOutput(output, json.dumps(output)),
        tool_calls=(),
        usage=ModelUsage(input_tokens=150, output_tokens=60),
        received_at=TIMESTAMP,
        simulated_latency_ms=20,
    )


def make_typesafe_response(
    choice: str = "accept", call_id: str = "typesafe-validation"
) -> TypeSafeResponse:
    return TypeSafeResponse(
        call_id=call_id,
        response_id="response-typesafe-1",
        model="jev-latest",
        answers={
            "disposition": ChoiceAnswer(
                choice,
                {option: float(option == choice) for option in ("accept", "reject", "review")},
                1.0,
            )
        },
        usage=TypeSafeUsage(input_tokens=100, output_tokens=20),
        received_at=TIMESTAMP,
        simulated_latency_ms=18,
    )


class ValidationQuestions:
    def plan(self, state):
        return {
            "disposition": ChoiceQuestion(
                "Evaluate the candidate against the evidence and applicable SOP requirements.",
                {
                    "accept": "The candidate satisfies the requirements.",
                    "reject": "The candidate violates a requirement.",
                    "review": "The evidence is insufficient to assess the candidate.",
                },
            )
        }


class DispositionPolicy:
    def __init__(self):
        self.calls = []

    def evaluate(self, context: TypeSafeValidationContext) -> PolicyResult:
        self.calls.append(deepcopy(context))
        choice = context.response.answers["disposition"].choice
        decision = replace(
            context.candidate.decision,
            component="validation-policy",
            created_at=context.evaluated_at,
        )
        if choice == "accept":
            return replace(context.candidate, decision=decision)
        if choice == "reject":
            return PolicyResult(decision=replace(decision, proposed_action_ids=(), abstained=True))
        return PolicyResult(
            decision=decision,
            action_proposals=context.candidate.action_proposals,
            review_specs=(
                ReviewSpec(
                    review_id="review-validation",
                    reason="Tier 2 must resolve the conflicting evidence.",
                    permitted_responses=("approve", "reject"),
                    steps=(ReviewStep(AnalystTier.TIER_2, 100, 200),),
                    proposal_ids=decision.proposed_action_ids,
                ),
            ),
        )


class FixedTypeSafeClient:
    def __init__(self, response):
        self.response = response

    def evaluate(self, request):
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class ApiLlmTypeSafeTest(unittest.TestCase):
    def setUp(self):
        response = make_model_response()
        self.model = ScriptedModelClient({response.call_id: response})
        response = make_typesafe_response()
        self.typesafe = ScriptedTypeSafeClient({response.call_id: response})
        self.policy = DispositionPolicy()
        self.analyst = ScriptedAnalyst(
            {"review-block-url-tier_1": ScriptedResolution(ReviewOutcome.APPROVED, "approve")}
        )

    def run_arm(self, experiment_input=None, **overrides):
        arguments = {
            "model_client": self.model,
            "typesafe_client": self.typesafe,
            "enrichment_planner": MaliciousUrlPolicy(),
            "question_planner": ValidationQuestions(),
            "policy": self.policy,
            "analyst": self.analyst,
            "llm_cost_model": LlmCostModel("1", "2"),
            "typesafe_cost_model": TypeSafeCostModel("1", "2"),
        }
        arguments.update(overrides)
        return run_api_llm_typesafe(experiment_input or make_input(), **arguments)

    def test_reuses_baseline_proposal_and_accounts_for_each_stage_once(self):
        baseline = run_api_llm(
            make_api_llm_input(), self.model, MaliciousUrlPolicy(), self.analyst,
            LlmCostModel("1", "2"),
        )
        result = self.run_arm()
        request = result.typesafe_requests[0]
        candidate = request.state["candidate"]

        self.assertEqual(result.model_requests, baseline.model_requests)
        self.assertEqual(result.model_responses, baseline.model_responses)
        self.assertEqual(
            result.experiment_run.enrichment_attempts,
            baseline.experiment_run.enrichment_attempts,
        )
        self.assertEqual(candidate["decision"]["component"], "google:gemini-test")
        self.assertEqual(result.experiment_run.decisions[0].component, "validation-policy")
        self.assertEqual(result.experiment_run.arm, ExperimentArm.API_LLM_TYPESAFE)
        self.assertEqual(result.status, "ready_for_action")
        self.assertEqual(len(result.experiment_run.review_requests), 1)
        self.assertEqual(result.experiment_run.action_attempts, ())
        self.assertEqual(request.requested_at, "2026-09-16T12:00:00.095000+00:00")
        self.assertEqual(
            [(span.kind, span.start_offset_ms, span.duration_ms) for span in result.stage_spans],
            [
                ("enrichment", 0, 75),
                ("llm_call", 75, 20),
                ("typesafe_call", 95, 18),
                ("policy_evaluation", 113, 0),
                ("human_queue", 113, 30),
                ("human_handling", 143, 40),
            ],
        )
        metrics = calculate_run_metrics(trace_from_triage(result, make_input().scenario))
        self.assertEqual(metrics.total_latency_ms, 183)
        self.assertEqual(metrics.time_to_human_queue_ms, 113)
        self.assertEqual(metrics.enrichment_call_count, 1)
        self.assertEqual(metrics.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(metrics.cost.llm_cost_usd, "0.27")
        self.assertEqual(metrics.cost.typesafe_cost_usd, "0.14")
        self.assertEqual(result.cost.analyst_cost_usd, baseline.cost.analyst_cost_usd)

    def test_llm_can_assess_only_its_assigned_contract_questions(self):
        experiment_input = replace(
            make_input(), decision_contract=phishing_decision_contract(),
        )
        contract = experiment_input.decision_contract.select_questions(("message_assessment",))
        output = deepcopy(make_model_response().normalized_output.value)
        output["judgments"] = [{"question_id": "message_assessment", "value": "malicious"}]
        output_text = json.dumps(output)
        base = make_model_response()
        response = replace(
            base,
            call_id="routed-llm-decision",
            response_id="routed-llm-response",
            output_text=output_text,
            normalized_output=NormalizedJsonOutput(output, output_text),
        )
        model = ScriptedModelClient({response.call_id: response})
        component = ApiLlmDecisionComponent(
            model,
            MaliciousUrlPolicy(),
            LlmCostModel("1", "2"),
        )

        enrichment = component.collect_enrichment(experiment_input)
        result = component.propose_from_enrichment(
            experiment_input,
            enrichment,
            decision_contract=contract,
            call_id="routed-llm-decision",
        )

        request, = result.model_requests
        self.assertEqual(
            tuple(item["question_id"] for item in request.input["decision_contract"]["questions"]),
            ("message_assessment",),
        )
        decision = result.decision
        self.assertEqual(tuple(item.question_id for item in decision.judgments),
                         ("message_assessment",))
        self.assertEqual(result.enrichment_attempts, enrichment.attempts)

    def test_rejection_preserves_candidate_without_scheduling_its_review(self):
        response = make_typesafe_response("reject")
        result = self.run_arm(
            typesafe_client=ScriptedTypeSafeClient({response.call_id: response}),
            analyst=ScriptedAnalyst({}),
        )

        self.assertEqual(result.status, "triage_complete")
        self.assertTrue(result.experiment_run.decisions[0].abstained)
        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(result.experiment_run.review_requests, ())
        self.assertEqual(result.cost.analyst_cost_usd, "0")
        self.assertEqual(
            result.typesafe_requests[0].state["candidate"]["action_proposals"][0]["action_name"],
            "block_url",
        )
        self.assertEqual(result.cost.typesafe_cost_usd, "0.14")

    def test_policy_can_escalate_to_tier_2_and_charge_its_handling_time(self):
        response = make_typesafe_response("review")
        result = self.run_arm(
            typesafe_client=ScriptedTypeSafeClient({response.call_id: response}),
            analyst=ScriptedAnalyst(
                {"review-validation-tier_2": ScriptedResolution(ReviewOutcome.REJECTED, "reject")}
            ),
        )

        self.assertEqual(result.status, "triage_complete")
        self.assertEqual(len(result.experiment_run.review_requests), 1)
        self.assertEqual(result.experiment_run.review_requests[0].analyst_tier, AnalystTier.TIER_2)
        self.assertEqual(result.cost.analyst_cost_usd, "0.004166666666666666666666666667")

    def test_typesafe_sop_context_keeps_effective_requirements_without_markdown(self):
        parent = load_sop_bundle(
            {
                "bundle_id": "sop-parent",
                "version": "1.0",
                "root_document_id": "doc-parent",
                "documents": [
                    {
                        "document_id": "doc-parent",
                        "title": "Approval requirements",
                        "version": "1.0",
                        "content_markdown": "Require analyst approval.",
                    }
                ],
                "requirements": [
                    {
                        "requirement_id": "req-approval",
                        "document_id": "doc-parent",
                        "kind": "approval",
                        "statement": "Require analyst approval.",
                    }
                ],
            }
        )
        parent_ref = ArtifactRef(parent.bundle_id, parent.version, parent.content_hash)
        child = replace(
            parent, bundle_id="sop-child", requirements=(), parent_bundle_ref=parent_ref
        )
        child = replace(child, content_hash=sop_bundle_fingerprint(child))
        resolved = resolve_sop_bundle(child, {parent_ref: parent})
        experiment_input = make_input((TypeSafePlacement.SOP_CHECK,))
        sop_ref = ArtifactRef(child.bundle_id, child.version, child.content_hash)
        scenario = replace(experiment_input.scenario, sop_bundle_ref=sop_ref)
        experiment_input = replace(
            experiment_input,
            scenario=scenario,
            sop_bundle=resolved,
            spec=replace(
                experiment_input.spec,
                sop_bundle_ref=sop_ref,
                scenario_ref=ArtifactRef(
                    scenario.scenario_id, scenario.version, scenario_fingerprint(scenario)
                ),
            ),
        )
        response = make_typesafe_response(call_id="typesafe-sop-check")
        result = self.run_arm(
            experiment_input,
            typesafe_client=ScriptedTypeSafeClient({response.call_id: response}),
        )

        llm_sop = result.model_requests[0].input["sop"]
        typesafe_sop = result.typesafe_requests[0].state["sop"]
        self.assertIn("content_markdown", llm_sop["bundle"]["documents"][0])
        self.assertEqual(llm_sop["requirements"], typesafe_sop["requirements"])
        self.assertEqual(typesafe_sop["requirements"][0]["requirement_id"], "req-approval")
        self.assertEqual(typesafe_sop["bundle"]["bundle_id"], child.bundle_id)
        self.assertEqual(typesafe_sop["bundle"]["content_hash"], child.content_hash)
        self.assertEqual(
            typesafe_sop["inherited_bundle_refs"],
            [{
                "artifact_id": parent.bundle_id,
                "version": parent.version,
                "content_hash": parent.content_hash,
            }],
        )
        self.assertEqual(
            typesafe_sop["bundle"]["documents"][0]["document_id"], "doc-parent"
        )
        self.assertNotIn("content_markdown", typesafe_sop["bundle"]["documents"][0])
        self.assertNotIn("requirements", typesafe_sop["bundle"])
        self.assertNotIn("enrichment_fixtures", result.typesafe_requests[0].state)

    def test_rejects_invalid_configuration_before_provider_calls(self):
        inputs = [make_api_llm_input(), make_input((TypeSafePlacement.SOP_CHECK,))]
        inputs.extend(
            make_input((placement,))
            for placement in (
                TypeSafePlacement.PRIMARY_DECISION,
                TypeSafePlacement.ROUTING,
                TypeSafePlacement.FALLBACK,
            )
        )
        inputs.append(make_input((TypeSafePlacement.VALIDATION, TypeSafePlacement.SOP_CHECK)))
        for experiment_input in inputs:
            with self.subTest(configuration=experiment_input.spec.configuration):
                with self.assertRaises(WorkflowError):
                    self.run_arm(experiment_input)
        self.assertEqual(self.model.calls, [])
        self.assertEqual(self.typesafe.calls, [])

    def test_standalone_entry_point_rejects_combined_configuration(self):
        with self.assertRaisesRegex(WorkflowError, "requires the API_LLM"):
            run_api_llm(make_input(), self.model, MaliciousUrlPolicy(), self.analyst)
        self.assertEqual(self.model.calls, [])

    def test_model_failure_stops_before_typesafe_and_review(self):
        response = replace(
            make_model_response(),
            status=ModelResponseStatus.FAILED,
            normalized_output=None,
            output_text=None,
        )
        result = self.run_arm(model_client=ScriptedModelClient({response.call_id: response}))
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(result.experiment_run.review_requests, ())
        self.assertEqual(self.typesafe.calls, [])
        self.assertEqual(self.policy.calls, [])

    def test_typesafe_failure_or_invalid_answers_cannot_reach_policy(self):
        response = make_typesafe_response()
        invalid_responses = (
            TypeSafeError("TypeSafe request failed with HTTP 429"),
            replace(response, call_id="wrong-call"),
            replace(response, answers={"unexpected": NoulAnswer(0.8)}),
            replace(response, answers={"disposition": NoulAnswer(0.8)}),
            replace(
                response, answers={"disposition": ChoiceAnswer("accept", {"accept": 1.0}, 1.0)}
            ),
        )
        for invalid in invalid_responses:
            with self.subTest(response=invalid):
                result = self.run_arm(typesafe_client=FixedTypeSafeClient(invalid))
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.experiment_run.review_requests, ())
        self.assertEqual(self.policy.calls, [])

    def test_final_judgments_cannot_reference_unavailable_evidence(self):
        class InvalidPolicy:
            def evaluate(self, context):
                return PolicyResult(
                    decision=DecisionRecord(
                        "decision-invalid",
                        "validation-policy",
                        context.evaluated_at,
                        judgments=(
                            Judgment(
                                "judgment-invalid",
                                "disposition",
                                "accept",
                                "validation-policy",
                                context.evaluated_at,
                                evidence_refs=(EvidenceRef("enrichment", "unavailable-evidence"),),
                            ),
                        ),
                    )
                )

        result = self.run_arm(policy=InvalidPolicy())
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "policy_error")
        self.assertEqual(result.experiment_run.action_proposals, ())

    def test_missing_llm_usage_is_retained_as_unknown_cost(self):
        response = replace(make_model_response(), usage=ModelUsage())
        result = self.run_arm(model_client=ScriptedModelClient({response.call_id: response}))

        self.assertEqual(result.cost.llm_cost_usd, "0")
        self.assertEqual(result.cost.unknown_charge_count, 1)
        self.assertEqual(result.cost.typesafe_cost_usd, "0.14")

    def test_callbacks_cannot_rewrite_the_recorded_candidate_or_evidence(self):
        class MutatingQuestions(ValidationQuestions):
            def plan(self, state):
                state["case"]["case_id"] = "changed"
                state["candidate"]["action_proposals"].clear()
                return super().plan(state)

        class MutatingPolicy(DispositionPolicy):
            def evaluate(self, context):
                result = super().evaluate(context)
                context.request.state["candidate"]["action_proposals"].clear()
                context.response.answers.clear()
                return result

        result = self.run_arm(question_planner=MutatingQuestions(), policy=MutatingPolicy())

        self.assertEqual(result.typesafe_requests[0].state["case"]["case_id"], "case-1")
        self.assertEqual(len(result.typesafe_requests[0].state["candidate"]["action_proposals"]), 1)
        self.assertIn("disposition", result.typesafe_responses[0].answers)
        self.assertEqual(result.model_requests[0].input["case"]["case_id"], "case-1")

    def test_measured_latency_is_used_when_simulated_latency_is_zero(self):
        llm = replace(make_model_response(), simulated_latency_ms=0, actual_latency_ms=40)
        typesafe = replace(make_typesafe_response(), simulated_latency_ms=0, actual_latency_ms=10)
        result = self.run_arm(
            model_client=ScriptedModelClient({llm.call_id: llm}),
            typesafe_client=ScriptedTypeSafeClient({typesafe.call_id: typesafe}),
        )

        self.assertEqual(result.stage_spans[1].duration_ms, 40)
        self.assertEqual(result.stage_spans[2].start_offset_ms, 115)
        self.assertEqual(result.stage_spans[2].duration_ms, 10)
        self.assertEqual(result.stage_spans[3].start_offset_ms, 125)

    def test_replay_runs_are_identical(self):
        experiment_input = make_input()
        experiment_input = replace(
            experiment_input,
            spec=replace(
                experiment_input.spec,
                configuration=replace(experiment_input.spec.configuration, mode=RunMode.REPLAY),
            ),
        )

        self.assertEqual(self.run_arm(experiment_input), self.run_arm(experiment_input))


if __name__ == "__main__":
    unittest.main()
