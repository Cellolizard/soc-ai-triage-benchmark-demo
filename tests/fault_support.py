"""Build comparable scripted runs for the fault matrix."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace

from soc_demo.api_contracts import WorkflowSpec
from soc_demo.api_llm import ApiLlmDecisionComponent
from soc_demo.api_only import ApiOnlyDecisionComponent
from soc_demo.decision_contracts import DecisionContract, DecisionQuestion
from soc_demo.decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
from soc_demo.domain import (
    ActionProposal,
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    CacheMode,
    DecisionAccessPolicy,
    DecisionRecord,
    EnrichmentAccess,
    EnrichmentAttempt,
    EvidenceRef,
    ExperimentArm,
    InitialContext,
    Judgment,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    Scenario,
    TypeSafePlacement,
    to_dict,
    to_json,
)
from soc_demo.enrichment_plan import EnrichmentStep
from soc_demo.experiment import (
    DecisionComponent,
    ExperimentInput,
    ExperimentRunner,
    ExperimentSpec,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
    TriageResult,
)
from soc_demo.routed_decision import RoutedDecisionComponent
from soc_demo.llm_decision import LlmCostModel
from soc_demo.llm_only import LlmOnlyDecisionComponent
from soc_demo.mcp import McpToolDefinition
from soc_demo.models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.typesafe import ChoiceAnswer, TypeSafeResponse, TypeSafeUsage
from soc_demo.typesafe_decision import (
    ContractQuestionPlanner,
    TypeSafeCostModel,
    TypeSafeDecisionStage,
)
from test_workflow import TIMESTAMP, make_cost_model


LLM_ARMS = {ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}
TYPESAFE_ARMS = {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}


class ModelStub:
    version = "fault-model-v1"

    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = []

    def generate(self, request):
        self.calls.append(deepcopy(request))
        response = self.responses[request.call_id]
        if isinstance(response, Exception):
            raise response
        return deepcopy(response)


class TypeSafeStub:
    version = "fault-typesafe-v1"

    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = []

    def evaluate(self, request):
        self.calls.append(deepcopy(request))
        response = self.responses[request.call_id]
        if isinstance(response, Exception):
            raise response
        return deepcopy(response)


class AnalystStub:
    version = "fault-analyst-v1"

    def __init__(self, outcome):
        self.calls = []
        self.delegate = ScriptedAnalyst(
            {"review-url-tier_1": ScriptedResolution(outcome, outcome.value)}
        )

    def resolve(self, request):
        self.calls.append(deepcopy(request))
        return self.delegate.resolve(request)


class ReviewPolicy:
    """Propose a fixed approval-required action to exercise review controls."""

    def __init__(self, scenario, review_step, decision_contract):
        self.steps = tuple(
            EnrichmentStep(fixture.fixture_id, fixture.provider, fixture.operation, fixture.target)
            for fixture in scenario.enrichment_fixtures
        )
        proposal = ActionProposal(
            proposal_id="proposal-block-url",
            action_name="block_url",
            target=scenario.enrichment_fixtures[0].target,
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by="fault-policy",
            created_at=TIMESTAMP,
            evidence_refs=(EvidenceRef("case", scenario.case.case_id),),
        )
        self.result = PolicyResult(
            decision=DecisionRecord(
                decision_id="decision-fault",
                component="fault-policy",
                created_at=TIMESTAMP,
                judgments=tuple(
                    Judgment(
                        f"api-{question.question_id}",
                        question.question_id,
                        "required" if "required" in question.choices
                        else question.uncertain_value,
                        "fault-policy",
                        TIMESTAMP,
                    )
                    for question in decision_contract.questions
                ),
                proposed_action_ids=(proposal.proposal_id,),
            ),
            action_proposals=(proposal,),
            review_specs=(
                ReviewSpec(
                    review_id="review-url",
                    reason="Require analyst approval before blocking the URL.",
                    permitted_responses=tuple(outcome.value for outcome in ReviewOutcome),
                    steps=(review_step,),
                    proposal_ids=(proposal.proposal_id,),
                ),
            ),
        )
        self.calls = []

    def plan(self, case):
        return self.steps

    def evaluate(self, context):
        self.calls.append(deepcopy(context))
        return deepcopy(self.result)


class RoutedReviewPolicy:
    """Adapt the fault policy to the shared routed decision contract."""

    def __init__(self, policy, contract, question_ids):
        self.policy = policy
        self.questions = {question.question_id: question for question in contract.questions}
        self.question_ids = tuple(question_ids)

    def evaluate(self, context):
        judgments = tuple(
            Judgment(
                judgment_id=f"api-{question_id}",
                question_id=question_id,
                value=(
                    "required"
                    if self.policy.result.review_specs
                    and "required" in self.questions[question_id].choices
                    else next(
                        (
                            choice for choice in ("not_required", self.questions[question_id]
                                                  .uncertain_value)
                            if choice in self.questions[question_id].choices
                        ),
                        self.questions[question_id].uncertain_value,
                    )
                ),
                component="fault-policy",
                created_at=context.logical_time or TIMESTAMP,
            )
            for question_id in self.question_ids
        )
        return PolicyResult(
            DecisionRecord(
                decision_id="decision-fault-api-assessment",
                component="fault-policy",
                created_at=context.logical_time or TIMESTAMP,
                judgments=judgments,
            )
        )

    def finalize_routed(self, decision, context):
        result = self.policy.evaluate(context)
        finalized = replace(
            result.decision,
            decision_id=decision.decision_id,
            created_at=decision.created_at,
            judgments=decision.judgments,
            evidence_refs=decision.evidence_refs,
            abstained=decision.abstained,
            escalated=decision.escalated,
        )
        return PolicyResult(finalized, result.action_proposals, result.review_specs)


@dataclass
class FaultHarness:
    experiment_input: ExperimentInput
    component: DecisionComponent
    model: ModelStub
    typesafe: TypeSafeStub
    analyst: AnalystStub
    policy: ReviewPolicy

    def run(self) -> TriageResult:
        return ExperimentRunner().run(self.experiment_input, self.component, self.analyst)


def make_harness(
    arm: ExperimentArm,
    scenario: Scenario,
    *,
    outcome: ReviewOutcome = ReviewOutcome.REJECTED,
    mode: RunMode = RunMode.MOCK,
    measured_latency: bool = False,
    cache_seed: tuple[EnrichmentAttempt, ...] = (),
    decision_contract: DecisionContract | None = None,
) -> FaultHarness:
    llm_only = arm is ExperimentArm.LLM_ONLY
    placement = TypeSafePlacement.ROUTING
    contract = decision_contract or DecisionContract(
        "fault-review-contract",
        "1",
        "Determine whether the response requires analyst review.",
        (
            DecisionQuestion(
                "review_disposition",
                "Does this response require analyst review?",
                {
                    "required": "The response requires analyst review.",
                    "not_required": "No analyst review is required.",
                    "unknown": "The evidence cannot determine review need.",
                },
                "unknown",
            ),
        ),
    )
    routed_executors = {
        ExperimentArm.API_LLM: (DecisionExecutor.LLM, (DecisionExecutor.API_AUTOMATION,)),
        ExperimentArm.API_TYPESAFE: (
            DecisionExecutor.TYPESAFE,
            (DecisionExecutor.API_AUTOMATION,),
        ),
        ExperimentArm.API_LLM_TYPESAFE: (
            DecisionExecutor.API_AUTOMATION,
            (DecisionExecutor.LLM, DecisionExecutor.TYPESAFE),
        ),
    }
    routing_plan = None
    if arm in routed_executors:
        primary, comparisons = routed_executors[arm]
        routing_plan = TaskRoutingPlan(
            "fault-routing-v1",
            tuple(
                DecisionTaskRoute(question.question_id, primary, comparisons)
                for question in contract.questions
            ),
        )
    configuration = RunConfiguration(
        configuration_id=f"config-fault-{arm.value}",
        arm=arm,
        mode=mode,
        cache_mode=CacheMode.WARM if cache_seed else CacheMode.COLD,
        seed=7,
        decision_access=DecisionAccessPolicy(
            initial_context=(
                InitialContext.ALERT_AND_CASE if llm_only else InitialContext.STRUCTURED_ENRICHMENT
            ),
            enrichment_access=(
                EnrichmentAccess.MCP_TOOLS if llm_only else EnrichmentAccess.PRECOMPUTED
            ),
            mcp_tools_enabled=llm_only,
        ),
        llm_model=ModelReference("google", "gemini-test") if arm in LLM_ARMS else None,
        typesafe_model=ModelReference("typesafe", "jev-test") if arm in TYPESAFE_ARMS else None,
        typesafe_placements=(placement,) if arm in TYPESAFE_ARMS else (),
        settings=(
            {"decision_routing": routing_plan.as_input()}
            if routing_plan is not None else {}
        ),
    )
    spec_type = WorkflowSpec if arm is ExperimentArm.API_ONLY else ExperimentSpec
    spec = spec_type(
        run_id=f"run-fault-{arm.value}",
        scenario_ref=ArtifactRef(
            scenario.scenario_id, scenario.version, scenario_fingerprint(scenario)
        ),
        sop_bundle_ref=scenario.sop_bundle_ref,
        configuration_ref=ArtifactRef(
            configuration.configuration_id,
            "1.0",
            hashlib.sha256(to_json(configuration).encode("utf-8")).hexdigest(),
        ),
        configuration=configuration,
        workflow_version="fault-workflow-v1",
        policy_version="fault-policy-v1",
        started_at=TIMESTAMP,
        analyst_cost_model=make_cost_model(),
        cache_seed=cache_seed,
        cache_latency_ms=2,
    )
    review_step = (
        ReviewStep(AnalystTier.TIER_1, 1000, 0)
        if outcome is ReviewOutcome.EXPIRED
        else ReviewStep(AnalystTier.TIER_1, 20, 40)
    )
    policy = ReviewPolicy(scenario, review_step, contract)
    output = {
        "judgments": [
            {
                "question_id": question.question_id,
                "value": (
                    "required" if "required" in question.choices
                    else next(iter(question.choices))
                ),
                "component": "fault-model",
            }
            for question in contract.questions
        ] if arm in LLM_ARMS else [],
        "evidence_refs": [],
        "action_proposals": (
            [to_dict(proposal) for proposal in policy.result.action_proposals]
            if llm_only else []
        ),
        "reviews": (
            [to_dict(review) for review in policy.result.review_specs]
            if llm_only else []
        ),
        "abstained": False,
        "escalated": False,
    }
    decision_call = "llm-decision-round-1" if llm_only else "api-llm-decision"
    decision_response = ModelResponse(
        call_id=decision_call,
        response_id="model-decision",
        provider="google",
        model="gemini-test",
        status=ModelResponseStatus.COMPLETED,
        output_text=json.dumps(output),
        normalized_output=NormalizedJsonOutput(output, json.dumps(output)),
        tool_calls=(),
        usage=ModelUsage(input_tokens=100, output_tokens=20),
        received_at=TIMESTAMP,
        simulated_latency_ms=0 if measured_latency else 10,
        actual_latency_ms=10 if measured_latency else None,
    )
    responses = {decision_call: decision_response}
    tools = tuple(
        McpToolDefinition(
            name=f"lookup_{fixture.operation}",
            description=f"Look up {fixture.operation} evidence.",
            parameters={"type": "object", "properties": {"target": {"type": "string"}}},
            provider=fixture.provider,
            operation=fixture.operation,
        )
        for fixture in scenario.enrichment_fixtures
    )
    if llm_only:
        responses["llm-decision"] = ModelResponse(
            call_id="llm-decision",
            response_id="model-tool-selection",
            provider="google",
            model="gemini-test",
            status=ModelResponseStatus.REQUIRES_ACTION,
            output_text=None,
            normalized_output=None,
            tool_calls=tuple(
                ToolCall(f"tool-{index}", tool.name, {"target": fixture.target})
                for index, (tool, fixture) in enumerate(zip(tools, scenario.enrichment_fixtures))
            ),
            usage=ModelUsage(input_tokens=10, output_tokens=2),
            received_at=TIMESTAMP,
            simulated_latency_ms=0 if measured_latency else 5,
            actual_latency_ms=5 if measured_latency else None,
        )
    model = ModelStub(responses)
    typesafe_call = "typesafe-validation"
    typesafe_answers = {
        question.question_id: ChoiceAnswer(
            "required" if "required" in question.choices
            else next(iter(question.choices)),
            {
                choice: float(choice == (
                    "required" if "required" in question.choices
                    else next(iter(question.choices))
                ))
                for choice in question.choices
            },
            1.0,
        )
        for question in contract.questions
    }
    typesafe = TypeSafeStub(
        {
            typesafe_call: TypeSafeResponse(
                call_id=typesafe_call,
                response_id="typesafe-review",
                model="jev-test",
                answers=typesafe_answers,
                usage=TypeSafeUsage(input_tokens=50, output_tokens=10),
                received_at=TIMESTAMP,
                simulated_latency_ms=0 if measured_latency else 3,
                actual_latency_ms=3 if measured_latency else None,
            )
        }
    )
    llm_cost = LlmCostModel("1", "2")
    typesafe_cost = TypeSafeCostModel("1", "2")
    if arm is ExperimentArm.API_ONLY:
        component = ApiOnlyDecisionComponent(policy)
    elif arm is ExperimentArm.LLM_ONLY:
        component = LlmOnlyDecisionComponent(model, tools, llm_cost)
    else:
        question_ids = routing_plan.question_ids_for(
            DecisionExecutor.API_AUTOMATION,
            include_comparisons=True,
        )
        component = RoutedDecisionComponent(
            arm=arm,
            enrichment_planner=policy,
            routing_plan=routing_plan,
            api_policy=RoutedReviewPolicy(policy, contract, question_ids),
            policy_latency_ms=0,
            llm_component=(
                ApiLlmDecisionComponent(model, policy, llm_cost)
                if arm in LLM_ARMS else None
            ),
            typesafe_stage=(
                TypeSafeDecisionStage(
                    typesafe,
                    ContractQuestionPlanner(contract),
                    typesafe_cost,
                )
                if arm in TYPESAFE_ARMS else None
            ),
            llm_call_id="api-llm-decision",
            typesafe_call_id=typesafe_call,
        )
    experiment_input = ExperimentInput(
        spec,
        scenario,
        decision_contract=contract,
    )
    return FaultHarness(
        experiment_input, component, model, typesafe, AnalystStub(outcome), policy
    )
