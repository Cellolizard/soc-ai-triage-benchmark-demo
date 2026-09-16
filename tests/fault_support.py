"""Build comparable scripted runs for the fault matrix."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass

from soc_demo.api_contracts import WorkflowSpec
from soc_demo.api_llm import ApiLlmDecisionComponent
from soc_demo.api_llm_typesafe import ApiLlmTypeSafeDecisionComponent
from soc_demo.api_only import ApiOnlyDecisionComponent
from soc_demo.api_typesafe import ApiTypeSafeDecisionComponent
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
from soc_demo.typesafe import NoulAnswer, NoulQuestion, TypeSafeResponse, TypeSafeUsage
from soc_demo.typesafe_decision import TypeSafeCostModel, TypeSafeDecisionStage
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

    def __init__(self, scenario, review_step):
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


class ReviewQuestions:
    def plan(self, state):
        return {"requires_review": NoulQuestion("Does blocking this URL require analyst approval?")}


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
) -> FaultHarness:
    llm_only = arm is ExperimentArm.LLM_ONLY
    placement = (
        TypeSafePlacement.PRIMARY_DECISION
        if arm is ExperimentArm.API_TYPESAFE
        else TypeSafePlacement.VALIDATION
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
    policy = ReviewPolicy(scenario, review_step)
    output = {
        "judgments": [],
        "evidence_refs": [],
        "action_proposals": [to_dict(proposal) for proposal in policy.result.action_proposals],
        "reviews": [to_dict(review) for review in policy.result.review_specs],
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
    typesafe_call = f"typesafe-{placement.value.replace('_', '-')}"
    typesafe = TypeSafeStub(
        {
            typesafe_call: TypeSafeResponse(
                call_id=typesafe_call,
                response_id="typesafe-review",
                model="jev-test",
                answers={"requires_review": NoulAnswer(1.0)},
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
    elif arm is ExperimentArm.API_LLM:
        component = ApiLlmDecisionComponent(model, policy, llm_cost)
    elif arm is ExperimentArm.API_TYPESAFE:
        component = ApiTypeSafeDecisionComponent(
            typesafe, policy, ReviewQuestions(), policy, typesafe_cost
        )
    else:
        component = ApiLlmTypeSafeDecisionComponent(
            ApiLlmDecisionComponent(model, policy, llm_cost),
            TypeSafeDecisionStage(typesafe, ReviewQuestions(), typesafe_cost),
            policy,
        )
    return FaultHarness(
        ExperimentInput(spec, scenario), component, model, typesafe, AnalystStub(outcome), policy
    )
