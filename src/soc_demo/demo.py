"""Run a scripted phishing case across the five triage architectures."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from .api_contracts import WorkflowSpec
from .api_llm import ApiLlmDecisionComponent
from .api_llm_typesafe import ApiLlmTypeSafeDecisionComponent
from .api_only import ApiOnlyDecisionComponent
from .api_typesafe import ApiTypeSafeDecisionComponent
from .comparison import compare_runs
from .comparison_records import ComparisonPair, ComparisonReport
from .demo_phishing import (
    PHISHING_TIMESTAMP,
    PhishingPolicy,
    PhishingQuestions,
    PhishingTypeSafePolicy,
    PhishingValidationPolicy,
    load_phishing_example,
)
from .domain import (
    AnalystTier,
    ArtifactRef,
    CacheMode,
    DecisionAccessPolicy,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    Scenario,
    SchemaError,
    TypeSafePlacement,
    to_json,
)
from .experiment import (
    AnalystCostModel,
    AnalystRate,
    DecisionComponent,
    ExperimentInput,
    ExperimentRunner,
    ExperimentSpec,
    ScriptedAnalyst,
    ScriptedResolution,
)
from .investigation import InvestigationConfig, ResumableDecisionComponent
from .llm_decision import LlmCostModel, timestamp_at
from .llm_only_investigation import LlmOnlyInvestigationComponent
from .mcp import McpToolDefinition
from .models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from .run_capture import capture_run
from .scenarios import scenario_fingerprint
from .scripted import ScriptedModelClient
from .sqlite_runs import SqliteRunStore
from .typesafe import NoulAnswer, ScriptedTypeSafeClient, TypeSafeResponse, TypeSafeUsage
from .typesafe_decision import TypeSafeCostModel, TypeSafeDecisionStage


DEMO_VERSION = "phishing-demo-v1"
_LLM_MODEL = ModelReference("google", "gemini-scripted", DEMO_VERSION)
_TYPESAFE_MODEL = ModelReference("typesafe", "jev-scripted", DEMO_VERSION)
_MODEL_LATENCY_MS = 100
_INPUT_TOKENS = 100
_OUTPUT_TOKENS = 20
_INPUT_RATE = "0.001"
_OUTPUT_RATE = "0.002"
_LLM_ARMS = {ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}
_TYPESAFE_ARMS = {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}


@dataclass(frozen=True, slots=True)
class DemoReport:
    """Identify scripted assumptions alongside the saved-run comparison."""

    run_group: str
    assumptions: dict[str, Any]
    comparison: ComparisonReport
    demo_version: str = DEMO_VERSION
    measurement_basis: str = "scripted_mock"
    limitations: tuple[str, ...] = (
        "Provider responses, token counts, latencies, prices, and analyst behavior are synthetic.",
        "All arms use the same approval gate; no response action is executed.",
        "Results do not measure model accuracy, SOP compliance, or real-world performance.",
        "Changing the run group repeats the same fixture, not an independent research sample.",
    )


def run_demo(store: SqliteRunStore, *, run_group: str = DEMO_VERSION) -> DemoReport:
    """Save one mock run per arm and compare the saved runs with API-only."""
    if not isinstance(run_group, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_group
    ):
        raise SchemaError("Run group must use 1 to 64 letters, digits, hyphens, or underscores")
    scenario, sop_bundle = load_phishing_example()
    policy = PhishingPolicy(sop_bundle)
    analyst_cost = AnalystCostModel(
        rates=(
            AnalystRate(AnalystTier.TIER_1, "104000", "2080"),
            AnalystRate(AnalystTier.TIER_2, "156000", "2080"),
            AnalystRate(AnalystTier.TIER_3, "208000", "2080"),
        ),
        version=DEMO_VERSION,
    )
    output = policy.scripted_output(scenario.case)
    assumptions = _assumptions(scenario, output, analyst_cost)
    analyst = ScriptedAnalyst(
        {
            f"{review['review_id']}-{step['tier']}": ScriptedResolution(
                ReviewOutcome.APPROVED, "approve"
            )
            for review in output["reviews"]
            for step in review["steps"]
        },
        version=DEMO_VERSION,
    )
    snapshots = []
    for arm in ExperimentArm:
        investigation = _llm_investigation(scenario) if arm is ExperimentArm.LLM_ONLY else None
        configuration = _configuration(arm, assumptions)
        spec_type = WorkflowSpec if arm is ExperimentArm.API_ONLY else ExperimentSpec
        spec = spec_type(
            run_id=f"{run_group}-{arm.value}",
            scenario_ref=ArtifactRef(
                scenario.scenario_id, scenario.version, scenario_fingerprint(scenario)
            ),
            sop_bundle_ref=scenario.sop_bundle_ref,
            configuration_ref=ArtifactRef(
                configuration.configuration_id,
                DEMO_VERSION,
                hashlib.sha256(to_json(configuration).encode("utf-8")).hexdigest(),
            ),
            configuration=configuration,
            workflow_version=DEMO_VERSION,
            policy_version=DEMO_VERSION,
            started_at=PHISHING_TIMESTAMP,
            analyst_cost_model=analyst_cost,
        )
        experiment_input = ExperimentInput(spec, scenario, sop_bundle)
        result = ExperimentRunner().run(
            experiment_input, _component(experiment_input, policy, output), analyst,
            investigation=investigation,
        )
        snapshots.append(capture_run(
            experiment_input, result, investigation_config=investigation,
        ))
    store.save_many(snapshots)
    pair = ComparisonPair(run_group, tuple(snapshot.summary.run_id for snapshot in snapshots))
    comparison = compare_runs(store, (pair,), baseline_arm=ExperimentArm.API_ONLY)
    return DemoReport(run_group, assumptions, comparison)


def _assumptions(
    scenario: Scenario, output: dict[str, Any], analyst_cost: AnalystCostModel
) -> dict[str, Any]:
    return {
        "basis": "illustrative_synthetic_values",
        "model_call": {
            "simulated_latency_ms": _MODEL_LATENCY_MS,
            "input_tokens": _INPUT_TOKENS,
            "output_tokens": _OUTPUT_TOKENS,
            "input_cost_per_1k_usd": _INPUT_RATE,
            "output_cost_per_1k_usd": _OUTPUT_RATE,
            "applies_to": ["llm", "typesafe"],
        },
        "enrichment": [
            {
                "fixture_id": fixture.fixture_id,
                "modeled_latency_ms": fixture.modeled_latency_ms,
                "cost_usd": str(fixture.cost_usd),
            }
            for fixture in scenario.enrichment_fixtures
        ],
        "analyst_rates": [
            {
                "tier": rate.tier.value,
                "annual_loaded_cost_usd": str(rate.annual_loaded_cost_usd),
                "annual_workable_hours": str(rate.annual_workable_hours),
            }
            for rate in analyst_cost.rates
        ],
        "reviews": output["reviews"],
        "analyst_outcome": "approved",
        "policy_latency_ms": 0,
        "clock": "fixed_logical_time",
    }


def _configuration(arm: ExperimentArm, assumptions: dict[str, Any]) -> RunConfiguration:
    llm_only = arm is ExperimentArm.LLM_ONLY
    placements = ()
    if arm is ExperimentArm.API_TYPESAFE:
        placements = (TypeSafePlacement.PRIMARY_DECISION,)
    elif arm is ExperimentArm.API_LLM_TYPESAFE:
        placements = (TypeSafePlacement.SOP_CHECK,)
    return RunConfiguration(
        configuration_id=f"{DEMO_VERSION}-{arm.value}",
        arm=arm,
        mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD,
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
        llm_model=_LLM_MODEL if arm in _LLM_ARMS else None,
        typesafe_model=_TYPESAFE_MODEL if arm in _TYPESAFE_ARMS else None,
        typesafe_placements=placements,
        settings={"demo_version": DEMO_VERSION, "assumptions": assumptions},
    )


def _llm_investigation(scenario: Scenario) -> InvestigationConfig:
    definitions = _mcp_tool_definitions(scenario)
    if not definitions:
        raise SchemaError("The resumable LLM demo requires enrichment fixtures")
    return InvestigationConfig(
        configuration_id=f"{DEMO_VERSION}-llm-investigation",
        version="1",
        max_human_tasks=0,
        max_task_timeout_ms=0,
        scripts=(),
        max_mcp_tool_calls=len(definitions),
        mcp_tool_definitions=definitions,
    )


def _component(
    experiment_input: ExperimentInput, policy: PhishingPolicy, output: dict[str, Any]
) -> DecisionComponent | ResumableDecisionComponent:
    arm = experiment_input.spec.configuration.arm
    if arm is ExperimentArm.API_ONLY:
        return ApiOnlyDecisionComponent(policy)
    typesafe_cost = TypeSafeCostModel(_INPUT_RATE, _OUTPUT_RATE)
    if arm is ExperimentArm.API_TYPESAFE:
        return ApiTypeSafeDecisionComponent(
            _typesafe_client(experiment_input), policy, PhishingQuestions(),
            PhishingTypeSafePolicy(policy), typesafe_cost,
        )
    model_client = _model_client(experiment_input, output)
    model_cost = LlmCostModel(_INPUT_RATE, _OUTPUT_RATE)
    if arm is ExperimentArm.LLM_ONLY:
        return LlmOnlyInvestigationComponent(
            model_client,
            experiment_input.spec.configuration.llm_model,
            experiment_input.spec.configuration.mode,
            model_cost,
        )
    llm_component = ApiLlmDecisionComponent(model_client, policy, model_cost)
    if arm is ExperimentArm.API_LLM:
        return llm_component
    return ApiLlmTypeSafeDecisionComponent(
        llm_component,
        TypeSafeDecisionStage(
            _typesafe_client(experiment_input), PhishingQuestions(), typesafe_cost
        ),
        PhishingValidationPolicy(policy),
    )


def _mcp_tool_definitions(scenario: Scenario) -> tuple[McpToolDefinition, ...]:
    return tuple(
        McpToolDefinition(
            name=f"lookup_{fixture.operation}",
            description=f"Look up synthetic {fixture.operation.replace('_', ' ')} evidence.",
            parameters={
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
                "additionalProperties": False,
            },
            provider=fixture.provider,
            operation=fixture.operation,
        )
        for fixture in scenario.enrichment_fixtures
    )


def _model_client(
    experiment_input: ExperimentInput, output: dict[str, Any]
) -> ScriptedModelClient:
    llm_only = experiment_input.spec.configuration.arm is ExperimentArm.LLM_ONLY
    enrichment_ms = sum(
        fixture.modeled_latency_ms for fixture in experiment_input.scenario.enrichment_fixtures
    )
    call_id = "llm-decision-round-1" if llm_only else "api-llm-decision"
    decision_received_at = timestamp_at(
        PHISHING_TIMESTAMP, enrichment_ms + _MODEL_LATENCY_MS * (2 if llm_only else 1),
    )
    if llm_only:
        output = {
            **output,
            "judgments": [
                {**judgment, "created_at": decision_received_at}
                for judgment in output["judgments"]
            ],
        }
    output_text = json.dumps(output, sort_keys=True)
    responses = {
        call_id: ModelResponse(
            call_id=call_id,
            response_id="scripted-phishing-decision",
            provider=_LLM_MODEL.provider,
            model=_LLM_MODEL.model,
            status=ModelResponseStatus.COMPLETED,
            output_text=output_text,
            normalized_output=NormalizedJsonOutput(output, output_text),
            tool_calls=(),
            usage=ModelUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS),
            received_at=decision_received_at,
            simulated_latency_ms=_MODEL_LATENCY_MS,
        )
    }
    if llm_only:
        responses["llm-decision"] = ModelResponse(
            call_id="llm-decision",
            response_id="scripted-phishing-tools",
            provider=_LLM_MODEL.provider,
            model=_LLM_MODEL.model,
            status=ModelResponseStatus.REQUIRES_ACTION,
            output_text=None,
            normalized_output=None,
            tool_calls=tuple(
                ToolCall(
                    f"lookup-{index}", f"lookup_{fixture.operation}", {"target": fixture.target}
                )
                for index, fixture in enumerate(experiment_input.scenario.enrichment_fixtures)
            ),
            usage=ModelUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS),
            received_at=timestamp_at(PHISHING_TIMESTAMP, _MODEL_LATENCY_MS),
            simulated_latency_ms=_MODEL_LATENCY_MS,
        )
    return ScriptedModelClient(responses, version=DEMO_VERSION)


def _typesafe_client(experiment_input: ExperimentInput) -> ScriptedTypeSafeClient:
    primary = experiment_input.spec.configuration.arm is ExperimentArm.API_TYPESAFE
    call_id = "typesafe-primary-decision" if primary else "typesafe-sop-check"
    enrichment_ms = sum(
        fixture.modeled_latency_ms for fixture in experiment_input.scenario.enrichment_fixtures
    )
    return ScriptedTypeSafeClient(
        {
            call_id: TypeSafeResponse(
                call_id=call_id,
                response_id="scripted-phishing-typesafe",
                model=_TYPESAFE_MODEL.model,
                answers={"is_malicious" if primary else "sop_compliant": NoulAnswer(1)},
                usage=TypeSafeUsage(input_tokens=_INPUT_TOKENS, output_tokens=_OUTPUT_TOKENS),
                received_at=timestamp_at(
                    PHISHING_TIMESTAMP,
                    enrichment_ms + _MODEL_LATENCY_MS * (1 if primary else 2),
                ),
                simulated_latency_ms=_MODEL_LATENCY_MS,
            )
        },
        version=DEMO_VERSION,
    )
