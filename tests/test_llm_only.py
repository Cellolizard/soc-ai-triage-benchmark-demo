import json
import unittest

from soc_demo.domain import (
    CacheMode,
    DecisionAccessPolicy,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    ArtifactRef,
    ModelReference,
    RunConfiguration,
    RunMode,
    ReviewOutcome,
)
from soc_demo.experiment import ExperimentInput, ExperimentSpec
from soc_demo.llm_only import LlmCostModel, run_llm_only
from soc_demo.mcp import McpToolDefinition
from soc_demo.models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from soc_demo.scripted import ScriptedModelClient
from test_workflow import make_cost_model, make_scenario, make_spec
from soc_demo.workflow import ScriptedAnalyst, ScriptedResolution


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def make_llm_input() -> ExperimentInput:
    scenario = make_scenario()
    api_spec = make_spec(scenario)
    configuration = RunConfiguration(
        configuration_id="config-llm-only",
        arm=ExperimentArm.LLM_ONLY,
        mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD,
        seed=7,
        decision_access=DecisionAccessPolicy(
            initial_context=InitialContext.ALERT_AND_CASE,
            enrichment_access=EnrichmentAccess.MCP_TOOLS,
            mcp_tools_enabled=True,
        ),
        llm_model=ModelReference("google", "gemini-test"),
    )
    spec = ExperimentSpec(
        run_id="run-llm-only-1",
        scenario_ref=api_spec.scenario_ref,
        sop_bundle_ref=api_spec.sop_bundle_ref,
        configuration_ref=ArtifactRef(
            "config-llm-only",
            "1.0",
            "hash-config-llm-only",
        ),
        configuration=configuration,
        workflow_version="workflow-v1",
        policy_version="llm-policy-v1",
        started_at=TIMESTAMP,
        analyst_cost_model=make_cost_model(),
    )
    return ExperimentInput(spec=spec, scenario=scenario)


class LlmOnlyTest(unittest.TestCase):
    def test_model_directs_mock_mcp_enrichment_before_final_decision(self) -> None:
        output = {
            "judgments": [],
            "evidence_refs": [],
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
                        {
                            "tier": "tier_1",
                            "queue_delay_ms": 30,
                            "active_handling_time_ms": 40,
                        }
                    ],
                    "proposal_ids": ["proposal-block-url"],
                }
            ],
            "abstained": False,
            "escalated": False,
        }
        client = ScriptedModelClient(
            {
                "llm-decision": ModelResponse(
                    call_id="llm-decision",
                    response_id=None,
                    provider="google",
                    model="gemini-test",
                    status=ModelResponseStatus.REQUIRES_ACTION,
                    output_text=None,
                    normalized_output=None,
                    tool_calls=(
                        ToolCall(
                            "tool-call-1",
                            "lookup_url_reputation",
                            {"target": "https://example.invalid/login"},
                        ),
                    ),
                    usage=ModelUsage(input_tokens=100, output_tokens=10),
                    received_at=TIMESTAMP,
                    simulated_latency_ms=15,
                ),
                "llm-decision-round-1": ModelResponse(
                    call_id="llm-decision-round-1",
                    response_id=None,
                    provider="google",
                    model="gemini-test",
                    status=ModelResponseStatus.COMPLETED,
                    output_text=json.dumps(output),
                    normalized_output=NormalizedJsonOutput(output, json.dumps(output)),
                    tool_calls=(),
                    usage=ModelUsage(input_tokens=120, output_tokens=60),
                    received_at=TIMESTAMP,
                    simulated_latency_ms=20,
                ),
            }
        )
        result = run_llm_only(
            make_llm_input(),
            client,
            (
                McpToolDefinition(
                    name="lookup_url_reputation",
                    description="Look up URL reputation.",
                    parameters={
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                    provider="VirusTotal",
                    operation="url_lookup",
                ),
            ),
            ScriptedAnalyst(
                {
                    "review-block-url-tier_1": ScriptedResolution(
                        ReviewOutcome.APPROVED,
                        "approve",
                    )
                }
            ),
            LlmCostModel(input_cost_per_1k_usd="1", output_cost_per_1k_usd="2"),
        )

        first_request, second_request = client.calls
        self.assertEqual(set(first_request.input), {"case", "tool_results"})
        self.assertEqual(second_request.input["previous_call_id"], "llm-decision")
        self.assertEqual(first_request.input["tool_results"], [])
        self.assertEqual(
            second_request.input["tool_results"][0]["output"]["evidence_status"],
            "available",
        )
        self.assertEqual(len(result.model_requests), 2)
        self.assertEqual(len(result.model_responses), 2)
        self.assertEqual(
            tuple(span.kind for span in result.stage_spans),
            ("llm_call", "mcp_tool", "llm_call", "human_queue", "human_handling"),
        )
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.llm_cost_usd, "0.36")
        self.assertEqual(result.status, "ready_for_action")


if __name__ == "__main__":
    unittest.main()
