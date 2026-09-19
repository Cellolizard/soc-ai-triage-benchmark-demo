import json
import unittest

from soc_demo.api_llm import LlmCostModel, run_api_llm
from soc_demo.domain import (
    ArtifactRef,
    CacheMode,
    DecisionAccessPolicy,
    EvidenceRef,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    ModelReference,
    RunConfiguration,
    RunMode,
    ReviewOutcome,
)
from soc_demo.experiment import ExperimentInput, ExperimentSpec
from soc_demo.models import (
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from soc_demo.scripted import ScriptedModelClient
from soc_demo.workflow import ScriptedAnalyst, ScriptedResolution
from test_workflow import MaliciousUrlPolicy, make_cost_model, make_scenario, make_spec


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def make_api_llm_input() -> ExperimentInput:
    scenario = make_scenario()
    api_spec = make_spec(scenario)
    configuration = RunConfiguration(
        configuration_id="config-api-llm",
        arm=ExperimentArm.API_LLM,
        mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD,
        seed=7,
        decision_access=DecisionAccessPolicy(
            initial_context=InitialContext.STRUCTURED_ENRICHMENT,
            enrichment_access=EnrichmentAccess.PRECOMPUTED,
        ),
        llm_model=ModelReference("google", "gemini-test"),
    )
    spec = ExperimentSpec(
        run_id="run-api-llm-1",
        scenario_ref=api_spec.scenario_ref,
        sop_bundle_ref=api_spec.sop_bundle_ref,
        configuration_ref=ArtifactRef(
            "config-api-llm",
            "1.0",
            "hash-config-api-llm",
        ),
        configuration=configuration,
        workflow_version="workflow-v1",
        policy_version="api-llm-policy-v1",
        started_at=TIMESTAMP,
        analyst_cost_model=make_cost_model(),
    )
    return ExperimentInput(spec=spec, scenario=scenario)


class ApiLlmTest(unittest.TestCase):
    def test_model_receives_structured_enrichment_without_tools(self) -> None:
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
                "api-llm-decision": ModelResponse(
                    call_id="api-llm-decision",
                    response_id=None,
                    provider="google",
                    model="gemini-test",
                    status=ModelResponseStatus.COMPLETED,
                    output_text=json.dumps(output),
                    normalized_output=NormalizedJsonOutput(
                        output,
                        json.dumps(output),
                    ),
                    tool_calls=(),
                    usage=ModelUsage(input_tokens=150, output_tokens=60),
                    received_at=TIMESTAMP,
                    simulated_latency_ms=20,
                )
            }
        )
        result = run_api_llm(
            make_api_llm_input(),
            client,
            MaliciousUrlPolicy(),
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

        request = client.calls[0]
        self.assertEqual(set(request.input), {"case", "enrichment"})
        self.assertEqual(request.tools, ())
        attempt = next(
            item for item in result.experiment_run.enrichment_attempts
            if item.operation == "url_lookup"
        )
        self.assertEqual(
            request.input["enrichment"][attempt.attempt_id]["response"],
            {"reputation": "malicious"},
        )
        self.assertEqual(
            tuple(span.kind for span in result.stage_spans),
            ("enrichment", "llm_call", "human_queue", "human_handling"),
        )
        model_span = next(span for span in result.stage_spans if span.kind == "llm_call")
        self.assertEqual(model_span.stage_id, "api-llm-decision-local")
        self.assertEqual(model_span.record_ids, ("api-llm-decision",))
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.llm_cost_usd, "0.27")
        self.assertEqual(result.status, "ready_for_action")

    def test_model_can_cite_enrichment_ids_exposed_in_its_context(self) -> None:
        class CitingEnrichmentClient:
            def __init__(self):
                self.requests = []

            def generate(self, request):
                self.requests.append(request)
                reference_id = next(iter(request.input["enrichment"]))
                output = {
                    "judgments": [],
                    "evidence_refs": [{
                        "source_type": "enrichment",
                        "reference_id": reference_id,
                    }],
                    "action_proposals": [],
                    "reviews": [],
                    "abstained": False,
                    "escalated": False,
                }
                output_text = json.dumps(output)
                return ModelResponse(
                    call_id=request.call_id,
                    response_id=None,
                    provider=request.provider,
                    model=request.model,
                    status=ModelResponseStatus.COMPLETED,
                    output_text=output_text,
                    normalized_output=NormalizedJsonOutput(output, output_text),
                    tool_calls=(),
                    usage=ModelUsage(input_tokens=10, output_tokens=5),
                    received_at=TIMESTAMP,
                )

        client = CitingEnrichmentClient()
        result = run_api_llm(
            make_api_llm_input(), client, MaliciousUrlPolicy(), ScriptedAnalyst({}),
        )

        self.assertIsNone(result.failure)
        records = client.requests[0].input["enrichment"]
        self.assertTrue(records)
        self.assertTrue(all(
            record_id == record["attempt_id"]
            for record_id, record in records.items()
        ))
        self.assertEqual(
            result.experiment_run.decisions[0].evidence_refs,
            (EvidenceRef("enrichment", next(iter(records))),),
        )

    def test_model_tool_calls_are_rejected_for_api_plus_llm(self) -> None:
        client = ScriptedModelClient(
            {
                "api-llm-decision": ModelResponse(
                    call_id="api-llm-decision",
                    response_id="response-api-llm-tools",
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
                    usage=ModelUsage(input_tokens=10, output_tokens=2),
                    received_at=TIMESTAMP,
                )
            }
        )

        result = run_api_llm(
            make_api_llm_input(),
            client,
            MaliciousUrlPolicy(),
            ScriptedAnalyst({}),
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(result.experiment_run.review_requests, ())


if __name__ == "__main__":
    unittest.main()
