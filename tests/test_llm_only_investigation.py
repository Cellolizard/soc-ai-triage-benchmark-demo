"""Verify resumable LLM-only evidence acquisition through mocked MCP tools."""

import json
import unittest
from dataclasses import replace

from soc_demo.domain import (
    ArtifactRef,
    DecisionAccessPolicy,
    DecisionRecord,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    RunMode,
)
from soc_demo.experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentRunner,
    ScriptedAnalyst,
)
from soc_demo.investigation import InvestigationConfig
from soc_demo.llm_decision import LlmCostModel, timestamp_at
from soc_demo.mcp import McpToolDefinition
from soc_demo.models import (
    ModelRequest,
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    NormalizedJsonOutput,
    ToolCall,
)
from soc_demo.run_capture import capture_run
from soc_demo.scenarios import scenario_fingerprint
from test_llm_only import TIMESTAMP, make_llm_input


TOOL = McpToolDefinition(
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
)


def investigation_config(*, limit=1):
    return InvestigationConfig(
        "llm-mcp-investigation", "1", 0, 0, (),
        max_mcp_tool_calls=limit,
        mcp_tool_definitions=(TOOL,),
    )


class ToolThenDecisionClient:
    """Return one MCP request, then cite only the evidence it returned."""

    version = "scripted-llm-investigation-v1"

    def __init__(
        self, *, calls=None, extra_arguments=None, final_evidence_ref=None,
        include_response_ids=True,
    ):
        self.calls = calls or (
            ("lookup-1", "https://example.invalid/login"),
        )
        self.extra_arguments = extra_arguments or {}
        self.final_evidence_ref = final_evidence_ref
        self.include_response_ids = include_response_ids
        self.requests = []

    def generate(self, request):
        if not isinstance(request, ModelRequest):
            raise TypeError("request must be a ModelRequest value")
        self.requests.append(request)
        round_number = len(self.requests) - 1
        response_id = f"response-{round_number + 1}"
        latency_ms = 15 if round_number == 0 else 20
        received_at = timestamp_at(request.requested_at, latency_ms)
        if round_number == 0:
            response = ModelResponse(
                call_id=request.call_id,
                response_id=response_id if self.include_response_ids else None,
                provider=request.provider,
                model=request.model,
                status=ModelResponseStatus.REQUIRES_ACTION,
                output_text=None,
                normalized_output=None,
                tool_calls=tuple(ToolCall(
                    call_id,
                    "lookup_url_reputation",
                    {"target": target, **self.extra_arguments},
                ) for call_id, target in self.calls),
                usage=ModelUsage(input_tokens=100, output_tokens=10),
                received_at=received_at,
                simulated_latency_ms=latency_ms,
            )
        else:
            attempt_id = self.final_evidence_ref or request.input["tool_results"][0][
                "output"
            ]["attempt_id"]
            output = {
                "judgments": [],
                "evidence_refs": [{
                    "source_type": "event" if self.final_evidence_ref else "enrichment",
                    "reference_id": attempt_id,
                }],
                "action_proposals": [],
                "reviews": [],
                "abstained": False,
                "escalated": False,
            }
            response = ModelResponse(
                call_id=request.call_id,
                response_id=response_id if self.include_response_ids else None,
                provider=request.provider,
                model=request.model,
                status=ModelResponseStatus.COMPLETED,
                output_text=json.dumps(output),
                normalized_output=NormalizedJsonOutput(output, json.dumps(output)),
                tool_calls=(),
                usage=ModelUsage(input_tokens=120, output_tokens=60),
                received_at=received_at,
                simulated_latency_ms=latency_ms,
            )
        return response


class LlmOnlyInvestigationTest(unittest.TestCase):
    def test_live_wall_clock_responses_are_captured_on_the_run_timeline(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        class WallClockClient(ToolThenDecisionClient):
            def generate(self, request):
                response = super().generate(request)
                return replace(
                    response,
                    received_at="2040-01-01T00:00:00+00:00",
                    simulated_latency_ms=0,
                    actual_latency_ms=response.simulated_latency_ms,
                )

        experiment_input = make_llm_input()
        live_configuration = replace(
            experiment_input.spec.configuration, mode=RunMode.LIVE,
        )
        live_spec = replace(experiment_input.spec, configuration=live_configuration)
        experiment_input = replace(experiment_input, spec=live_spec)
        configuration = investigation_config()

        result = run_llm_only_investigation(
            experiment_input, WallClockClient(), ScriptedAnalyst({}), configuration,
        )

        self.assertIsNone(result.failure)
        self.assertEqual(result.investigation.turn_offsets_ms, (0, 90))
        for request, response in zip(result.model_requests, result.model_responses):
            self.assertEqual(
                response.received_at,
                timestamp_at(request.requested_at, response.actual_latency_ms),
            )
        snapshot = capture_run(
            experiment_input, result, investigation_config=configuration,
        )
        self.assertEqual(snapshot.schema_version, 3)

    def test_model_gets_only_completed_mock_evidence_on_the_resumed_turn(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        client = ToolThenDecisionClient()
        configuration = investigation_config()
        result = run_llm_only_investigation(
            experiment_input,
            client,
            ScriptedAnalyst({}),
            configuration,
            cost_model=LlmCostModel(input_cost_per_1k_usd="1", output_cost_per_1k_usd="2"),
        )

        self.assertIsNone(result.failure)
        self.assertEqual(result.status, "triage_complete")
        first, second = client.requests
        self.assertEqual(set(first.input), {"case", "tool_results"})
        self.assertEqual(tuple(tool.name for tool in first.tools), (TOOL.name,))
        self.assertEqual(first.input["tool_results"], [])
        self.assertNotIn("scenario", first.input)
        self.assertNotIn("enrichment_fixtures", first.input)
        self.assertEqual(second.input["previous_call_id"], "llm-decision")
        self.assertEqual(
            second.input["tool_results"][0]["output"]["evidence_status"], "available",
        )
        attempt = result.experiment_run.enrichment_attempts[0]
        self.assertEqual(
            result.experiment_run.decisions[0].evidence_refs[0].reference_id,
            attempt.attempt_id,
        )
        self.assertEqual(result.investigation.turn_offsets_ms, (0, 90))
        self.assertEqual(
            tuple(span.kind for span in result.stage_spans),
            ("llm_call", "mcp_tool", "llm_call"),
        )
        self.assertEqual(result.cost, ExperimentCost(
            enrichment_cost_usd="0.01", llm_cost_usd="0.36",
        ))
        snapshot = capture_run(experiment_input, result, investigation_config=configuration)
        self.assertEqual(snapshot.schema_version, 3)

    def test_idless_model_turns_keep_mcp_links_and_snapshot_validation(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        configuration = investigation_config()
        client = ToolThenDecisionClient(include_response_ids=False)
        result = run_llm_only_investigation(
            experiment_input, client, ScriptedAnalyst({}), configuration,
        )

        self.assertIsNone(result.failure)
        self.assertEqual(client.requests[1].input["previous_call_id"], "llm-decision")
        self.assertIsNone(result.model_responses[0].response_id)
        execution = result.investigation.mcp_tool_executions[0]
        self.assertEqual(execution.model_call_id, "llm-decision")
        self.assertIsNone(execution.response_id)
        snapshot = capture_run(
            experiment_input, result, investigation_config=configuration,
        )
        saved = snapshot.to_dict()["triage_result"]
        self.assertEqual(
            saved["investigation"]["mcp_tool_executions"][0]["model_call_id"],
            "llm-decision",
        )
        self.assertIsNone(saved["model_responses"][0]["response_id"])

    def test_decision_cannot_cite_an_event_outside_the_visible_case(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        scenario = experiment_input.scenario
        original_event = scenario.case.events[0]
        future_event = replace(
            original_event,
            event_id="future-event",
            occurred_at=timestamp_at(TIMESTAMP, 1_000),
        )
        alert = replace(
            scenario.case.alerts[0],
            event_ids=(*scenario.case.alerts[0].event_ids, future_event.event_id),
        )
        case = replace(
            scenario.case,
            alerts=(alert,),
            events=(*scenario.case.events, future_event),
        )
        scenario = replace(scenario, case=case)
        experiment_input = replace(
            experiment_input,
            scenario=scenario,
            spec=replace(experiment_input.spec, scenario_ref=ArtifactRef(
                scenario.scenario_id,
                scenario.version,
                scenario_fingerprint(scenario),
            )),
        )
        client = ToolThenDecisionClient(final_evidence_ref="future-event")

        result = run_llm_only_investigation(
            experiment_input, client, ScriptedAnalyst({}), investigation_config(),
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(
            tuple(item["event_id"] for item in client.requests[0].input["case"]["events"]),
            (original_event.event_id,),
        )
        self.assertEqual(result.experiment_run.decisions, ())
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)

    def test_invalid_mcp_arguments_fail_without_fabricating_an_attempt(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        client = ToolThenDecisionClient(extra_arguments={"unapproved": "value"})
        result = run_llm_only_investigation(
            make_llm_input(), client, ScriptedAnalyst({}), investigation_config(),
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "mcp_tool_error")
        self.assertEqual(result.experiment_run.enrichment_attempts, ())
        self.assertEqual(len(result.model_requests), 1)
        self.assertEqual(result.cost.unknown_charge_count, 1)

    def test_pending_mcp_turn_cannot_also_return_a_decision(self):
        call = ToolCall("lookup-1", TOOL.name, {"target": "https://example.invalid/login"})
        response = ModelResponse(
            call_id="llm-decision",
            response_id="response-1",
            provider="google",
            model="gemini-test",
            status=ModelResponseStatus.REQUIRES_ACTION,
            output_text=None,
            normalized_output=None,
            tool_calls=(call,),
            usage=ModelUsage(),
            received_at=TIMESTAMP,
        )

        with self.assertRaisesRegex(ValueError, "pending MCP calls"):
            DecisionResult(
                decision=DecisionRecord("decision-1", "test", TIMESTAMP),
                model_responses=(response,),
                mcp_tool_calls=(call,),
            )

    def test_tool_batch_over_the_configured_limit_executes_no_partial_lookups(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        client = ToolThenDecisionClient(calls=(
            ("lookup-1", "https://example.invalid/login"),
            ("lookup-2", "https://example.invalid/login"),
        ))
        result = run_llm_only_investigation(
            make_llm_input(),
            client,
            ScriptedAnalyst({}),
            investigation_config(limit=1),
            cost_model=LlmCostModel(input_cost_per_1k_usd="1", output_cost_per_1k_usd="2"),
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "mcp_tool_limit")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(result.experiment_run.enrichment_attempts, ())
        self.assertEqual(result.cost.llm_cost_usd, "0.12")
        self.assertEqual(result.cost.unknown_charge_count, 0)

    def test_tool_batch_runs_in_order_and_resumes_after_all_results(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        scenario = experiment_input.scenario
        second_url = "https://second.example.invalid/login"
        second_fixture = replace(
            scenario.enrichment_fixtures[0],
            fixture_id="fixture-url-2",
            target=second_url,
        )
        scenario = replace(
            scenario,
            enrichment_fixtures=(*scenario.enrichment_fixtures, second_fixture),
        )
        experiment_input = replace(
            experiment_input,
            scenario=scenario,
            spec=replace(experiment_input.spec, scenario_ref=ArtifactRef(
                scenario.scenario_id,
                scenario.version,
                scenario_fingerprint(scenario),
            )),
        )
        client = ToolThenDecisionClient(calls=(
            ("lookup-1", "https://example.invalid/login"),
            ("lookup-2", second_url),
        ))
        result = run_llm_only_investigation(
            experiment_input, client, ScriptedAnalyst({}), investigation_config(limit=2),
        )

        self.assertIsNone(result.failure)
        self.assertEqual(
            [item["tool_call_id"] for item in client.requests[1].input["tool_results"]],
            ["lookup-1", "lookup-2"],
        )
        mcp_spans = [span for span in result.stage_spans if span.kind == "mcp_tool"]
        self.assertEqual([span.start_offset_ms for span in mcp_spans], [15, 90])
        self.assertEqual(client.requests[1].requested_at, timestamp_at(TIMESTAMP, 165))
        self.assertEqual(result.cost.enrichment_cost_usd, "0.02")

    def test_future_observation_is_not_released_to_the_model(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        scenario = experiment_input.scenario
        fixture = replace(
            scenario.enrichment_fixtures[0],
            observed_at=timestamp_at(TIMESTAMP, 5_000),
        )
        scenario = replace(scenario, enrichment_fixtures=(fixture,))
        experiment_input = replace(
            experiment_input,
            scenario=scenario,
            spec=replace(experiment_input.spec, scenario_ref=ArtifactRef(
                scenario.scenario_id,
                scenario.version,
                scenario_fingerprint(scenario),
            )),
        )
        client = ToolThenDecisionClient()

        result = run_llm_only_investigation(
            experiment_input, client, ScriptedAnalyst({}), investigation_config(),
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "mcp_future_observation")
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")

    def test_llm_only_investigation_requires_the_llm_only_arm(self):
        from soc_demo.llm_only_investigation import run_llm_only_investigation

        experiment_input = make_llm_input()
        configuration = replace(
            experiment_input.spec.configuration,
            arm=ExperimentArm.API_ONLY,
            llm_model=None,
            decision_access=DecisionAccessPolicy(
                InitialContext.STRUCTURED_ENRICHMENT,
                EnrichmentAccess.PRECOMPUTED,
            ),
        )
        spec = replace(experiment_input.spec, configuration=configuration)
        experiment_input = replace(experiment_input, spec=spec)

        with self.assertRaisesRegex(ValueError, "LLM_ONLY"):
            run_llm_only_investigation(
                experiment_input, ToolThenDecisionClient(), ScriptedAnalyst({}),
                investigation_config(),
            )

    def test_shared_runner_does_not_expose_mcp_tools_to_api_only_arms(self):
        experiment_input = make_llm_input()
        configuration = replace(
            experiment_input.spec.configuration,
            arm=ExperimentArm.API_ONLY,
            llm_model=None,
            decision_access=DecisionAccessPolicy(
                InitialContext.STRUCTURED_ENRICHMENT,
                EnrichmentAccess.PRECOMPUTED,
            ),
        )
        experiment_input = replace(
            experiment_input,
            spec=replace(experiment_input.spec, configuration=configuration),
        )

        with self.assertRaisesRegex(ValueError, "MCP tools require the LLM_ONLY arm"):
            ExperimentRunner().run(
                experiment_input,
                object(),
                ScriptedAnalyst({}),
                investigation=investigation_config(),
            )


if __name__ == "__main__":
    unittest.main()
