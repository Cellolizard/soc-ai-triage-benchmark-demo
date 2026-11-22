"""Verify shared SOC routes, SOP inputs, and outcomes across decision providers."""

import json
import unittest
from pathlib import Path

from soc_demo.decision_models import (
    ChoiceAnswer,
    DecisionProviderError,
    DecisionResponse,
    DecisionService,
    DecisionUsage,
)
from soc_demo.domain import ExperimentArm, RunMode
from soc_demo.live_providers import create_live_provider_clients
from soc_demo.llm_decision import timestamp_at
from soc_demo.models import ModelError
from soc_demo.run_capture import capture_run
from soc_demo.scenario_profiles import load_corpus_profile

ROOT = Path(__file__).parents[1]
PROFILES = (
    "phishing-mock-v4.json",
    "endpoint-malware-mock-v3.json",
    "compromised-cloud-workload-mock-v2.json",
    "insider-risk-mock-v2.json",
    "dlp-exfiltration-mock-v2.json",
)


class DecisionOracle:
    version = "synthetic-decision-oracle"

    def __init__(self, findings):
        self.findings = findings
        self.calls = []

    def evaluate(self, request):
        self.calls.append(request)
        answers = {}
        for name, question in request.questions.items():
            choice = self.findings.get(name, {}).get("value", next(iter(question.criteria)))
            answers[name] = ChoiceAnswer(
                choice,
                {key: float(key == choice) for key in question.criteria},
                1,
            )
        return DecisionResponse(
            call_id=request.call_id,
            service=request.service,
            requested_model=request.requested_model,
            received_at=timestamp_at(request.requested_at, 13),
            answers=answers,
            usage=DecisionUsage(input_tokens=1000, output_tokens=0),
            simulated_latency_ms=13,
        )


class DecisionRoutesTest(unittest.TestCase):
    def test_google_variants_use_the_existing_tasks_and_family_outcomes(self):
        for filename in PROFILES:
            profile = load_corpus_profile(ROOT / "profiles/frontier-bank" / filename)
            for entry in profile.entries:
                for arm, source in (
                    (ExperimentArm.API_GEMINI_DECISION, ExperimentArm.API_TYPESAFE),
                    (ExperimentArm.API_LLM_GEMINI_DECISION, ExperimentArm.API_LLM_TYPESAFE),
                ):
                    with self.subTest(
                        profile=filename, scenario=entry.scenario.scenario_id, arm=arm.value
                    ):
                        source_input = profile.factories[source](entry)
                        script = profile.assembly.typesafe_client_for(source_input).script
                        oracle = DecisionOracle(script["routed"]["typesafe"])
                        clients = create_live_provider_clients(
                            (arm,),
                            2 if arm is ExperimentArm.API_LLM_GEMINI_DECISION else 1,
                            environ={
                                "GEMINI_API_KEY": "synthetic",
                                "GEMINI_MODEL": "test-generation",
                                "GEMINI_MAX_OUTPUT_TOKENS": "1024",
                                "GEMINI_INPUT_COST_PER_1K_USD": "0",
                                "GEMINI_OUTPUT_COST_PER_1K_USD": "0",
                            },
                        )
                        clients.decision_client_override = lambda item: oracle
                        clients.model_client_override = lambda item: (
                            profile.assembly.model_client_for(
                                profile.factories[ExperimentArm.API_LLM_TYPESAFE](entry),
                            )
                        )
                        (run,) = profile.with_live_provider_clients(clients).run(
                            scenario_ids=(entry.scenario.scenario_id,),
                            arms=(arm,),
                            mode=RunMode.LIVE,
                            run_group="decision-routing-test",
                        )
                        (reference,) = profile.run(
                            scenario_ids=(entry.scenario.scenario_id,),
                            arms=(source,),
                        )
                        self.assertIsNone(run.triage_result.failure)
                        self.assertEqual(
                            clients.budget.calls,
                            2 if arm is ExperimentArm.API_LLM_GEMINI_DECISION else 1,
                        )
                        (call,) = oracle.calls
                        expected = tuple(
                            route["question_id"]
                            for route in source_input.spec.configuration.settings[
                                "decision_routing"
                            ]["routes"]
                            if route["primary_executor"] == "typesafe"
                            or "typesafe" in route["comparison_executors"]
                        )
                        self.assertEqual(tuple(call.questions), expected)
                        self.assertEqual(
                            call.state["sop"],
                            json.loads(
                                json.dumps(
                                    capture_run(
                                        reference.experiment_input,
                                        reference.triage_result,
                                        reference.action_result,
                                    ).to_dict()["experiment_input"]["sop_bundle"],
                                )
                            ),
                        )
                        self.assertNotIn("ground_truth", call.state)
                        self.assertNotIn("analyst_responses", json.dumps(call.state))
                        actual_values = [
                            (item.question_id, item.value)
                            for item in run.triage_result.experiment_run.decisions[0].judgments
                        ]
                        expected_values = [
                            (item.question_id, item.value)
                            for item in reference.triage_result.experiment_run.decisions[
                                0
                            ].judgments
                        ]
                        self.assertEqual(actual_values, expected_values)
                        self.assertEqual(run.triage_result.status, reference.triage_result.status)
                        self.assertEqual(
                            [
                                (gate.proposal.action_name, gate.outcome)
                                for gate in run.triage_result.experiment_run.action_gate_decisions
                            ],
                            [
                                (gate.proposal.action_name, gate.outcome)
                                for gate in reference.triage_result.experiment_run.action_gate_decisions
                            ],
                        )
                        snapshot = capture_run(
                            run.experiment_input, run.triage_result, run.action_result
                        )
                        self.assertEqual(snapshot.schema_version, 7)
                        self.assertEqual(len(run.triage_result.decision_calls), 1)
                        self.assertFalse(run.triage_result.typesafe_requests)
                        self.assertFalse(run.triage_result.typesafe_responses)
                        self.assertEqual(
                            run.action_result.status if run.action_result else None,
                            reference.action_result.status if reference.action_result else None,
                        )

    def test_hybrid_preserves_both_failed_calls_without_proposing_actions(self):
        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/phishing-mock-v4.json")
        clients = create_live_provider_clients(
            (ExperimentArm.API_LLM_GEMINI_DECISION,),
            2,
            environ={
                "GEMINI_API_KEY": "synthetic",
                "GEMINI_MODEL": "test-generation",
                "GEMINI_MAX_OUTPUT_TOKENS": "1024",
            },
        )

        class FailedGeneration:
            version = "failed-generation-test"

            def generate(self, request):
                raise ModelError("synthetic failure")

        class FailedDecision:
            version = "failed-decision-test"

            def evaluate(self, request):
                raise DecisionProviderError(
                    DecisionService.GOOGLE_DECISIONS,
                    "provider_input_blocked",
                )

        clients.model_client_override = lambda item: FailedGeneration()
        clients.decision_client_override = lambda item: FailedDecision()
        (run,) = profile.with_live_provider_clients(clients).run(
            scenario_ids=(profile.entries[0].scenario.scenario_id,),
            arms=(ExperimentArm.API_LLM_GEMINI_DECISION,),
            mode=RunMode.LIVE,
            run_group="decision-hybrid-failure-test",
        )
        snapshot = capture_run(run.experiment_input, run.triage_result, run.action_result)
        self.assertEqual(snapshot.summary.terminal_outcome, "failed")
        self.assertEqual(clients.budget.calls, 2)
        enrichment_unknown = sum(
            attempt.cost_usd is None
            for attempt in run.triage_result.experiment_run.enrichment_attempts
        )
        self.assertEqual(snapshot.metrics.cost.unknown_charge_count - enrichment_unknown, 2)
        self.assertIn("llm:provider_error", run.triage_result.failure.code)
        self.assertIn("decision_model:provider_input_blocked", run.triage_result.failure.code)
        self.assertFalse(run.triage_result.experiment_run.action_proposals)
        self.assertFalse(run.triage_result.experiment_run.review_requests)


if __name__ == "__main__":
    unittest.main()
