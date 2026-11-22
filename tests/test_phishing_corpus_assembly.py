"""Verify the phishing corpus uses one contract across all five arm boundaries."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.approval_profile import load_approval_simulation_plans
from soc_demo.corpus_configuration import CorpusRunFactory
from soc_demo.domain import AnalystTier, ExperimentArm, ReviewOutcome, TypeSafePlacement, to_dict
from soc_demo.decision_contracts import DecisionContract, DecisionQuestion
from soc_demo.decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
from soc_demo.experiment import ReviewStep, ScriptedResolution
from soc_demo.errors import WorkflowError
from soc_demo.llm_decision import LlmCostModel, timestamp_at
from soc_demo.lookup_catalog import mcp_tools
from soc_demo.models import (
    ModelError, ModelRequest, ModelResponse, ModelResponseStatus, ModelUsage,
    NormalizedJsonOutput, ToolCall,
)
from soc_demo.phishing_corpus import PhishingCorpusAssembly
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.scenario_mock_scripts import (
    ScenarioMockClientFactory, ScenarioMockScripts, load_scenario_mock_scripts,
)
from soc_demo.scenario_corpus import load_scenario_corpus
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from soc_demo.typesafe import ChoiceAnswer, TypeSafeError, TypeSafeResponse, TypeSafeUsage
from soc_demo.typesafe_decision import TypeSafeCostModel
from test_workflow import make_cost_model
from fault_support import make_harness


ROOT = Path(__file__).parents[1]
LLM_ARMS = {ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}
TYPESAFE_ARMS = {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}
ROUTING_PLAN = TaskRoutingPlan("test-routing-v1", (
    DecisionTaskRoute("message_assessment", DecisionExecutor.LLM),
    DecisionTaskRoute("credential_exposure", DecisionExecutor.API_AUTOMATION),
    DecisionTaskRoute("application_access_exposure", DecisionExecutor.TYPESAFE),
    DecisionTaskRoute("payload_execution", DecisionExecutor.API_AUTOMATION),
    DecisionTaskRoute("financial_exposure", DecisionExecutor.API_AUTOMATION),
    DecisionTaskRoute("instruction_verification", DecisionExecutor.API_AUTOMATION),
    DecisionTaskRoute(
        "privileged_access_exposure", DecisionExecutor.TYPESAFE,
        (DecisionExecutor.LLM,),
    ),
))
API_QUESTIONS = {
    "credential_exposure", "payload_execution", "financial_exposure",
    "instruction_verification",
}


def route_for_arm(arm):
    if arm is ExperimentArm.API_LLM_TYPESAFE:
        return ROUTING_PLAN
    executor = (
        DecisionExecutor.LLM if arm is ExperimentArm.API_LLM
        else DecisionExecutor.TYPESAFE
    )
    return TaskRoutingPlan(
        f"test-{arm.value}-routing",
        tuple(
            DecisionTaskRoute(
                question.question_id,
                (DecisionExecutor.API_AUTOMATION if question.question_id in API_QUESTIONS
                 else executor),
            )
            for question in phishing_decision_contract().questions
        ),
    )


def make_factories(entries):
    factories = {}
    for arm in LEGACY_ARMS:
        config = make_harness(arm, entries[0].scenario).experiment_input.spec.configuration
        route = route_for_arm(arm)
        config = replace(config, settings={
            **config.settings,
            "decision_routing": route.as_input(),
            "policy_latency_ms": 10,
        })
        if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
            config = replace(config, typesafe_placements=(TypeSafePlacement.ROUTING,))
        factories[arm] = CorpusRunFactory(
            run_group="phishing-integration", configuration=config,
            configuration_version="1", trial_index=0,
            workflow_version="phishing-workflow-v1", policy_version="phishing-policy-v1",
            analyst_cost_model=make_cost_model(),
            review_timing=tuple(ReviewStep(tier, 100, 144_000) for tier in AnalystTier),
            analyst_version="scripted-review-v1",
            analyst_responses={entry.scenario.scenario_id: {
                "phishing-assessment-review-tier_2": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "continue_investigation"
                ),
                "phishing-message-assessment-review-tier_2": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "continue_investigation"
                ),
            } for entry in entries},
            policy_latency_ms=10, cache_latency_ms=5,
            decision_contract=phishing_decision_contract(),
        )
    return factories


class ConservativeModel:
    version = "scripted-uncertain-v1"

    def __init__(self):
        self.calls = []

    def generate(self, request):
        self.calls.append(request)
        if request.call_id == "llm-decision":
            entity = next(item for item in request.input["case"]["entities"]
                          if item["entity_type"] == "user")
            tool = next(tool for tool in request.tools if tool.name == "lookup_identity_context")
            return ModelResponse(
                call_id=request.call_id, response_id="tool-selection", provider=request.provider,
                model=request.model, status=ModelResponseStatus.REQUIRES_ACTION,
                output_text=None, normalized_output=None,
                tool_calls=(ToolCall("identity-call", tool.name,
                                     {"target": entity["normalized_value"]}),),
                usage=ModelUsage(10, 2), received_at=timestamp_at(request.requested_at, 5),
                simulated_latency_ms=5,
            )
        contract = phishing_decision_contract()
        contract_input = request.input.get("decision_contract")
        if isinstance(contract_input, dict):
            contract = contract.select_questions(tuple(
                item["question_id"] for item in contract_input["questions"]
            ))
        values = {question.question_id: question.uncertain_value for question in contract.questions}
        output = {
            "judgments": [{"question_id": key, "value": value} for key, value in values.items()],
            "evidence_refs": [], "action_proposals": [], "reviews": [],
            "abstained": True, "escalated": True,
        }
        output_text = json.dumps(output)
        return ModelResponse(
            call_id=request.call_id, response_id="uncertain-decision", provider=request.provider,
            model=request.model, status=ModelResponseStatus.COMPLETED, output_text=output_text,
            normalized_output=NormalizedJsonOutput(output, output_text), tool_calls=(),
            usage=ModelUsage(100, 20), received_at=timestamp_at(request.requested_at, 5),
            simulated_latency_ms=5,
        )


class ConservativeTypeSafe:
    version = "scripted-uncertain-v1"

    def __init__(self):
        self.calls = []

    def evaluate(self, request):
        self.calls.append(request)
        if request.call_id == "routed-typesafe-assessment":
            answers = {
                question_id: ChoiceAnswer(
                    "unknown" if "unknown" in question.criteria else next(iter(question.criteria)),
                    {
                        choice: float(choice == (
                            "unknown" if "unknown" in question.criteria
                            else next(iter(question.criteria))
                        ))
                        for choice in question.criteria
                    },
                    1,
                )
                for question_id, question in request.questions.items()
            }
        else:
            raise TypeSafeError("unexpected TypeSafe call in corpus assembly test")
        return TypeSafeResponse(
            call_id=request.call_id, response_id="uncertain-typesafe", model=request.model,
            answers=answers, usage=TypeSafeUsage(50, 10),
            received_at=timestamp_at(request.requested_at, 5), simulated_latency_ms=5,
        )


class PhishingCorpusAssemblyTest(unittest.TestCase):
    def test_mock_scripts_validate_against_the_selected_family_contract(self):
        contract = DecisionContract(
            "endpoint-malware-mock-v1",
            "1",
            "Assess payload execution and host scope.",
            (
                DecisionQuestion(
                    "execution", "Did the payload execute?",
                    {"yes": "Execution is established.", "unknown": "Execution is unknown."},
                    "unknown",
                ),
                DecisionQuestion(
                    "host_scope", "What host is affected?",
                    {"ordinary": "An ordinary workstation.", "unknown": "Scope is unknown."},
                    "unknown",
                ),
            ),
        )
        scripts = {
            "frontier-endpoint-malware-001": {
                "tools": [{"name": mcp_tools()[0].name, "target": "host-001"}],
                "llm_only": {"execution": {"value": "yes"}},
                "routed": {
                    "llm": {"execution": {"value": "yes"}},
                    "typesafe": {"host_scope": {"value": "ordinary"}},
                },
            },
        }

        selected = ScenarioMockScripts("endpoint-mock-v1", scripts, contract)

        self.assertEqual(tuple(selected), ("frontier-endpoint-malware-001",))
        invalid = deepcopy(scripts)
        invalid["frontier-endpoint-malware-001"]["llm_only"]["execution"]["value"] = (
            "malicious"
        )
        with self.assertRaisesRegex(WorkflowError, "invalid answer"):
            ScenarioMockScripts("invalid-endpoint-mock-v1", invalid, contract)

    def test_mock_hybrid_answer_requires_a_permitted_contract_choice(self):
        scenario_id = "frontier-phishing-cloud-privileged-001"
        scripts = load_scenario_mock_scripts(
            ROOT / "mock_scripts/frontier-bank/phishing-v3.json"
        )
        cases = deepcopy(dict(scripts.cases))
        del cases[scenario_id]["routed"]["llm"]["message_assessment"]["value"]

        with self.assertRaisesRegex(WorkflowError, "invalid routed answer"):
            ScenarioMockScripts("invalid-hybrid-v1", cases)

    def test_mock_mcp_selection_rejects_a_target_absent_from_case_observables(self):
        entry = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").entries[0]
        scripts = ScenarioMockScripts("unobservable-test-v1", {
            entry.scenario.scenario_id: {
                "tools": [{"name": "lookup_payment_context", "target": "hidden-payment-id"}],
                "llm_only": {}, "routed": {"llm": {}, "typesafe": {}},
            },
        })
        clients = ScenarioMockClientFactory(
            scripts, model_latency_ms=5, typesafe_latency_ms=5,
            model_usage=ModelUsage(100, 20), typesafe_usage=TypeSafeUsage(50, 10),
        )

        with self.assertRaisesRegex(ModelError, "not observable"):
            clients.model_for(make_factories((entry,))[ExperimentArm.LLM_ONLY](entry))

    def test_mock_mcp_selection_requires_a_target_in_the_turn_visible_case(self):
        entry = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").select(
            scenario_ids=("frontier-phishing-bec-pending-001",)
        )[0]
        scripts = load_scenario_mock_scripts(
            ROOT / "mock_scripts/frontier-bank/phishing-v3.json"
        )
        clients = ScenarioMockClientFactory(
            scripts, model_latency_ms=5, typesafe_latency_ms=5,
            model_usage=ModelUsage(100, 20), typesafe_usage=TypeSafeUsage(50, 10),
        )
        model = clients.model_for(make_factories((entry,))[ExperimentArm.LLM_ONLY](entry))
        visible_case = to_dict(entry.scenario.case)
        visible_case["events"] = []
        visible_case["entities"] = [
            item for item in visible_case["entities"]
            if item["normalized_value"] != "payment-bec-pending-001"
        ]
        request = ModelRequest(
            "future-event-test", "llm-decision", "google", "gemini-test",
            {"case": visible_case}, entry.scenario.case.opened_at,
            tools=tuple(item.to_model_definition() for item in mcp_tools()),
        )

        with self.assertRaisesRegex(ModelError, "not visible"):
            model.generate(request)

    def test_case_specific_scripts_use_delivered_evidence_and_vary_across_branches(self):
        catalog = SopBundleCatalog((load_sop_markdown_bundle_file(
            ROOT / "sops/frontier-bank/requirements.json"
        ),))
        entries = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").entries
        scripts = load_scenario_mock_scripts(
            ROOT / "mock_scripts/frontier-bank/phishing-v3.json"
        )
        self.assertEqual(set(scripts), {entry.scenario.scenario_id for entry in entries})
        clients = ScenarioMockClientFactory(
            scripts, model_latency_ms=5, typesafe_latency_ms=5,
            model_usage=ModelUsage(100, 20), typesafe_usage=TypeSafeUsage(50, 10),
        )
        assembly = PhishingCorpusAssembly(
            catalog=catalog, model_client_for=clients.model_for,
            typesafe_client_for=clients.typesafe_for,
            review_step=ReviewStep(AnalystTier.TIER_2, 100, 144_000),
            payment_max_age_ms=3_600_000, max_mcp_tool_calls=4,
            llm_cost_model=LlmCostModel("1", "2"),
            typesafe_cost_model=TypeSafeCostModel("1", "2"),
        )

        runs = assembly.run(entries, make_factories(entries))

        self.assertEqual(len(runs), 40)
        self.assertEqual(
            [(run.entry.scenario.scenario_id,
              run.experiment_input.spec.configuration.arm.value, run.triage_result.failure)
             for run in runs if run.triage_result.failure is not None],
            [],
        )
        by_case_arm = {
            (run.entry.scenario.scenario_id, run.experiment_input.spec.configuration.arm): run
            for run in runs
        }

        def finding(scenario_id, arm, question):
            decision, = by_case_arm[(scenario_id, arm)].triage_result.experiment_run.decisions
            return next(item for item in decision.judgments if item.question_id == question)

        self.assertEqual(finding("frontier-phishing-bec-pending-001", ExperimentArm.LLM_ONLY,
                                 "financial_exposure").value, "pending")
        self.assertEqual(finding("frontier-phishing-bec-sent-001", ExperimentArm.API_LLM,
                                 "financial_exposure").value, "sent")
        self.assertEqual(finding("frontier-phishing-malware-001", ExperimentArm.API_TYPESAFE,
                                 "payload_execution").value, "suspected")
        self.assertEqual(finding("frontier-phishing-legitimate-001", ExperimentArm.API_LLM,
                                 "message_assessment").value, "legitimate")
        self.assertEqual(finding("frontier-phishing-multibranch-001", ExperimentArm.API_LLM,
                                 "message_assessment").value, "malicious")
        self.assertEqual(finding("frontier-phishing-multibranch-001", ExperimentArm.LLM_ONLY,
                                 "message_assessment").value, "undetermined")
        self.assertEqual(finding("frontier-phishing-cloud-privileged-001", ExperimentArm.API_LLM,
                                 "privileged_access_exposure").value, "suspected")
        self.assertEqual(finding("frontier-phishing-undetermined-001", ExperimentArm.LLM_ONLY,
                                 "message_assessment").value, "undetermined")
        for run in runs:
            result = run.triage_result
            record = result.experiment_run
            arm = run.experiment_input.spec.configuration.arm
            self.assertEqual(record.action_proposals, ())
            if arm is ExperimentArm.LLM_ONLY:
                self.assertNotIn("enrichment", result.model_requests[0].input)
                self.assertTrue(result.model_requests[1].input["tool_results"])
                self.assertEqual(
                    {item.tool_call.name for item in result.investigation.mcp_tool_executions},
                    {item["name"] for item in scripts[run.entry.scenario.scenario_id]["tools"]},
                )
            elif arm in LLM_ARMS:
                self.assertIn("enrichment", result.model_requests[0].input)
            for request in (*result.model_requests, *result.typesafe_requests):
                self.assertNotIn("ground_truth", json.dumps(to_dict(request)))
        for arm in (ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM):
            judgment = finding("frontier-phishing-bec-pending-001", arm,
                               "financial_exposure")
            self.assertIn("enrichment", {ref.source_type for ref in judgment.evidence_refs})
        api_llm = by_case_arm[("frontier-phishing-credential-001", ExperimentArm.API_LLM)]
        model_request, = api_llm.triage_result.model_requests
        unavailable_model_input = deepcopy(model_request.input)
        model_url = next(item for item in unavailable_model_input["enrichment"].values()
                         if item["operation"] == "url_lookup")
        model_url["evidence_status"] = "missing"
        model_url["response"] = None
        with self.assertRaisesRegex(ModelError, "available lookup"):
            clients.model_for(api_llm.experiment_input).generate(
                replace(model_request, input=unavailable_model_input)
            )
        self.assertEqual(len(by_case_arm[("frontier-phishing-undetermined-001",
                                          ExperimentArm.API_LLM_TYPESAFE)]
                             .triage_result.experiment_run.review_requests), 1)
        legitimate_hybrid = by_case_arm[(
            "frontier-phishing-legitimate-001", ExperimentArm.API_LLM_TYPESAFE,
        )].triage_result.experiment_run
        self.assertEqual(len(legitimate_hybrid.review_requests), 1)
        self.assertIn(
            "application_access_exposure",
            legitimate_hybrid.review_requests[0].reason,
        )

    def test_approval_simulation_is_skipped_when_no_a3_candidate_exists(self):
        entry = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").select(
            scenario_ids=("frontier-phishing-cloud-privileged-001",)
        )[0]
        catalog = SopBundleCatalog((load_sop_markdown_bundle_file(
            ROOT / "sops/frontier-bank/requirements.json"
        ),))
        plan = load_approval_simulation_plans(
            ROOT / "mock_scripts/frontier-bank/phishing-approval-v2.json"
        )[entry.scenario.scenario_id]
        assembly = PhishingCorpusAssembly(
            catalog=catalog,
            model_client_for=lambda _: ConservativeModel(),
            typesafe_client_for=lambda _: ConservativeTypeSafe(),
            review_step=ReviewStep(AnalystTier.TIER_2, 100, 144_000),
            payment_max_age_ms=3_600_000,
            max_mcp_tool_calls=4,
            llm_cost_model=LlmCostModel("1", "2"),
            typesafe_cost_model=TypeSafeCostModel("1", "2"),
            approval_simulations={entry.scenario.scenario_id: plan},
        )

        runs = assembly.run((entry,), make_factories((entry,)))

        self.assertEqual(len(runs), len(LEGACY_ARMS))
        for run in runs:
            self.assertIsNone(run.triage_result.failure)
            self.assertIsNone(run.triage_result.approval_simulation)
            self.assertEqual(run.triage_result.experiment_run.action_gate_decisions, ())

    def test_all_cases_run_through_five_arms_without_ground_truth_in_provider_context(self):
        catalog = SopBundleCatalog((load_sop_markdown_bundle_file(
            ROOT / "sops/frontier-bank/requirements.json"
        ),))
        entries = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").entries
        models = []
        typesafes = []

        def model_for(_):
            client = ConservativeModel()
            models.append(client)
            return client

        def typesafe_for(_):
            client = ConservativeTypeSafe()
            typesafes.append(client)
            return client

        assembly = PhishingCorpusAssembly(
            catalog=catalog, model_client_for=model_for, typesafe_client_for=typesafe_for,
            review_step=ReviewStep(AnalystTier.TIER_2, 100, 144_000),
            payment_max_age_ms=3_600_000, max_mcp_tool_calls=1,
            llm_cost_model=LlmCostModel("1", "2"),
            typesafe_cost_model=TypeSafeCostModel("1", "2"),
        )
        factories = make_factories(entries)

        runs = assembly.run(entries, factories)

        self.assertEqual(len(runs), len(entries) * len(LEGACY_ARMS))
        self.assertEqual({run.entry.scenario.scenario_id for run in runs},
                         {entry.scenario.scenario_id for entry in entries})
        self.assertTrue(all(run.triage_result.failure is None for run in runs))
        for run in runs:
            arm = run.experiment_input.spec.configuration.arm
            record = run.triage_result.experiment_run
            self.assertEqual(len(record.decisions[0].judgments), 7)
            self.assertEqual(bool(run.triage_result.model_requests), arm in LLM_ARMS)
            self.assertEqual(bool(run.triage_result.typesafe_requests), arm in TYPESAFE_ARMS)
            self.assertEqual(bool(run.triage_result.investigation.mcp_tool_executions)
                             if run.triage_result.investigation else False,
                             arm is ExperimentArm.LLM_ONLY)
            self.assertTrue(record.enrichment_attempts)
            self.assertEqual(Decimal(run.triage_result.cost.llm_cost_usd) > 0,
                             arm in LLM_ARMS)
            self.assertEqual(Decimal(run.triage_result.cost.typesafe_cost_usd) > 0,
                             arm in TYPESAFE_ARMS)
            if arm is ExperimentArm.LLM_ONLY:
                self.assertEqual(len(record.enrichment_attempts), 1)
                self.assertNotIn("enrichment", run.triage_result.model_requests[0].input)
                self.assertTrue(run.triage_result.model_requests[0].tools)
                self.assertEqual(len(run.triage_result.model_requests), 2)
                self.assertEqual(len(run.triage_result.model_requests[1].input["tool_results"]), 1)
            elif arm in LLM_ARMS:
                self.assertIn("enrichment", run.triage_result.model_requests[0].input)
                self.assertEqual(run.triage_result.model_requests[0].tools, ())
            if (arm is not ExperimentArm.LLM_ONLY
                    and run.entry.scenario.scenario_id == "frontier-phishing-credential-001"):
                self.assertIn("mailbox_profile_lookup",
                              {attempt.operation for attempt in record.enrichment_attempts})
            if arm is ExperimentArm.API_LLM_TYPESAFE:
                self.assertEqual(len(record.review_requests), 1)
                self.assertEqual(record.review_requests[0].analyst_tier, AnalystTier.TIER_2)
                self.assertTrue(record.decisions[0].abstained)
            self.assertNotIn("ground_truth", json.dumps(to_dict(record)))
        for client in (*models, *typesafes):
            for request in client.calls:
                self.assertNotIn("ground_truth", json.dumps(to_dict(request)))
                self.assertIn("decision_contract", json.dumps(to_dict(request)))
        for name, changed_factory in (
            ("run_group", replace(factories[ExperimentArm.API_LLM], run_group="different")),
            ("seed", replace(
                factories[ExperimentArm.API_LLM],
                configuration=replace(factories[ExperimentArm.API_LLM].configuration, seed=8),
            )),
        ):
            with self.subTest(control=name), self.assertRaisesRegex(
                WorkflowError, "shared trial controls"
            ):
                assembly.run(entries, {**factories, ExperimentArm.API_LLM: changed_factory})
        invalid_placement = replace(
            factories[ExperimentArm.API_LLM_TYPESAFE],
            configuration=replace(
                factories[ExperimentArm.API_LLM_TYPESAFE].configuration,
                typesafe_placements=(TypeSafePlacement.VALIDATION,),
            ),
        )
        with self.assertRaisesRegex(WorkflowError, "ROUTING"):
            assembly.run(entries, {
                **factories, ExperimentArm.API_LLM_TYPESAFE: invalid_placement,
            })


if __name__ == "__main__":
    unittest.main()
