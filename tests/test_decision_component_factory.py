import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.api_only import ApiOnlyDecisionComponent
from soc_demo.decision_contracts import DecisionContract, DecisionQuestion
from soc_demo.decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
from soc_demo.domain import ArtifactRef, ExperimentArm, ScenarioFamily, SopBundle, SopDocument
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ExperimentInput
from soc_demo.llm_decision import LlmCostModel
from soc_demo.llm_only_investigation import LlmOnlyInvestigationComponent
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.routed_decision import RoutedDecisionComponent
from soc_demo.scenario_corpus import ScenarioCorpusEntry, scenario_reference
from soc_demo.sops import ResolvedSopBundle
from soc_demo.typesafe_decision import TypeSafeCostModel


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"


class DecisionComponentFactoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = load_phishing_experiment_profile(PROFILE_PATH)
        self.entry = self.profile.entries[0]
        self.contract = DecisionContract(
            "endpoint-malware-test-v1",
            "1",
            "Assess endpoint execution and host scope.",
            (
                DecisionQuestion(
                    "execution", "Did the payload execute?",
                    {"yes": "Execution is established.", "unknown": "Execution is unknown."},
                    "unknown",
                ),
                DecisionQuestion(
                    "host_scope", "What is the host scope?",
                    {"ordinary": "An ordinary workstation.", "unknown": "Scope is unknown."},
                    "unknown",
                ),
            ),
        )
        document = SopDocument(
            "frontier-bank-endpoint-malware",
            "Endpoint Malware Response",
            "1",
            "endpoint-document-hash",
            "# Endpoint Malware Response\n",
        )
        bundle = SopBundle(
            "frontier-bank-endpoint-malware",
            "1",
            "endpoint-bundle-hash",
            document.document_id,
            (document,),
            (),
        )
        bundle_ref = ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash)
        base_input = self.profile.factories[ExperimentArm.API_ONLY](self.entry)
        self.bundle = bundle
        self.scenario = replace(
            base_input.scenario,
            family=ScenarioFamily.ENDPOINT_MALWARE,
            sop_bundle_ref=bundle_ref,
        )
        self.bundle_ref = bundle_ref

    def test_builds_all_arms_for_a_non_phishing_contract(self) -> None:
        from soc_demo.decision_component_factory import build_decision_component

        expected_types = {
            ExperimentArm.API_ONLY: ApiOnlyDecisionComponent,
            ExperimentArm.LLM_ONLY: LlmOnlyInvestigationComponent,
            ExperimentArm.API_LLM: RoutedDecisionComponent,
            ExperimentArm.API_TYPESAFE: RoutedDecisionComponent,
            ExperimentArm.API_LLM_TYPESAFE: RoutedDecisionComponent,
        }
        for arm, expected_type in expected_types.items():
            with self.subTest(arm=arm.value):
                component = build_decision_component(
                    self._input_for(arm),
                    decision_contract=self.contract,
                    policy_factory=lambda question_ids: _AssessmentPolicy(),
                    investigation_layers=(),
                    model_client_for=lambda experiment_input: _ModelClient(),
                    typesafe_client_for=lambda experiment_input: _TypeSafeClient(),
                    llm_cost_model=LlmCostModel("0", "0"),
                    typesafe_cost_model=TypeSafeCostModel("0", "0"),
                )

                self.assertIsInstance(component, expected_type)
                if isinstance(component, RoutedDecisionComponent):
                    component.routing_plan.validate_contract(self.contract)

    def test_rejects_a_contract_that_differs_from_the_scenario_input(self) -> None:
        from soc_demo.decision_component_factory import build_decision_component

        with self.assertRaisesRegex(WorkflowError, "decision contract"):
            build_decision_component(
                self._input_for(ExperimentArm.API_ONLY),
                decision_contract=DecisionContract(
                    "other-contract-v1", "1", "Other contract.", self.contract.questions,
                ),
                policy_factory=lambda question_ids: _AssessmentPolicy(),
                investigation_layers=(),
                model_client_for=lambda experiment_input: None,
                typesafe_client_for=lambda experiment_input: None,
                llm_cost_model=LlmCostModel("0", "0"),
                typesafe_cost_model=TypeSafeCostModel("0", "0"),
            )

    def _input_for(self, arm: ExperimentArm) -> ExperimentInput:
        base_input = self.profile.factories[arm](self.entry)
        scenario_ref = scenario_reference(self.scenario)
        entry = ScenarioCorpusEntry(self.entry.path, self.scenario, scenario_ref)
        configuration = base_input.spec.configuration
        if arm in {
            ExperimentArm.API_LLM,
            ExperimentArm.API_TYPESAFE,
            ExperimentArm.API_LLM_TYPESAFE,
        }:
            route_executors = {
                ExperimentArm.API_LLM: (DecisionExecutor.LLM, ()),
                ExperimentArm.API_TYPESAFE: (DecisionExecutor.TYPESAFE, ()),
                ExperimentArm.API_LLM_TYPESAFE: (
                    DecisionExecutor.TYPESAFE, (DecisionExecutor.LLM,),
                ),
            }
            primary, comparisons = route_executors[arm]
            routing = TaskRoutingPlan("endpoint-test-v1", (
                DecisionTaskRoute("execution", DecisionExecutor.API_AUTOMATION),
                DecisionTaskRoute("host_scope", primary, comparisons),
            ))
            configuration = replace(
                configuration,
                settings={**configuration.settings, "decision_routing": routing.as_input()},
            )
        spec = replace(
            base_input.spec,
            scenario_ref=entry.scenario_ref,
            sop_bundle_ref=self.bundle_ref,
            configuration=configuration,
        )
        return ExperimentInput(
            spec,
            self.scenario,
            sop_bundle=ResolvedSopBundle(self.bundle, ()),
            decision_contract=self.contract,
        )


class _AssessmentPolicy:
    def plan(self, case):
        return ()

    def evaluate(self, context):
        raise AssertionError("component construction must not run policy evaluation")

    def finalize_routed(self, decision, context):
        raise AssertionError("component construction must not finalize a decision")


class _ModelClient:
    version = "endpoint-test-model-v1"

    def generate(self, request):
        raise AssertionError("component construction must not call the model")


class _TypeSafeClient:
    version = "endpoint-test-typesafe-v1"

    def evaluate(self, request):
        raise AssertionError("component construction must not call TypeSafe")


if __name__ == "__main__":
    unittest.main()
