"""Verify decision service identity without changing pinned legacy profiles."""

import hashlib
import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from soc_demo import arm_capabilities
from soc_demo.domain import ExperimentArm, ModelReference, RunMode, to_dict
from soc_demo.errors import WorkflowError
from soc_demo.profile_support import build_run_configuration
from soc_demo.scenario_profiles import load_corpus_profile

ROOT = Path(__file__).parents[1]
PROFILE_DIRECTORY = ROOT / "profiles/frontier-bank"
LEGACY_VALUES = (
    "api_only",
    "llm_only",
    "api_llm",
    "api_llm_typesafe",
    "api_typesafe",
)
GOOGLE_VALUES = ("api_gemini_decision", "api_llm_gemini_decision")
LEGACY_HASHES = {
    "compromised-cloud-workload-mock-v1.json": "caca4d9417ad5ea7f493f9d9f44f2923de33a1fd2c3cfe311f2e709f8757ee92",
    "compromised-cloud-workload-mock-v2.json": "5bbd3a95cd88c7e12be4f39c7e0e70272250c4831f6f52c1e5d42cd2c1f81f1f",
    "dlp-exfiltration-mock-v1.json": "76e00e9e3fbd2605677cc8bba6028dce43fe391206ff52ec080ba48dcc10abfc",
    "dlp-exfiltration-mock-v2.json": "13dff6d36b31a1938ae2e1be7f07dcc2fd91045c6de9ab87c025f631376f0b79",
    "endpoint-malware-mock-v1.json": "cbd4715ea9d663c9e80b8f9fd153fba5bc61e326584a8ec94fd0011a99c0c476",
    "endpoint-malware-mock-v2.json": "3ecc2e7c3ef2e06859b4db268e5047e8dd68cdf1eeaf04aa1dc22dc0c6d7e428",
    "endpoint-malware-mock-v3.json": "e3107857bce449363888352b8de1249e2048a56839c6558b7e84454dc55ad986",
    "insider-risk-mock-v1.json": "19cf8008ccc4c761bf06e4e8e13d901b51b1e2f6462dc246bfd5797cd889fea2",
    "insider-risk-mock-v2.json": "1df76f43be513f174982b1338cdafc7cec7483a984fa6f54c1600fd9ff7ba4fd",
    "phishing-mock-v2.json": "9afbfd97fda027e6d11c5d11549126be26dc0f350f764d572eae54c08ad91c80",
    "phishing-mock-v3.json": "b1d200568b693cd22098c1a3f7b16b26d72310f387a1c78eead0a9fb383b0360",
    "phishing-mock-v4.json": "931be70593e0ecee3be31574b4969f1fe6c57889a7afa28e613376fc307316ee",
}


def derive(*args, **kwargs):
    from soc_demo.decision_bindings import derive_google_decision_factory

    return derive_google_decision_factory(*args, **kwargs)


class DecisionCapabilitiesTest(unittest.TestCase):
    def test_preserves_ordered_legacy_arms_and_separate_decision_services(self):
        self.assertEqual(tuple(arm.value for arm in arm_capabilities.LEGACY_ARMS), LEGACY_VALUES)
        self.assertEqual(tuple(arm.value for arm in ExperimentArm), LEGACY_VALUES + GOOGLE_VALUES)
        google_arms = {ExperimentArm(value) for value in GOOGLE_VALUES}
        self.assertEqual(arm_capabilities.GOOGLE_DECISION_ARMS, google_arms)
        self.assertEqual(
            arm_capabilities.DECISION_MODEL_ARMS,
            google_arms | arm_capabilities.TYPESAFE_ARMS,
        )
        self.assertIn(ExperimentArm.API_LLM_GEMINI_DECISION, arm_capabilities.LLM_ARMS)
        self.assertNotIn(ExperimentArm.API_GEMINI_DECISION, arm_capabilities.LLM_ARMS)
        for arm in ExperimentArm:
            with self.subTest(arm=arm):
                expected = None
                if arm in google_arms:
                    expected = "google_decisions"
                if arm in arm_capabilities.TYPESAFE_ARMS:
                    expected = "typesafe_systemone"
                self.assertEqual(arm_capabilities.service_for_arm(arm), expected)

    def test_mock_configuration_builder_rejects_google_arms(self):
        for value in GOOGLE_VALUES:
            with self.subTest(arm=value), self.assertRaisesRegex(WorkflowError, "live"):
                build_run_configuration(ExperimentArm(value), "profile", 7, {})


class LegacyProfileIdentityTest(unittest.TestCase):
    def test_all_pinned_profile_factories_and_inputs_keep_their_bytes(self):
        for name, expected_hash in LEGACY_HASHES.items():
            with self.subTest(profile=name):
                profile = load_corpus_profile(PROFILE_DIRECTORY / name)
                self.assertEqual(tuple(arm.value for arm in profile.factories), LEGACY_VALUES)
                document = {
                    arm.value: {
                        "factory": to_dict(factory),
                        "inputs": [to_dict(factory(entry)) for entry in profile.entries],
                    }
                    for arm, factory in profile.factories.items()
                }
                encoded = json.dumps(
                    document,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                    allow_nan=False,
                )
                self.assertEqual(hashlib.sha256(encoded.encode()).hexdigest(), expected_hash)

    def test_default_selection_still_runs_five_legacy_factories(self):
        assembly = _Assembly()
        profile = replace(_profile(), assembly=assembly)
        profile.run()
        self.assertEqual(tuple(arm.value for arm in assembly.factories), LEGACY_VALUES)
        self.assertEqual(assembly.calls, 1)

    def test_mock_run_id_is_unchanged(self):
        profile = _profile()
        run_id = profile.factories[ExperimentArm.API_TYPESAFE](profile.entries[0]).spec.run_id
        self.assertEqual(
            run_id,
            "frontier-phishing-mock-4-api_typesafe-trial-0-"
            "d9bda791784168c8955f2a52950b696dd05abdf0cb714c5b75eb81b55844f2b7",
        )

    def test_google_mock_selection_is_rejected_before_assembly_execution(self):
        assembly = _Assembly()
        profile = replace(_profile(), assembly=assembly)
        for value in GOOGLE_VALUES:
            with self.subTest(arm=value), self.assertRaisesRegex(WorkflowError, "live"):
                profile.run(arms=(ExperimentArm(value),))
        self.assertEqual(assembly.calls, 0)


class GoogleFactoryDerivationTest(unittest.TestCase):
    def test_derives_both_variants_from_matching_jev_factories_in_every_family(self):
        for name in (
            "phishing-mock-v4.json",
            "endpoint-malware-mock-v3.json",
            "compromised-cloud-workload-mock-v2.json",
            "insider-risk-mock-v2.json",
            "dlp-exfiltration-mock-v2.json",
        ):
            profile = load_corpus_profile(PROFILE_DIRECTORY / name)
            for google, legacy in zip(
                GOOGLE_VALUES,
                ("api_typesafe", "api_llm_typesafe"),
            ):
                with self.subTest(profile=name, arm=google):
                    source = profile.factories[ExperimentArm(legacy)]
                    source_before = deepcopy(to_dict(source))
                    derived = derive(source, ExperimentArm(google))
                    expected = deepcopy(source_before)
                    config = expected["configuration"]
                    config["configuration_id"] = f"{profile.profile_id}-{google}"
                    config["arm"] = google
                    config["mode"] = "live"
                    config["typesafe_model"] = None
                    config["typesafe_placements"] = []
                    config["settings"]["decision_model"] = {
                        "provider": "google",
                        "service": "google_decisions",
                        "model": "gemini-decision-1",
                        "api_revision": "v1beta",
                    }
                    config["settings"]["decision_placements"] = ["routing"]
                    for route in config["settings"]["decision_routing"]["routes"]:
                        if route["primary_executor"] == "typesafe":
                            route["primary_executor"] = "decision_model"
                        route["comparison_executors"] = [
                            "decision_model" if item == "typesafe" else item
                            for item in route["comparison_executors"]
                        ]
                    self.assertEqual(to_dict(derived), expected)
                    self.assertEqual(to_dict(source), source_before)
                    source_input = source(profile.entries[0])
                    google_input = derived(profile.entries[0])
                    self.assertEqual(google_input.scenario, source_input.scenario)
                    self.assertEqual(google_input.decision_contract, source_input.decision_contract)
                    self.assertEqual(
                        google_input.spec.sop_bundle_ref, source_input.spec.sop_bundle_ref
                    )
                    self.assertNotEqual(google_input.spec.run_id, source_input.spec.run_id)

    def test_remaps_only_exact_executor_values_and_keeps_overlap(self):
        source = _profile().factories[ExperimentArm.API_TYPESAFE]
        settings = deepcopy(source.configuration.settings)
        plan = settings["decision_routing"]
        plan["version"] = "typesafe-literal-version"
        plan["routes"][0]["question_id"] = "typesafe_question"
        plan["routes"][0]["comparison_executors"] = ["api_automation", "llm"]
        plan["routes"][1]["comparison_executors"] = ["typesafe"]
        source = replace(source, configuration=replace(source.configuration, settings=settings))
        derived = derive(source, ExperimentArm.API_GEMINI_DECISION)
        effective = derived.configuration.settings["decision_routing"]
        self.assertEqual(effective["version"], "typesafe-literal-version")
        self.assertEqual(effective["routes"][0]["question_id"], "typesafe_question")
        self.assertEqual(effective["routes"][0]["primary_executor"], "decision_model")
        self.assertEqual(effective["routes"][0]["comparison_executors"], ["api_automation", "llm"])
        self.assertEqual(effective["routes"][1]["comparison_executors"], ["decision_model"])
        effective["routes"][0]["comparison_executors"].append("changed")
        self.assertEqual(source.configuration.settings["decision_routing"], plan)

    def test_binding_isolated_and_model_changes_run_identity(self):
        source = _profile().factories[ExperimentArm.API_TYPESAFE]
        binding = _binding("gemini-decision-1")
        first = derive(source, ExperimentArm.API_GEMINI_DECISION, binding=binding)
        second = derive(
            source,
            ExperimentArm.API_GEMINI_DECISION,
            binding=_binding("gemini-decision-test"),
        )
        eap = derive(
            source, ExperimentArm.API_GEMINI_DECISION, binding=_binding("gemini-decision-eap")
        )
        entry = _profile().entries[0]
        run_ids = {factory(entry).spec.run_id for factory in (first, second, eap)}
        self.assertEqual(len(run_ids), 3)
        binding["model"] = "changed"
        self.assertEqual(
            first.configuration.settings["decision_model"]["model"], "gemini-decision-1"
        )

    def test_rejects_mismatched_source_and_non_google_target(self):
        source = _profile().factories[ExperimentArm.API_TYPESAFE]
        for target in (ExperimentArm.API_LLM_GEMINI_DECISION, ExperimentArm.API_TYPESAFE):
            with self.subTest(target=target), self.assertRaises(WorkflowError):
                derive(source, target)

    def test_rejects_invalid_service_or_incomplete_binding(self):
        source = _profile().factories[ExperimentArm.API_TYPESAFE]
        for binding in (
            {},
            {**_binding(), "provider": "typesafe"},
            {**_binding(), "service": "google_interactions"},
            {**_binding(), "model": ""},
            {**_binding(), "api_revision": " "},
            {**_binding(), "api_revision": "v1"},
        ):
            with self.subTest(binding=binding), self.assertRaises(WorkflowError):
                derive(source, ExperimentArm.API_GEMINI_DECISION, binding=binding)


class GoogleProfileSelectionTest(unittest.TestCase):
    def test_live_selection_uses_explicit_public_client_properties(self):
        assembly = _Assembly(_Clients())
        profile = replace(_profile(), assembly=assembly)
        before = deepcopy(to_dict(profile.factories[ExperimentArm.API_TYPESAFE]))
        profile.run(
            arms=(ExperimentArm.API_GEMINI_DECISION,),
            mode=RunMode.LIVE,
            run_group="live-google",
        )
        factory = assembly.factories[ExperimentArm.API_GEMINI_DECISION]
        self.assertEqual(factory.run_group, "live-google")
        self.assertEqual(factory.configuration.mode, RunMode.LIVE)
        self.assertEqual(factory.configuration.settings["decision_model"], _binding())
        self.assertEqual(
            factory.configuration.settings["live_provider"], {"provider_call_budget": 2}
        )
        self.assertIsNone(factory.configuration.typesafe_model)
        self.assertEqual(factory.configuration.typesafe_placements, ())
        self.assertEqual(to_dict(profile.factories[ExperimentArm.API_TYPESAFE]), before)

    def test_live_hybrid_keeps_the_configured_generation_model(self):
        clients = _Clients()
        assembly = _Assembly(clients)
        profile = replace(_profile(), assembly=assembly)
        profile.run(
            arms=(ExperimentArm.API_LLM_GEMINI_DECISION,),
            mode=RunMode.LIVE,
            run_group="live-google",
        )
        configuration = assembly.factories[ExperimentArm.API_LLM_GEMINI_DECISION].configuration
        self.assertEqual(configuration.llm_model, clients.llm_model_reference)
        self.assertIsNone(configuration.typesafe_model)

    def test_mixed_selection_keeps_jev_records_and_google_records_distinct(self):
        clients = _Clients()
        clients.typesafe_model_reference = ModelReference("typesafe", "jev-test")
        assembly = _Assembly(clients)
        profile = replace(_profile(), assembly=assembly)
        profile.run(
            arms=(ExperimentArm.API_TYPESAFE, ExperimentArm.API_GEMINI_DECISION),
            mode=RunMode.LIVE,
            run_group="live-pair",
        )
        jev = assembly.factories[ExperimentArm.API_TYPESAFE].configuration
        google = assembly.factories[ExperimentArm.API_GEMINI_DECISION].configuration
        self.assertEqual(jev.typesafe_model, clients.typesafe_model_reference)
        self.assertNotIn("decision_model", jev.settings)
        self.assertEqual(
            jev.settings["decision_routing"],
            profile.factories[ExperimentArm.API_TYPESAFE].configuration.settings[
                "decision_routing"
            ],
        )
        self.assertIsNone(google.typesafe_model)
        self.assertEqual(google.settings["decision_model"]["service"], "google_decisions")
        self.assertEqual(tuple(arm.value for arm in profile.factories), LEGACY_VALUES)

    def test_live_selection_rejects_missing_or_conflicting_google_binding(self):
        for updates in (
            {"gemini_decision_model_reference": None},
            {"decision_model_binding": None},
            {"gemini_decision_model_reference": ModelReference("typesafe", "jev-latest")},
            {"decision_model_binding": _binding("different-model")},
        ):
            clients = _Clients()
            for name, value in updates.items():
                setattr(clients, name, value)
            assembly = _Assembly(clients)
            profile = replace(_profile(), assembly=assembly)
            with self.subTest(updates=updates), self.assertRaises(WorkflowError):
                profile.run(
                    arms=(ExperimentArm.API_GEMINI_DECISION,),
                    mode=RunMode.LIVE,
                    run_group="live-google",
                )
            self.assertEqual(assembly.calls, 0)


def _profile():
    return load_corpus_profile(PROFILE_DIRECTORY / "phishing-mock-v4.json")


def _binding(model="gemini-decision-1"):
    return {
        "provider": "google",
        "service": "google_decisions",
        "model": model,
        "api_revision": "v1beta",
    }


class _Clients:
    llm_model_reference = ModelReference("google", "generation-test")
    typesafe_model_reference = None
    gemini_decision_model_reference = ModelReference("google", "gemini-decision-1")
    decision_model_binding = _binding()
    settings = {"provider_call_budget": 2}

    def supports(self, arms):
        return True


class _Assembly:
    max_mcp_tool_calls = 4

    def __init__(self, clients=None):
        self.live_provider_clients = clients
        self.calls = 0
        self.factories = {}

    def with_live_provider_clients(self, clients):
        return _Assembly(clients)

    def run(self, entries, factories):
        self.calls += 1
        self.entries = tuple(entries)
        self.factories = dict(factories)
        return ()


if __name__ == "__main__":
    unittest.main()
