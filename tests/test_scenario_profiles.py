import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import ExperimentArm, ScenarioFamily
from soc_demo.errors import WorkflowError
from soc_demo.phishing_profile import load_phishing_experiment_profile


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"
LEGACY_PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v2.json"


class ScenarioProfileDispatchTest(unittest.TestCase):
    def test_dispatches_an_explicit_family_profile(self) -> None:
        from soc_demo.scenario_profiles import load_corpus_profile

        profile = load_corpus_profile(PROFILE_PATH)

        self.assertIs(profile.family, ScenarioFamily.PHISHING)
        self.assertEqual(profile.profile_id, "frontier-bank-phishing-mock")

    def test_profiles_pin_the_default_enrichment_and_lookup_catalog(self) -> None:
        from soc_demo.default_enrichment import DEFAULT_ENRICHMENT_VERSION
        from soc_demo.lookup_catalog import LOOKUP_CATALOG_VERSION
        from soc_demo.scenario_profiles import load_corpus_profile

        for path in (PROFILE_PATH, ROOT / "profiles/frontier-bank/endpoint-malware-mock-v1.json"):
            profile = load_corpus_profile(path)
            for factory in profile.factories.values():
                with self.subTest(profile=path.name, arm=factory.configuration.arm.value):
                    settings = factory.configuration.settings
                    self.assertEqual(
                        settings["default_enrichment_version"], DEFAULT_ENRICHMENT_VERSION,
                    )
                    self.assertEqual(settings["lookup_catalog_version"], LOOKUP_CATALOG_VERSION)

    def test_mock_model_identity_is_stable_across_family_profile_versions(self) -> None:
        from soc_demo.scenario_profiles import load_corpus_profile

        profiles = tuple(
            load_corpus_profile(path)
            for path in (
                ROOT / "profiles/frontier-bank/phishing-mock-v3.json",
                ROOT / "profiles/frontier-bank/endpoint-malware-mock-v2.json",
                ROOT / "profiles/frontier-bank/compromised-cloud-workload-mock-v1.json",
            )
        )

        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm.value):
                configurations = tuple(
                    profile.factories[arm].configuration for profile in profiles
                )
                self.assertEqual(
                    {configuration.llm_model for configuration in configurations},
                    {configurations[0].llm_model},
                )
                self.assertEqual(
                    {configuration.typesafe_model for configuration in configurations},
                    {configurations[0].typesafe_model},
                )

        for profile in profiles:
            settings = profile.factories[ExperimentArm.API_ONLY].configuration.settings
            self.assertEqual(settings["profile"]["version"], profile.version)
            self.assertTrue(settings["mock_script_version"])

    def test_legacy_profile_without_a_family_remains_phishing(self) -> None:
        from soc_demo.scenario_profiles import load_corpus_profile

        profile = load_corpus_profile(LEGACY_PROFILE_PATH)
        legacy = load_phishing_experiment_profile(LEGACY_PROFILE_PATH)

        self.assertIs(profile.family, ScenarioFamily.PHISHING)
        self.assertEqual(profile.profile_id, legacy.profile_id)

    def test_unknown_family_fails_explicitly(self) -> None:
        from soc_demo.scenario_profiles import load_corpus_profile

        with TemporaryDirectory() as directory:
            path = Path(directory) / "endpoint-profile.json"
            path.write_text(json.dumps({
                "schema_version": 5,
                "scenario_family": "future_family",
            }), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "unsupported scenario_family"):
                load_corpus_profile(path)

    def test_new_schema_requires_an_explicit_family(self) -> None:
        from soc_demo.scenario_profiles import load_corpus_profile

        document = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        document.pop("scenario_family")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing-family.json"
            path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(WorkflowError, "requires scenario_family"):
                load_corpus_profile(path)


if __name__ == "__main__":
    unittest.main()
