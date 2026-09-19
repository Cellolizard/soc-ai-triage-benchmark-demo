import unittest
from dataclasses import replace
from pathlib import Path

from soc_demo.domain import ExperimentArm, ScenarioFamily
from soc_demo.errors import WorkflowError
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.scenario_corpus import ScenarioCorpusEntry, scenario_reference


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"


class CorpusExperimentProfileTest(unittest.TestCase):
    def setUp(self) -> None:
        self.phishing_profile = load_phishing_experiment_profile(PROFILE_PATH)

    def test_runs_a_non_phishing_family_through_an_injected_assembly(self) -> None:
        from soc_demo.corpus_profile import CorpusExperimentProfile

        entry = self._endpoint_entry(self.phishing_profile.entries[0])
        assembly = _Assembly()
        profile = CorpusExperimentProfile(
            self.phishing_profile.profile_id,
            self.phishing_profile.version,
            (entry,),
            self.phishing_profile.factories,
            assembly,
        )

        runs = profile.run(arms=(ExperimentArm.API_ONLY,))

        self.assertEqual(runs, ())
        self.assertEqual(tuple(item.scenario.family for item in assembly.entries),
                         (ScenarioFamily.ENDPOINT_MALWARE,))
        self.assertEqual(tuple(assembly.factories), (ExperimentArm.API_ONLY,))

    def test_rejects_entries_from_multiple_families(self) -> None:
        from soc_demo.corpus_profile import CorpusExperimentProfile

        first, second = self.phishing_profile.entries[:2]
        endpoint = self._endpoint_entry(second)

        with self.assertRaisesRegex(WorkflowError, "one scenario family"):
            CorpusExperimentProfile(
                self.phishing_profile.profile_id,
                self.phishing_profile.version,
                (first, endpoint),
                self.phishing_profile.factories,
                _Assembly(),
            )

    def _endpoint_entry(self, entry: ScenarioCorpusEntry) -> ScenarioCorpusEntry:
        scenario = replace(entry.scenario, family=ScenarioFamily.ENDPOINT_MALWARE)
        return ScenarioCorpusEntry(entry.path, scenario, scenario_reference(scenario))


class _Assembly:
    live_provider_clients = None
    max_mcp_tool_calls = 4

    def with_live_provider_clients(self, clients):
        assembly = _Assembly()
        assembly.live_provider_clients = clients
        return assembly

    def run(self, entries, factories):
        self.entries = tuple(entries)
        self.factories = dict(factories)
        return ()


if __name__ == "__main__":
    unittest.main()
