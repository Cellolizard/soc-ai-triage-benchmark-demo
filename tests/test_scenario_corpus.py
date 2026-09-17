import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.domain import ArtifactRef, DecisionRecord, ExperimentArm, ScenarioFamily
from soc_demo.experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentRunner,
    ExperimentSpec,
    ScriptedAnalyst,
)
from soc_demo.scenario_corpus import (
    ScenarioCorpusError,
    load_scenario_corpus,
    scenario_reference,
)
from soc_demo.scenarios import scenario_fingerprint
from test_workflow import make_configuration, make_cost_model


CORPUS_ROOT = Path(__file__).parents[1] / "scenarios" / "frontier-bank" / "phishing"


class EmptyDecisionComponent:
    """Return a valid no-action decision."""

    def decide(self, experiment_input: ExperimentInput) -> DecisionResult:
        return DecisionResult(
            decision=DecisionRecord(
                decision_id="corpus-selection-decision",
                component="corpus-selection-test",
                created_at=experiment_input.spec.started_at,
            ),
            component_version="corpus-selection-test-v1",
        )


class ScenarioCorpusTest(unittest.TestCase):
    def test_loads_sorted_entries_and_content_addressed_references(self) -> None:
        corpus = load_scenario_corpus(CORPUS_ROOT)

        self.assertEqual(len(corpus.entries), 8)
        self.assertEqual(
            tuple(entry.path.name for entry in corpus.entries),
            tuple(sorted(path.name for path in CORPUS_ROOT.glob("*.json"))),
        )
        self.assertEqual(
            corpus.scenario_refs,
            tuple(scenario_reference(scenario) for scenario in corpus.scenarios),
        )
        self.assertEqual(
            corpus.scenario_refs[0].content_hash,
            scenario_fingerprint(corpus.scenarios[0]),
        )

    def test_selects_by_family_tags_ids_and_limit(self) -> None:
        corpus = load_scenario_corpus(CORPUS_ROOT)

        selected = corpus.select(
            family=ScenarioFamily.PHISHING,
            required_tags=("payment_fraud", "bec"),
            limit=1,
        )
        self.assertEqual(selected[0].scenario.scenario_id, "frontier-phishing-bec-pending-001")

        selected_by_id = corpus.select(
            scenario_ids=("frontier-phishing-multibranch-001",)
        )
        self.assertEqual(len(selected_by_id), 1)
        self.assertEqual(selected_by_id[0].scenario.family, ScenarioFamily.PHISHING)

        with self.assertRaisesRegex(ScenarioCorpusError, "not present"):
            corpus.select(scenario_ids=("missing-scenario",))
        with self.assertRaisesRegex(ScenarioCorpusError, "no scenarios"):
            corpus.select(required_tags=("not-in-corpus",))

    def test_rejects_duplicate_scenario_versions_and_unlabeled_research_inputs(self) -> None:
        source = CORPUS_ROOT / "credential-compromise-clear.json"
        with TemporaryDirectory() as directory:
            duplicate_root = Path(directory) / "duplicates"
            duplicate_root.mkdir()
            shutil.copyfile(source, duplicate_root / "one.json")
            shutil.copyfile(source, duplicate_root / "two.json")

            with self.assertRaisesRegex(ScenarioCorpusError, "ID and version"):
                load_scenario_corpus(duplicate_root)

            unlabeled_root = Path(directory) / "unlabeled"
            unlabeled_root.mkdir()
            payload = json.loads(source.read_text(encoding="utf-8"))
            payload.pop("ground_truth")
            (unlabeled_root / "unlabeled.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

            with self.assertRaisesRegex(ScenarioCorpusError, "require ground_truth"):
                load_scenario_corpus(unlabeled_root)

    def test_selected_scenario_enters_the_existing_experiment_runner(self) -> None:
        entry = load_scenario_corpus(CORPUS_ROOT).select(
            scenario_ids=("frontier-phishing-credential-001",)
        )[0]
        scenario = entry.scenario
        configuration = make_configuration(arm=ExperimentArm.API_LLM)
        spec = ExperimentSpec(
            run_id="corpus-selection-run",
            scenario_ref=ArtifactRef(
                scenario.scenario_id,
                scenario.version,
                scenario_fingerprint(scenario),
            ),
            sop_bundle_ref=scenario.sop_bundle_ref,
            configuration_ref=ArtifactRef(
                configuration.configuration_id, "1.0", "hash-config"
            ),
            configuration=configuration,
            workflow_version="workflow-v1",
            policy_version="policy-v1",
            started_at=scenario.case.opened_at,
            analyst_cost_model=make_cost_model(),
        )

        result = ExperimentRunner().run(
            ExperimentInput(spec=spec, scenario=scenario),
            EmptyDecisionComponent(),
            ScriptedAnalyst({}),
        )

        self.assertEqual(result.experiment_run.scenario_ref, entry.scenario_ref)
        self.assertEqual(result.status, "triage_complete")


if __name__ == "__main__":
    unittest.main()
