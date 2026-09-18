import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from soc_demo.domain import ArtifactRef, DecisionRecord, ExperimentArm, ScenarioFamily
from soc_demo.errors import WorkflowError
from soc_demo.experiment import (
    DecisionResult,
    ExperimentInput,
    ExperimentSpec,
    ScriptedAnalyst,
)
from soc_demo.scenario_corpus import (
    ScenarioCorpusError,
    load_scenario_corpus,
    scenario_reference,
)
from soc_demo.scenario_execution import CorpusExperimentRunner
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from test_workflow import make_configuration, make_cost_model, make_spec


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
    def test_invalid_investigation_configuration_stops_the_batch_before_execution(self):
        entries = load_scenario_corpus(CORPUS_ROOT).entries[:2]
        component_factory = Mock()
        investigations = Mock(side_effect=(None, "invalid configuration"))
        with self.assertRaisesRegex(WorkflowError, "InvestigationConfig"):
            CorpusExperimentRunner().run(
                entries, lambda entry: ExperimentInput(
                    replace(make_spec(entry.scenario), run_id=entry.scenario.scenario_id),
                    entry.scenario,
                ),
                component_factory, lambda _: ScriptedAnalyst({}),
                investigation_factory=investigations,
            )
        component_factory.assert_not_called()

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

        runs = CorpusExperimentRunner().run(
            (entry,),
            lambda selected: ExperimentInput(spec=spec, scenario=selected.scenario),
            lambda _: EmptyDecisionComponent(),
            lambda _: ScriptedAnalyst({}),
        )
        result = runs[0].triage_result

        self.assertEqual(result.experiment_run.scenario_ref, entry.scenario_ref)
        self.assertEqual(result.status, "triage_complete")

    def test_validates_scenario_sop_references_against_catalog(self) -> None:
        bundle = load_sop_markdown_bundle_file(
            Path(__file__).parents[1] / "sops" / "frontier-bank" / "requirements.json"
        )
        catalog = SopBundleCatalog((bundle,))

        corpus = load_scenario_corpus(CORPUS_ROOT, sop_catalog=catalog)

        self.assertEqual(len(corpus.entries), 8)
        with self.assertRaisesRegex(ScenarioCorpusError, "does not exist"):
            load_scenario_corpus(CORPUS_ROOT, sop_catalog=SopBundleCatalog())

    def test_runner_attaches_catalog_sop_to_experiment_input(self) -> None:
        bundle = load_sop_markdown_bundle_file(
            Path(__file__).parents[1] / "sops" / "frontier-bank" / "requirements.json"
        )
        entry = load_scenario_corpus(CORPUS_ROOT).select(limit=1)[0]

        runs = CorpusExperimentRunner(
            sop_catalog=SopBundleCatalog((bundle,))
        ).run(
            (entry,),
            lambda selected: ExperimentInput(make_spec(selected.scenario), selected.scenario),
            lambda _: EmptyDecisionComponent(),
            lambda _: ScriptedAnalyst({}),
        )

        self.assertIsNotNone(runs[0].experiment_input.sop_bundle)
        self.assertEqual(runs[0].experiment_input.sop_bundle.bundle, bundle)

    def test_rejects_duplicate_run_ids_before_running_components(self) -> None:
        entries = load_scenario_corpus(CORPUS_ROOT).select(limit=2)
        component_calls = []

        with self.assertRaisesRegex(WorkflowError, "unique run IDs"):
            CorpusExperimentRunner().run(
                entries,
                lambda entry: ExperimentInput(make_spec(entry.scenario), entry.scenario),
                lambda _: component_calls.append(True) or EmptyDecisionComponent(),
                lambda _: ScriptedAnalyst({}),
            )

        self.assertEqual(component_calls, [])


if __name__ == "__main__":
    unittest.main()
