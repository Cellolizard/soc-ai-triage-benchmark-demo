"""Verify reproducible corpus inputs and shared analyst simulation controls."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.api_contracts import WorkflowSpec
from soc_demo.comparison import compare_runs
from soc_demo.comparison_records import ComparisonPair
from soc_demo.corpus_configuration import CorpusRunFactory
from soc_demo.domain import (
    AnalystTier,
    CacheMode,
    DecisionRecord,
    EnrichmentAttempt,
    ExperimentArm,
    ReviewOutcome,
    RunMode,
)
from soc_demo.errors import WorkflowError
from soc_demo.experiment import DecisionResult, ReviewSpec, ReviewStep, ScriptedResolution
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.run_capture import capture_run
from soc_demo.scenario_corpus import load_scenario_corpus, scenario_reference
from soc_demo.scenario_execution import CorpusExperimentRunner
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from soc_demo.sqlite_runs import SqliteRunStore
from test_workflow import make_configuration, make_cost_model, make_scenario


ROOT = Path(__file__).parents[1]


class ReviewComponent:
    def decide(self, experiment_input):
        return DecisionResult(
            decision=DecisionRecord(
                "decision", "test", experiment_input.spec.started_at,
            ),
            review_specs=(ReviewSpec(
                "review", "Review the synthetic case.", ("escalate", "approve", "reject"),
                (ReviewStep(AnalystTier.TIER_1, 1, 2), ReviewStep(AnalystTier.TIER_2, 3, 4)),
            ),),
        )


class CorpusConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.entries = load_scenario_corpus(ROOT / "scenarios/frontier-bank/phishing").select(
            limit=2
        )
        self.factory = CorpusRunFactory(
            run_group="corpus-test",
            configuration=make_configuration(),
            configuration_version="1",
            trial_index=0,
            workflow_version="workflow-v1",
            policy_version="policy-v1",
            analyst_cost_model=make_cost_model(),
            review_timing=(
                ReviewStep(AnalystTier.TIER_1, 100, 72_000),
                ReviewStep(AnalystTier.TIER_2, 200, 144_000),
                ReviewStep(AnalystTier.TIER_3, 300, 216_000),
            ),
            analyst_version="analyst-test-v1",
            analyst_responses={
                entry.scenario.scenario_id: {
                    "review-tier_1": ScriptedResolution(ReviewOutcome.ESCALATED, "escalate"),
                    "review-tier_2": ScriptedResolution(outcome, response),
                }
                for entry, (outcome, response) in zip(
                    self.entries,
                    ((ReviewOutcome.APPROVED, "approve"), (ReviewOutcome.REJECTED, "reject")),
                )
            },
            policy_latency_ms=10,
            cache_latency_ms=5,
        )

    def test_identity_is_stable_across_order_and_distinct_across_arms_and_trials(self):
        identities = set()
        seeds = {}
        for trial_index in (0, 1):
            for arm in LEGACY_ARMS:
                configuration = make_harness(
                    arm, make_scenario()
                ).experiment_input.spec.configuration
                factory = replace(
                    self.factory, configuration=configuration, trial_index=trial_index
                )
                ordered = tuple(factory(entry) for entry in self.entries)
                reversed_inputs = tuple(factory(entry) for entry in reversed(self.entries))
                self.assertEqual(ordered, tuple(reversed(reversed_inputs)))
                for entry, experiment_input in zip(self.entries, ordered):
                    spec = experiment_input.spec
                    key = (entry.scenario_ref, trial_index)
                    self.assertEqual(
                        spec.configuration.seed, seeds.setdefault(key, spec.configuration.seed)
                    )
                    self.assertEqual(isinstance(spec, WorkflowSpec), arm is ExperimentArm.API_ONLY)
                    self.assertEqual(spec.started_at, entry.scenario.case.opened_at)
                    self.assertNotIn(spec.run_id, identities)
                    identities.add(spec.run_id)
        self.assertEqual(len(set(seeds.values())), 4)
        regrouped = replace(self.factory, run_group="another-group")(self.entries[0])
        original = self.factory(self.entries[0])
        self.assertNotEqual(regrouped.spec.run_id, original.spec.run_id)
        self.assertEqual(regrouped.spec.configuration.seed, original.spec.configuration.seed)

    def test_changed_controls_and_scenario_content_change_identity(self):
        original = self.factory(self.entries[0])
        cost_model = self.factory.analyst_cost_model
        changes = (
            {"configuration": replace(self.factory.configuration, seed=8)},
            {"configuration_version": "2"},
            {"workflow_version": "workflow-v2"},
            {"policy_version": "policy-v2"},
            {"analyst_version": "analyst-v2"},
            {"policy_latency_ms": 11},
            {"cache_latency_ms": 6},
            {"review_timing": tuple(replace(step, queue_delay_ms=0)
                                    for step in self.factory.review_timing)},
            {"analyst_cost_model": replace(cost_model, rates=tuple(
                replace(rate, annual_loaded_cost_usd="208000") for rate in cost_model.rates
            ))},
            {"analyst_responses": {entry.scenario.scenario_id: {} for entry in self.entries}},
            {"decision_contract": phishing_decision_contract()},
        )
        for change in changes:
            with self.subTest(field=next(iter(change))):
                modified = replace(self.factory, **change)(self.entries[0])
                self.assertNotEqual(original.spec.run_id, modified.spec.run_id)
                self.assertNotEqual(
                    original.spec.configuration_ref, modified.spec.configuration_ref
                )
        scenario = replace(self.entries[0].scenario, title="Revised case")
        revised_entry = replace(
            self.entries[0], scenario=scenario, scenario_ref=scenario_reference(scenario)
        )
        self.assertNotEqual(original.spec.run_id, self.factory(revised_entry).spec.run_id)
        original.spec.configuration.settings["corpus_execution"]["analyst_responses"].clear()
        original.scenario.enrichment_fixtures[0].response.clear()
        fresh = self.factory(self.entries[0])
        self.assertTrue(fresh.scenario.enrichment_fixtures[0].response)
        self.assertTrue(fresh.spec.configuration.settings["corpus_execution"]["analyst_responses"])
        self.assertEqual(fresh.spec.run_id, original.spec.run_id)

        contract = phishing_decision_contract()
        contracted = replace(self.factory, decision_contract=contract)
        first = contracted(self.entries[0])
        contract.questions[0].choices.clear()
        first.decision_contract.questions[0].choices.clear()
        second = contracted(self.entries[0])
        self.assertTrue(second.decision_contract.questions[0].choices)
        self.assertEqual(first.spec.run_id, second.spec.run_id)
        changed_question = replace(
            second.decision_contract.questions[0], prompt="Assess the preserved message."
        )
        changed_contract = replace(
            second.decision_contract,
            questions=(changed_question, *second.decision_contract.questions[1:]),
        )
        changed_input = replace(contracted, decision_contract=changed_contract)(self.entries[0])
        self.assertNotEqual(second.spec.configuration_ref, changed_input.spec.configuration_ref)
        self.assertNotEqual(second.spec.run_id, changed_input.spec.run_id)

    def test_recorded_reviews_drive_metrics_and_remain_comparable_after_storage(self):
        catalog = SopBundleCatalog((load_sop_markdown_bundle_file(
            ROOT / "sops/frontier-bank/requirements.json"
        ),))
        runner = CorpusExperimentRunner(sop_catalog=catalog)
        pairs = []
        with (TemporaryDirectory() as directory,
              SqliteRunStore(Path(directory) / "runs.db") as store):
            for trial in (0, 1):
                by_arm = []
                for arm in (ExperimentArm.API_ONLY, ExperimentArm.API_LLM):
                    factory = replace(
                        self.factory, configuration=make_configuration(arm=arm), trial_index=trial
                    )
                    runs = runner.run(
                        self.entries, factory, lambda _: ReviewComponent(), factory.analyst_for
                    )
                    snapshots = []
                    for index, run in enumerate(runs):
                        requests = run.triage_result.experiment_run.review_requests
                        self.assertEqual(len(requests), 2)
                        self.assertEqual(requests[-1].resolution.outcome,
                                         (ReviewOutcome.APPROVED, ReviewOutcome.REJECTED)[index])
                        self.assertIsNotNone(run.experiment_input.sop_bundle)
                        snapshot = capture_run(run.experiment_input, run.triage_result)
                        self.assertEqual(snapshot.metrics.total_latency_ms, 216_300)
                        self.assertEqual(snapshot.metrics.cost.analyst_cost_usd, "4")
                        self.assertEqual(requests[0].queue_delay_ms, 100)
                        self.assertEqual(requests[1].active_handling_time_ms, 144_000)
                        snapshots.append(snapshot)
                    store.save_many(snapshots)
                    by_arm.append(snapshots)
                pairs.extend(
                    ComparisonPair(f"trial-{trial}-scenario-{index}", tuple(
                        snapshots[index].summary.run_id for snapshots in by_arm
                    )) for index in range(len(self.entries))
                )
            report = compare_runs(store, pairs, baseline_arm=ExperimentArm.API_ONLY)
            self.assertEqual(report.pair_count, 4)
            self.assertEqual(report.summaries[1].mean_total_cost_delta_usd, "0")

    def test_missing_scripts_fail_before_execution_and_never_imply_approval(self):
        incomplete = replace(self.factory, analyst_responses={
            self.entries[0].scenario.scenario_id: {}
        })
        components = Mock()
        with self.assertRaisesRegex(WorkflowError, "no analyst script"):
            CorpusExperimentRunner().run(
                self.entries, incomplete, components, incomplete.analyst_for
            )
        components.assert_not_called()
        with self.assertRaisesRegex(WorkflowError, "no scripted response"):
            CorpusExperimentRunner().run(
                self.entries[:1], incomplete, lambda _: ReviewComponent(), incomplete.analyst_for
            )

    def test_warm_cache_inputs_are_explicit_and_pinned_per_scenario(self):
        entry = self.entries[0]
        fixture = entry.scenario.enrichment_fixtures[0]
        seed = EnrichmentAttempt(
            attempt_id="seed", fixture_id=fixture.fixture_id, provider=fixture.provider,
            operation=fixture.operation, target=fixture.target, attempted_at=fixture.observed_at,
            observed_at=fixture.observed_at, evidence_status=fixture.evidence_status,
            attempt_number=1, simulated_latency_ms=0, response={"seeded": True},
        )
        factory = replace(
            self.factory,
            configuration=replace(self.factory.configuration, cache_mode=CacheMode.WARM),
            cache_seeds={entry.scenario.scenario_id: (seed,)},
        )
        prepared = factory(entry)
        self.assertEqual(prepared.spec.cache_seed, (seed,))
        with self.assertRaisesRegex(WorkflowError, "no warm-cache seed"):
            factory(self.entries[1])
        revised = replace(factory, cache_seeds={
            entry.scenario.scenario_id: (replace(seed, response={"seeded": False}),)
        })(entry)
        self.assertNotEqual(prepared.spec.run_id, revised.spec.run_id)
        prepared.spec.cache_seed[0].response.clear()
        self.assertEqual(factory(entry).spec.cache_seed[0].response, {"seeded": True})

    def test_rejects_incomplete_or_unrecordable_controls(self):
        cases = (
            ({"review_timing": self.factory.review_timing[:1]}, "every analyst tier"),
            ({"configuration": replace(self.factory.configuration,
                                       settings={"corpus_execution": {}})}, "reserved key"),
            ({"configuration": replace(self.factory.configuration,
                                       settings={"temperature": float("nan")})}, "finite JSON"),
            ({"configuration": replace(self.factory.configuration,
                                       settings={"nested": {1: "value"}})}, "string keys"),
        )
        for change, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(WorkflowError, message):
                replace(self.factory, **change)

    def test_live_mode_is_pinned_in_corpus_input(self):
        factory = replace(
            self.factory,
            configuration=replace(self.factory.configuration, mode=RunMode.LIVE),
        )

        experiment_input = factory(self.entries[0])

        self.assertIs(experiment_input.spec.configuration.mode, RunMode.LIVE)


if __name__ == "__main__":
    unittest.main()
