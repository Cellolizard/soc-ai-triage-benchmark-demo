"""Verify paired differences, coverage, and read-only saved-run comparison."""

import json
import unittest
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from fault_support import make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.comparison import compare_runs
from soc_demo.comparison_records import ComparisonError, ComparisonPair
from soc_demo.domain import ExperimentArm, to_json
from soc_demo.models import ModelResponseStatus, ModelUsage
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunStoreError
from soc_demo.sqlite_runs import SqliteRunStore
from test_sqlite_runs import make_snapshot
from test_workflow import make_scenario


class LookupStore:
    def __init__(self, snapshots):
        self.snapshots = {snapshot.summary.run_id: snapshot for snapshot in snapshots}
        self.calls = []

    def get(self, run_id):
        self.calls.append(run_id)
        return self.snapshots.get(run_id)


def pair_for(pair_id, snapshots):
    return ComparisonPair(pair_id, tuple(snapshot.summary.run_id for snapshot in snapshots))


class ComparisonTest(unittest.TestCase):
    def test_compares_all_five_arms_against_explicit_baseline(self):
        snapshots = tuple(make_snapshot(arm) for arm in LEGACY_ARMS)
        store = LookupStore(snapshots)

        report = compare_runs(
            store, (pair_for("trial-1", snapshots),), baseline_arm=ExperimentArm.API_ONLY
        )

        self.assertEqual(report.pair_count, 1)
        self.assertEqual(report.mode.value, "mock")
        self.assertEqual(report.cache_mode.value, "cold")
        self.assertEqual(report.llm_model.model, "gemini-test")
        self.assertEqual(report.typesafe_model.model, "jev-test")
        self.assertEqual(report.comparisons[0].arm, ExperimentArm.API_ONLY)
        self.assertEqual(len(store.calls), 5)
        expected = {
            ExperimentArm.API_ONLY: (0, "0"),
            ExperimentArm.LLM_ONLY: (15, "0.154"),
            ExperimentArm.API_LLM: (10, "0.14"),
            ExperimentArm.API_TYPESAFE: (3, "0.07"),
            ExperimentArm.API_LLM_TYPESAFE: (10, "0.21"),
        }
        for row in report.comparisons:
            with self.subTest(arm=row.arm):
                self.assertEqual(row.execution_latency_delta_ms, expected[row.arm][0])
                self.assertEqual(Decimal(row.total_cost_delta_usd), Decimal(expected[row.arm][1]))
                self.assertEqual(row.known_cost_delta_usd, row.total_cost_delta_usd)
                self.assertEqual(row.content_hash, store.snapshots[row.run_id].content_hash)
                self.assertEqual(
                    row.baseline_content_hash, store.snapshots[row.baseline_run_id].content_hash
                )
        for summary in report.summaries:
            self.assertEqual(summary.aggregate.run_count, 1)
            self.assertEqual(summary.latency_pair_count, 1)
            self.assertEqual(summary.cost_pair_count, 1)

    def test_compares_simulated_action_outcomes_with_triage_measurements(self):
        root = Path(__file__).parents[1]
        profile = load_phishing_experiment_profile(
            root / "profiles/frontier-bank/phishing-mock-v3.json"
        )
        runs = profile.run()
        snapshots = tuple(capture_run(
            run.experiment_input, run.triage_result, run.action_result,
            investigation_config=run.investigation_config,
        ) for run in runs)
        by_scenario = defaultdict(dict)
        for snapshot in snapshots:
            by_scenario[snapshot.summary.scenario_id][snapshot.summary.arm] = (
                snapshot.summary.run_id
            )
        pairs = tuple(ComparisonPair(
            scenario_id,
            tuple(run_ids[arm] for arm in LEGACY_ARMS),
        ) for scenario_id, run_ids in sorted(by_scenario.items()))

        report = compare_runs(
            LookupStore(snapshots), pairs,
            baseline_arm=ExperimentArm.API_ONLY,
        )

        self.assertEqual(report.pair_count, 8)
        self.assertEqual(len(report.comparisons), 8 * len(LEGACY_ARMS))
        for comparison in report.comparisons:
            with self.subTest(arm=comparison.arm):
                expected = int(
                    comparison.metrics.scenario_id == "frontier-phishing-cloud-privileged-001"
                )
                self.assertEqual(comparison.metrics.action_attempt_count, expected)
                self.assertEqual(comparison.metrics.action_success_count, expected)
                self.assertEqual(comparison.metrics.action_dispatch_count, expected)

    def test_non_api_baseline_produces_signed_deltas(self):
        snapshots = tuple(
            make_snapshot(arm) for arm in (ExperimentArm.API_LLM, ExperimentArm.API_ONLY)
        )
        report = compare_runs(
            LookupStore(snapshots), (pair_for("trial", snapshots),),
            baseline_arm=ExperimentArm.API_LLM,
        )

        self.assertEqual(report.comparisons[0].arm, ExperimentArm.API_LLM)
        api_row = report.comparisons[1]
        self.assertEqual(api_row.execution_latency_delta_ms, -10)
        self.assertEqual(Decimal(api_row.total_cost_delta_usd), Decimal("-0.14"))

    def test_failure_costs_and_counts_remain_without_fabricated_deltas(self):
        snapshots = (
            make_snapshot(ExperimentArm.API_ONLY),
            make_snapshot(ExperimentArm.LLM_ONLY, failed=True),
        )
        report = compare_runs(
            LookupStore(snapshots), (pair_for("trial", snapshots),),
            baseline_arm=ExperimentArm.API_ONLY,
        )

        failed = report.comparisons[1]
        self.assertEqual(failed.metrics.terminal_outcome, "failed")
        self.assertEqual(failed.metrics.cost.total_known_cost_usd, "0.024")
        self.assertIsNone(failed.execution_latency_delta_ms)
        self.assertIsNone(failed.total_cost_delta_usd)
        self.assertIsNotNone(failed.known_cost_delta_usd)
        summary = report.summaries[1]
        self.assertEqual(summary.aggregate.failed_run_count, 1)
        self.assertEqual(summary.aggregate.unknown_charge_count, 1)
        self.assertEqual(summary.aggregate.unknown_duration_count, 1)
        self.assertEqual(summary.latency_pair_count, 0)
        self.assertEqual(summary.cost_pair_count, 0)
        self.assertIsNone(summary.mean_execution_latency_delta_ms)
        self.assertIsNone(summary.mean_total_cost_delta_usd)
        self.assertIsNone(json.loads(to_json(report))["comparisons"][1]["total_cost_delta_usd"])

    def test_paired_means_use_matching_samples_not_independent_arm_means(self):
        first = (
            make_snapshot(ExperimentArm.API_ONLY, run_id="api-1"),
            make_snapshot(ExperimentArm.API_LLM, run_id="llm-1"),
        )
        second = (
            make_snapshot(ExperimentArm.API_ONLY, run_id="api-2"),
            make_snapshot(ExperimentArm.API_LLM, run_id="llm-2", failed=True),
        )
        report = compare_runs(
            LookupStore(first + second), (pair_for("first", first), pair_for("second", second)),
            baseline_arm=ExperimentArm.API_LLM,
        )

        api = next(summary for summary in report.summaries if summary.arm is ExperimentArm.API_ONLY)
        self.assertEqual(api.aggregate.run_count, 2)
        self.assertEqual(api.aggregate.latency_sample_count, 2)
        self.assertEqual(api.latency_pair_count, 1)
        self.assertEqual(api.mean_execution_latency_delta_ms, -10)
        self.assertEqual(api.cost_pair_count, 1)
        self.assertEqual(Decimal(api.mean_total_cost_delta_usd), Decimal("-0.14"))
        self.assertNotEqual(api.mean_known_cost_delta_usd, api.mean_total_cost_delta_usd)

    def test_known_duration_failure_remains_an_execution_time_sample(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        response = harness.model.responses["api-llm-decision"]
        harness.model.responses[response.call_id] = replace(
            response, status=ModelResponseStatus.FAILED
        )
        snapshots = (make_snapshot(), capture_run(harness.experiment_input, harness.run()))
        report = compare_runs(
            LookupStore(snapshots), (pair_for("trial", snapshots),),
            baseline_arm=ExperimentArm.API_ONLY,
        )

        self.assertEqual(report.comparisons[1].metrics.terminal_outcome, "failed")
        self.assertEqual(report.comparisons[1].execution_latency_delta_ms, -50)
        self.assertEqual(report.summaries[1].aggregate.failed_run_count, 1)
        self.assertEqual(report.summaries[1].latency_pair_count, 1)

    def test_cost_and_timing_completeness_are_independent(self):
        harness = make_harness(ExperimentArm.API_LLM, make_scenario())
        response = harness.model.responses["api-llm-decision"]
        harness.model.responses[response.call_id] = replace(response, usage=ModelUsage())
        snapshots = (make_snapshot(), capture_run(harness.experiment_input, harness.run()))
        report = compare_runs(
            LookupStore(snapshots), (pair_for("trial", snapshots),),
            baseline_arm=ExperimentArm.API_ONLY,
        )

        self.assertEqual(report.comparisons[1].execution_latency_delta_ms, 10)
        self.assertIsNone(report.comparisons[1].total_cost_delta_usd)
        self.assertEqual(report.summaries[1].latency_pair_count, 1)
        self.assertEqual(report.summaries[1].cost_pair_count, 0)

    def test_reopened_sqlite_comparison_is_reproducible_and_read_only(self):
        snapshots = tuple(make_snapshot(arm) for arm in LEGACY_ARMS)
        pairs = (pair_for("trial", snapshots),)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.sqlite3"
            with SqliteRunStore(path) as store:
                for snapshot in snapshots:
                    store.save(snapshot)
            with SqliteRunStore(path) as store:
                before = path.read_bytes()
                first = compare_runs(store, pairs, baseline_arm=ExperimentArm.API_ONLY)
                second = compare_runs(store, pairs, baseline_arm=ExperimentArm.API_ONLY)
                self.assertEqual(first, second)
                self.assertEqual(to_json(first), to_json(second))
                self.assertEqual(path.read_bytes(), before)

    def test_selection_and_lookup_errors_do_not_silently_drop_runs(self):
        snapshots = tuple(
            make_snapshot(arm) for arm in (ExperimentArm.API_ONLY, ExperimentArm.API_LLM)
        )
        pair = pair_for("trial", snapshots)
        for pairs in (None, (), ("not-a-pair",)):
            with self.subTest(pairs=pairs), self.assertRaises(ComparisonError):
                compare_runs(LookupStore(snapshots), pairs, baseline_arm=ExperimentArm.API_ONLY)
        with self.assertRaisesRegex(ComparisonError, "not found"):
            compare_runs(LookupStore(snapshots[:1]), (pair,), baseline_arm=ExperimentArm.API_ONLY)
        with self.assertRaises(ComparisonError):
            compare_runs(object(), (pair,), baseline_arm=ExperimentArm.API_ONLY)
        with self.assertRaises(ComparisonError):
            compare_runs(LookupStore(snapshots), (pair,), baseline_arm="api_only")
        wrong_value = LookupStore(snapshots)
        wrong_value.snapshots[pair.run_ids[0]] = {}
        with self.assertRaisesRegex(ComparisonError, "RunSnapshot"):
            compare_runs(wrong_value, (pair,), baseline_arm=ExperimentArm.API_ONLY)
        wrong_id = LookupStore(snapshots)
        wrong_id.snapshots[pair.run_ids[0]] = make_snapshot(run_id="different-run")
        with self.assertRaisesRegex(ComparisonError, "match loaded"):
            compare_runs(wrong_id, (pair,), baseline_arm=ExperimentArm.API_ONLY)

        class BrokenStore:
            def get(self, run_id):
                raise RunStoreError("corrupt record")

        with self.assertRaises(RunStoreError):
            compare_runs(BrokenStore(), (pair,), baseline_arm=ExperimentArm.API_ONLY)

    def test_pair_descriptors_require_distinct_explicit_run_ids(self):
        for run_ids in (None, "ab", (), ("one",), ("one", "one"), ("one", "")):
            with self.subTest(run_ids=run_ids), self.assertRaises(ComparisonError):
                ComparisonPair("pair", run_ids)
        with self.assertRaises(ComparisonError):
            ComparisonPair(" ", ("one", "two"))
        ids = ["one", "two"]
        pair = ComparisonPair("pair", ids)
        ids.append("three")
        self.assertEqual(pair.run_ids, ("one", "two"))


if __name__ == "__main__":
    unittest.main()
