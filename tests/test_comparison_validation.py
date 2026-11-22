"""Verify saved triage pairing controls and corpus treatment consistency."""

import json
import re
import tempfile
import traceback
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from fault_support import LLM_ARMS, TYPESAFE_ARMS, make_harness
from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.actions import ActionExecutionService, execution_input_from_triage
from soc_demo.approvals import RoleApprovalPolicy
from soc_demo.comparison_records import ComparisonError, ComparisonPair
from soc_demo.comparison_validation import validate_pairs
from soc_demo.demo import run_demo
from soc_demo.domain import ArtifactRef, ExperimentArm, RunMode
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunSnapshot
from soc_demo.sops import load_sop_bundle, resolve_sop_bundle
from soc_demo.sqlite_runs import SqliteRunStore
from test_actions import DenyPolicy, RecordingSimulator, make_spec_for_actions
from test_sqlite_runs import make_snapshot
from test_workflow import make_scenario, make_spec


SPEC = "experiment_input.spec."
CONFIG = SPEC + "configuration."
PRIVATE = "private-source-payload"


def paired(snapshots, pair_id="pair-1"):
    return ComparisonPair(pair_id, tuple(s.summary.run_id for s in snapshots)), snapshots


def changed(snapshot, path, value):
    document = snapshot.to_dict()
    record = document
    names = path.split(".")
    for name in names[:-1]:
        record = record[name]
    record[names[-1]] = value
    spec = document["experiment_input"]["spec"]
    triage = document["triage_result"]
    run = triage["experiment_run"]
    for name in ("scenario_ref", "sop_bundle_ref", "configuration_ref"):
        run[name] = spec[name]
    for name in ("workflow_version", "policy_version"):
        triage[name] = spec[name]
    for name in ("mode", "cache_mode", "seed"):
        run[name] = spec["configuration"][name]
    return RunSnapshot(json.dumps(document))


class ComparisonValidationTest(unittest.TestCase):
    def setUp(self):
        self.snapshots = tuple(make_snapshot(arm) for arm in LEGACY_ARMS)
        self.baseline = ExperimentArm.API_ONLY

    def assert_invalid(self, pairs, label, baseline=None):
        with self.assertRaisesRegex(ComparisonError, re.escape(label)) as raised:
            validate_pairs(pairs, self.baseline if baseline is None else baseline)
        self.assertNotIn(PRIVATE, "".join(traceback.format_exception(raised.exception)))

    def test_accepts_captured_successes_and_failures_for_every_arm(self):
        failures = tuple(make_snapshot(arm, run_id=f"failed-{arm.value}", failed=True)
                         for arm in LEGACY_ARMS)
        self.assertTrue(all(snapshot.summary.terminal_outcome == "failed" for snapshot in failures))
        pairs = (paired(self.snapshots), paired(failures, "failures"))
        before = tuple(snapshot.document_json for _, snapshots in pairs for snapshot in snapshots)
        with patch("soc_demo.experiment.ExperimentRunner.run", side_effect=AssertionError), \
                patch("fault_support.ModelStub.generate", side_effect=AssertionError), \
                patch("fault_support.TypeSafeStub.evaluate", side_effect=AssertionError):
            self.assertIsNone(validate_pairs(pairs, self.baseline))
        self.assertEqual(before, tuple(snapshot.document_json
                                       for _, snapshots in pairs for snapshot in snapshots))

    def test_accepts_different_baseline_and_arm_order(self):
        second = tuple(make_snapshot(arm, run_id=f"second-{arm.value}")
                       for arm in reversed(LEGACY_ARMS))
        for baseline in LEGACY_ARMS:
            with self.subTest(baseline=baseline):
                self.assertIsNone(validate_pairs(
                    (paired(self.snapshots), paired(second, "second")), baseline
                ))

    def test_accepts_arm_specific_live_settings_and_per_invocation_budgets(self):
        llm_rates = {"input": "0.001", "output": "0.002"}
        typesafe_rates = {"input": "0.003", "output": "0.004"}
        gemini_settings = {
            "model": "gemini-test", "max_output_tokens": 512, "timeout_seconds": 30,
        }
        typesafe_settings = {"model": "jev-test", "timeout_seconds": 30}

        def with_live_settings(snapshot, *, batch, budget):
            arm = snapshot.summary.arm
            live = {"provider_call_budget": budget}
            if batch or arm in LLM_ARMS:
                live["gemini"] = gemini_settings
                live["llm_rate_card_usd_per_1k"] = llm_rates
            else:
                live["llm_rate_card_usd_per_1k"] = {"input": None, "output": None}
            if batch or arm in TYPESAFE_ARMS:
                live["typesafe"] = typesafe_settings
                live["typesafe_rate_card_usd_per_1k"] = typesafe_rates
            else:
                live["typesafe_rate_card_usd_per_1k"] = {
                    "input": None, "output": None,
                }
            settings = dict(snapshot.to_dict()["experiment_input"]["spec"][
                "configuration"]["settings"])
            settings["live_provider"] = live
            return changed(snapshot, CONFIG + "settings", settings)

        batch_runs = tuple(
            with_live_settings(snapshot, batch=True, budget=8)
            for snapshot in self.snapshots
        )
        separate_runs = tuple(
            with_live_settings(
                make_snapshot(arm, run_id=f"separate-{arm.value}"),
                batch=False,
                budget=0 if arm is ExperimentArm.API_ONLY else 1,
            )
            for arm in LEGACY_ARMS
        )

        self.assertIsNone(validate_pairs(
            (paired(batch_runs), paired(separate_runs, "separate")), self.baseline,
        ))

    def test_live_provider_pricing_must_match_across_arms(self):
        snapshots = []
        for snapshot in self.snapshots:
            document = snapshot.to_dict()
            arm = snapshot.summary.arm
            live = {
                "provider_call_budget": 1,
                "llm_rate_card_usd_per_1k": {"input": "0.001", "output": "0.002"},
                "typesafe_rate_card_usd_per_1k": {"input": "0.003", "output": "0.004"},
            }
            if arm in LLM_ARMS:
                live["gemini"] = {"model": "gemini-test", "max_output_tokens": 512,
                                  "timeout_seconds": 30}
            if arm in TYPESAFE_ARMS:
                live["typesafe"] = {"model": "jev-test", "timeout_seconds": 30}
            settings = dict(document["experiment_input"]["spec"]["configuration"]["settings"])
            settings["live_provider"] = live
            if arm is ExperimentArm.LLM_ONLY:
                live["llm_rate_card_usd_per_1k"] = {
                    "input": "0.009", "output": "0.002",
                }
            snapshots.append(changed(snapshot, CONFIG + "settings", settings))

        self.assert_invalid((paired(tuple(snapshots), "live-pricing"),),
                            "live LLM settings must match")

    def test_mcp_tool_acquisition_config_can_vary_by_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            with SqliteRunStore(Path(directory) / "runs.sqlite3") as store:
                with patch("soc_demo.demo.compare_runs"):
                    run_demo(store)
                snapshots = tuple(
                    store.get(summary.run_id)
                    for summary in store.list_runs()
                    if summary.arm in (ExperimentArm.API_ONLY, ExperimentArm.LLM_ONLY)
                )

        self.assertIsNone(validate_pairs((paired(snapshots),), ExperimentArm.API_ONLY))

    def test_rejects_empty_input_and_invalid_baseline(self):
        self.assert_invalid((), "pairs")
        self.assert_invalid((paired(self.snapshots),), "baseline_arm", baseline="api_only")

    def test_rejects_duplicate_pair_ids(self):
        second = tuple(make_snapshot(arm, run_id=f"second-{arm.value}") for arm in LEGACY_ARMS)
        self.assert_invalid((paired(self.snapshots, PRIVATE), paired(second, PRIVATE)), "pair_id")

    def test_rejects_reused_runs_across_pairs(self):
        second = (self.snapshots[0], make_snapshot(ExperimentArm.API_LLM, run_id="second"))
        self.assert_invalid((paired(self.snapshots), paired(second, "second")), "run_ids")

    def test_requires_loaded_ids_in_exact_descriptor_order(self):
        pair, snapshots = paired(self.snapshots)
        wrong = make_snapshot(run_id=PRIVATE)
        for loaded in ((), snapshots[:-1], snapshots[::-1], (wrong, *snapshots[1:]),
                       (*snapshots, wrong)):
            with self.subTest(count=len(loaded)):
                self.assert_invalid(((pair, loaded),), "run_ids")

    def test_rejects_repeated_arms_and_missing_baseline(self):
        duplicate = make_snapshot(run_id="duplicate-arm")
        self.assert_invalid((paired((self.snapshots[0], duplicate)),), "two distinct arms")
        self.assert_invalid((paired((*self.snapshots, duplicate)),), "exactly once")
        without_baseline = tuple(s for s in self.snapshots if s.summary.arm != self.baseline)
        self.assert_invalid((paired(without_baseline),), "baseline_arm")

    def test_rejects_different_arm_sets_across_pairs(self):
        second = tuple(make_snapshot(arm, run_id=f"second-{arm.value}")
                       for arm in (ExperimentArm.API_ONLY, ExperimentArm.API_LLM))
        self.assert_invalid((paired(self.snapshots), paired(second, "second")), "arm set")

    def test_within_pair_mismatch_matrix(self):
        snapshot = self.snapshots[1]
        spec = snapshot.to_dict()["experiment_input"]["spec"]
        cases = (
            (SPEC + "sop_bundle_ref", {**spec["sop_bundle_ref"], "version": PRIVATE}),
            (SPEC + "workflow_version", PRIVATE),
            (SPEC + "policy_version", PRIVATE),
            (SPEC + "cache_latency_ms", 90),
            (SPEC + "cache_seed", [{"attempt_id": PRIVATE}]),
            (SPEC + "analyst_cost_model", {**spec["analyst_cost_model"], "version": PRIVATE}),
            (SPEC + "review_timing", [{"tier": "tier_1", "queue_delay_ms": 100}]),
            (CONFIG + "seed", 123),
            (CONFIG + "mode", "replay"),
            (CONFIG + "cache_mode", "warm"),
            (CONFIG + "settings", {PRIVATE: {"temperature": 0.5}}),
            ("experiment_input.sop_bundle", {"bundle": PRIVATE}),
            ("triage_result.analyst_version", PRIVATE),
        )
        for path, value in cases:
            with self.subTest(path=path):
                altered = changed(snapshot, path, value)
                self.assert_invalid((paired((self.snapshots[0], altered)),), path.split(".")[-1])

    def test_legacy_snapshots_use_default_optional_controls(self):
        legacy = []
        for snapshot in self.snapshots:
            document = snapshot.to_dict()
            del document["experiment_input"]["spec"]["review_timing"]
            del document["experiment_input"]["decision_contract"]
            legacy.append(RunSnapshot(json.dumps(document)))
        validate_pairs((paired(tuple(legacy)),), self.baseline)
        with self.assertRaisesRegex(ComparisonError, "decision_contract"):
            validate_pairs((paired((legacy[0], self.snapshots[1])),), self.baseline)

    def test_rejects_scenario_reference_mismatch(self):
        different = make_snapshot(ExperimentArm.API_LLM, scenario_id=PRIVATE)
        self.assert_invalid((paired((self.snapshots[0], different)),), "scenario_ref")

    def test_compares_full_scenario_even_with_identical_references(self):
        snapshot = self.snapshots[1]
        document = snapshot.to_dict()
        del document["experiment_input"]["scenario"]["case"]["alerts"][0]["tags"]
        altered = RunSnapshot(json.dumps(document))
        self.assertEqual(
            snapshot.to_dict()["experiment_input"]["spec"]["scenario_ref"],
            altered.to_dict()["experiment_input"]["spec"]["scenario_ref"],
        )
        self.assert_invalid((paired((self.snapshots[0], altered)),), "experiment_input.scenario")

    def test_model_reference_mismatch_matrix(self):
        for name, arms in (("llm_model", LLM_ARMS), ("typesafe_model", TYPESAFE_ARMS)):
            for arm in arms:
                snapshot = next(s for s in self.snapshots if s.summary.arm is arm)
                model = snapshot.to_dict()["experiment_input"]["spec"]["configuration"][name]
                for field in ("provider", "model", "version"):
                    with self.subTest(arm=arm, model=name, field=field):
                        altered = changed(snapshot, CONFIG + name, {**model, field: PRIVATE})
                        selected = tuple(altered if s is snapshot else s for s in self.snapshots)
                        self.assert_invalid((paired(selected),), name)

    def test_requires_model_references_on_relevant_arms(self):
        for name, arms in (("llm_model", LLM_ARMS), ("typesafe_model", TYPESAFE_ARMS)):
            for arm in arms:
                for missing in (False, True):
                    with self.subTest(arm=arm, name=name, missing=missing):
                        snapshot = make_snapshot(arm, failed=True)
                        document = snapshot.to_dict()
                        configuration = document["experiment_input"]["spec"]["configuration"]
                        if missing:
                            del configuration[name]
                        else:
                            configuration[name] = None
                        altered = RunSnapshot(json.dumps(document))
                        self.assert_invalid((paired((self.snapshots[0], altered)),), name)

    def test_model_changes_across_pairs_are_rejected_even_when_each_pair_agrees(self):
        for name, arms in (("llm_model", LLM_ARMS), ("typesafe_model", TYPESAFE_ARMS)):
            with self.subTest(name=name):
                second = []
                for arm in LEGACY_ARMS:
                    snapshot = make_snapshot(arm, run_id=f"second-{arm.value}", failed=True)
                    if arm in arms:
                        spec = snapshot.to_dict()["experiment_input"]["spec"]
                        configuration = spec["configuration"]
                        model = configuration[name]
                        snapshot = changed(snapshot, CONFIG + name, {**model, "model": PRIVATE})
                    second.append(snapshot)
                self.assert_invalid(
                    (paired(self.snapshots), paired(tuple(second), "second")), name
                )

    def test_rejects_model_references_on_unsupported_arms(self):
        for name, supported in (("llm_model", LLM_ARMS), ("typesafe_model", TYPESAFE_ARMS)):
            model = next(s for s in self.snapshots if s.summary.arm in supported).to_dict()[
                "experiment_input"]["spec"]["configuration"][name]
            for snapshot in self.snapshots:
                if snapshot.summary.arm in supported:
                    continue
                with self.subTest(arm=snapshot.summary.arm, name=name):
                    altered = changed(snapshot, CONFIG + name, model)
                    selected = tuple(altered if s is snapshot else s for s in self.snapshots)
                    self.assert_invalid((paired(selected),), name)

    def test_rejects_malformed_model_references(self):
        for name, arms in (("llm_model", LLM_ARMS), ("typesafe_model", TYPESAFE_ARMS)):
            snapshot = next(s for s in self.snapshots if s.summary.arm in arms)
            model = snapshot.to_dict()["experiment_input"]["spec"]["configuration"][name]
            for invalid in (PRIVATE, [], {}, {"provider": PRIVATE},
                            {**model, "provider": False}, {**model, "model": ""},
                            {**model, "version": 1}, {**model, PRIVATE: True}):
                with self.subTest(name=name, invalid=invalid):
                    altered = changed(snapshot, CONFIG + name, invalid)
                    self.assert_invalid((paired((self.snapshots[0], altered)),), name)

    def test_settings_require_strict_json_types_within_pairs(self):
        for left, right in ((0, False), (1, True), (0, 0.0),
                            ({"nested": [0]}, {"nested": [False]})):
            with self.subTest(left=left, right=right):
                snapshots = (
                    changed(self.snapshots[0], CONFIG + "settings", {"option": left}),
                    changed(self.snapshots[1], CONFIG + "settings", {"option": right}),
                )
                self.assert_invalid((paired(snapshots),), "settings")

    def test_settings_require_strict_json_types_across_pairs(self):
        first = tuple(changed(s, CONFIG + "settings", {"option": 0}) for s in self.snapshots)
        second = tuple(changed(
            make_snapshot(arm, run_id=f"second-{arm.value}"), CONFIG + "settings", {"option": False}
        ) for arm in LEGACY_ARMS)
        self.assert_invalid((paired(first), paired(second, "second")), "settings")

    def test_controls_require_strict_json_types(self):
        for path in (SPEC + "cache_latency_ms", SPEC + "cache_seed"):
            with self.subTest(path=path):
                left, right = (0, False) if path.endswith("cache_latency_ms") else ([0], [False])
                snapshots = (changed(self.snapshots[0], path, left),
                             changed(self.snapshots[1], path, right))
                self.assert_invalid((paired(snapshots),), path.split(".")[-1])

    def test_per_arm_configuration_mismatch_matrix(self):
        cases = (
            ("mode", "replay"),
            ("cache_mode", "warm"),
            ("settings", {PRIVATE: True}),
            ("decision_access", {"initial_context": PRIVATE}),
            ("typesafe_placements", [PRIVATE]),
            ("unclassified_option", PRIVATE),
        )
        for name, value in cases:
            with self.subTest(name=name):
                second = tuple(changed(
                    make_snapshot(arm, run_id=f"second-{arm.value}"), CONFIG + name, value
                ) for arm in LEGACY_ARMS)
                label = "configuration" if name == "unclassified_option" else name
                self.assert_invalid((paired(self.snapshots), paired(second, "second")), label)

    def test_profile_setting_variation_requires_an_explicit_allowlist(self):
        changed_runs = []
        for arm in LEGACY_ARMS:
            snapshot = make_snapshot(arm, run_id=f"family-{arm.value}")
            settings = dict(snapshot.to_dict()["experiment_input"]["spec"][
                "configuration"]["settings"])
            settings["mock_script_version"] = "family-specific-mock-v9"
            changed_runs.append(changed(snapshot, CONFIG + "settings", settings))
        pairs = (paired(self.snapshots), paired(tuple(changed_runs), "family-two"))

        with self.assertRaisesRegex(ComparisonError, "configuration.settings"):
            validate_pairs(pairs, self.baseline)

        self.assertIsNone(validate_pairs(
            pairs,
            self.baseline,
            profile_setting_overrides=("mock_script_version",),
        ))

    def test_profile_override_does_not_hide_other_setting_changes(self):
        changed_runs = []
        for arm in LEGACY_ARMS:
            snapshot = make_snapshot(arm, run_id=f"family-{arm.value}")
            settings = dict(snapshot.to_dict()["experiment_input"]["spec"][
                "configuration"]["settings"])
            settings["mock_script_version"] = "family-specific-mock-v9"
            settings["default_enrichment_version"] = "unexpected-enrichment-v9"
            changed_runs.append(changed(snapshot, CONFIG + "settings", settings))

        with self.assertRaisesRegex(ComparisonError, "configuration.settings"):
            validate_pairs(
                (paired(self.snapshots), paired(tuple(changed_runs), "family-two")),
                self.baseline,
                profile_setting_overrides=("mock_script_version",),
            )

    def test_api_only_policy_latency_must_remain_stable(self):
        second = tuple(make_snapshot(arm, run_id=f"second-{arm.value}") for arm in LEGACY_ARMS)
        for missing in (False, True):
            with self.subTest(missing=missing):
                document = second[0].to_dict()
                if missing:
                    del document["experiment_input"]["spec"]["policy_latency_ms"]
                else:
                    document["experiment_input"]["spec"]["policy_latency_ms"] = 10
                altered = RunSnapshot(json.dumps(document))
                self.assert_invalid(
                    (paired(self.snapshots), paired((altered, *second[1:]), "second")),
                    "policy_latency_ms",
                )

    def test_api_only_policy_latency_may_be_absent_for_all_pairs(self):
        pairs = []
        for index in range(2):
            snapshots = []
            for arm in LEGACY_ARMS:
                snapshot = make_snapshot(arm, run_id=f"run-{index}-{arm.value}")
                document = snapshot.to_dict()
                document["experiment_input"]["spec"].pop("policy_latency_ms", None)
                snapshots.append(RunSnapshot(json.dumps(document)))
            pairs.append(paired(tuple(snapshots), f"pair-{index}"))
        self.assertIsNone(validate_pairs(tuple(pairs), self.baseline))

    def test_accepts_varied_scenarios_seeds_versions_labor_and_sops(self):
        pairs = []
        for index in range(3):
            bundle = load_sop_bundle({
                "bundle_id": f"sop-{index}", "version": "1", "root_document_id": "root",
                "documents": [{"document_id": "root", "version": "1", "title": "SOP",
                               "content_markdown": f"Review scenario {index}."}],
                "requirements": [],
            })
            scenario = replace(
                make_scenario(), scenario_id=f"scenario-{index}", title=f"Scenario {index}",
                sop_bundle_ref=ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash),
            )
            snapshots = []
            for arm in LEGACY_ARMS:
                harness = make_harness(arm, scenario)
                spec = harness.experiment_input.spec
                configuration = replace(spec.configuration, seed=index,
                                        configuration_id=f"config-{index}-{arm.value}")
                cost_model = replace(spec.analyst_cost_model, version=f"labor-{index}", rates=tuple(
                    replace(rate, annual_loaded_cost_usd=rate.annual_loaded_cost_usd + index)
                    for rate in spec.analyst_cost_model.rates
                ))
                spec = replace(
                    spec, run_id=f"run-{index}-{arm.value}", configuration=configuration,
                    configuration_ref=ArtifactRef(
                        configuration.configuration_id, "1", f"hash-{index}"
                    ),
                    workflow_version=f"workflow-{index}", policy_version=f"policy-{index}",
                    analyst_cost_model=cost_model, cache_latency_ms=index,
                )
                harness.analyst.version = f"analyst-{index}"
                harness.experiment_input = replace(
                    harness.experiment_input, spec=spec, sop_bundle=resolve_sop_bundle(bundle, {})
                )
                snapshots.append(capture_run(harness.experiment_input, harness.run()))
            pairs.append(paired(tuple(snapshots), f"pair-{index}"))
        self.assertIsNone(validate_pairs(tuple(pairs), self.baseline))

    def test_accepts_different_start_times_for_scripted_live_runs(self):
        arms = (ExperimentArm.API_LLM, ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE)
        snapshots = tuple(make_snapshot(
            arm, mode=RunMode.LIVE, started_at=f"2026-09-17T12:00:0{index}+00:00"
        ) for index, arm in enumerate(arms))
        self.assertIsNone(validate_pairs((paired(snapshots),), ExperimentArm.API_LLM))

    def test_rejects_different_role_approval_policies_for_simulated_actions(self):
        snapshots = []
        for arm, version in (
            (ExperimentArm.API_ONLY, "approval-policy-a"),
            (ExperimentArm.API_LLM, "approval-policy-b"),
        ):
            harness = make_harness(arm, make_scenario())
            triage = harness.run()
            action = ActionExecutionService().execute(
                make_spec_for_actions(DenyPolicy(), RecordingSimulator([])),
                execution_input_from_triage(triage),
            )
            action = replace(
                action, role_approval_policy=RoleApprovalPolicy(version, (), (), ()),
            )
            snapshots.append(capture_run(harness.experiment_input, triage, action))

        self.assert_invalid(
            (paired(tuple(snapshots)),), "action_result.role_approval_policy",
        )

if __name__ == "__main__":
    unittest.main()
