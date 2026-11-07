"""Verify shared evidence, routed work, and durable data-handling outcomes."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.domain import ExperimentArm
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenario_profiles import load_corpus_profile
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]


class InsiderRiskProfileTest(unittest.TestCase):
    def test_insider_arms_share_process_and_preserve_approval_release_trace(self):
        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/insider-risk-mock-v1.json")
        runs = profile.run()
        self.assertEqual({run.experiment_input.spec.configuration.arm for run in runs}, set(LEGACY_ARMS))
        self.assertEqual(len({run.experiment_input.spec.scenario_ref.content_hash for run in runs}), 1)
        for run in runs:
            with self.subTest(arm=run.experiment_input.spec.configuration.arm):
                self.assertIsNone(run.triage_result.failure)
                judgments = {j.question_id: j.value for j in run.triage_result.experiment_run.decisions[0].judgments}
                self.assertEqual(judgments["transfer_outcome"], "unknown")
                self.assertEqual(judgments["authorization_scope"], "unclear")
                trace = run.triage_result.approval_simulation
                self.assertIsNotNone(trace)
                self.assertEqual(len(trace.result.approval_records), 2)
                self.assertEqual(trace.release_decision.outcome.value, "allowed")
                self.assertIsNotNone(run.action_result)
                snapshot = capture_run(run.experiment_input, run.triage_result, run.action_result,
                                       investigation_config=run.investigation_config)
                with TemporaryDirectory() as directory:
                    with SqliteRunStore(Path(directory) / "runs.sqlite3") as store:
                        store.save(snapshot)
                        self.assertEqual(store.get(snapshot.summary.run_id).content_hash, snapshot.content_hash)

    def test_mcp_snapshot_cannot_hide_an_early_release_lookup(self):
        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/insider-risk-mock-v1.json")
        run, = profile.run(arms=(ExperimentArm.LLM_ONLY,))
        document = capture_run(run.experiment_input, run.triage_result, run.action_result,
                               investigation_config=run.investigation_config).to_dict()
        for key in ("triage_result", "action_result"):
            for attempt in document[key]["experiment_run"]["enrichment_attempts"]:
                if attempt["operation"] == "export_scope_release_check":
                    attempt["attempted_at"] = document["experiment_input"]["spec"]["started_at"]
        with self.assertRaisesRegex(RunFormatError, "release lookups must follow approval"):
            RunSnapshot(json.dumps(document))

    def test_hybrid_routes_facts_to_automation_and_only_selected_overlap_to_models(self):
        profile = load_corpus_profile(ROOT / "profiles/frontier-bank/insider-risk-mock-v1.json")
        run, = profile.run(arms=(ExperimentArm.API_LLM_TYPESAFE,))
        config = run.experiment_input.spec.configuration.settings["decision_routing"]
        routes = {item["question_id"]: item for item in config["routes"]}
        self.assertEqual(routes["identity_attribution"]["primary_executor"], "api_automation")
        self.assertEqual(routes["incident_assessment"]["primary_executor"], "llm")
        self.assertEqual(routes["containment_eligibility"]["primary_executor"], "typesafe")
        self.assertEqual(routes["containment_eligibility"]["comparison_executors"], ["llm"])
        self.assertEqual(len(run.triage_result.typesafe_requests), 1)
        self.assertEqual(len(run.triage_result.typesafe_requests[0].questions), 1)
