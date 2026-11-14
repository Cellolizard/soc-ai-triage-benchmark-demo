"""Pin requested decision treatments across execution and saved membership."""

import copy
import hashlib
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_experiment_storage import make_case_results

from soc_demo import experiment_manifest
from soc_demo.comparison_records import ComparisonError
from soc_demo.decision_bindings import derive_google_decision_factory
from soc_demo.domain import ExperimentArm, ModelReference
from soc_demo.errors import WorkflowError
from soc_demo.experiment import DecisionResult, ExperimentRunner
from soc_demo.experiment_comparison import compare_experiment_runs
from soc_demo.experiment_execution import execute_experiment_profiles
from soc_demo.experiment_manifest import load_experiment_manifest
from soc_demo.failures import RunFailure
from soc_demo.live_providers import LiveProviderClients, ProviderCallBudget
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunSnapshot, RunStoreError
from soc_demo.scenario_profiles import load_corpus_profile
from soc_demo.sqlite_runs import SqliteRunStore
from soc_demo.trace import StageSpan

ROOT = Path(__file__).parents[1]
LEGACY_PATH = ROOT / "experiments/frontier-bank/cross-family-live-v3.json"
EAP_PATH = ROOT / "experiments/frontier-bank/cross-family-decision-eap-v1.json"
GOOGLE_ARMS = ("api_gemini_decision", "api_llm_gemini_decision")
BINDINGS = {
    "typesafe_systemone": {"provider": "typesafe", "model": "jev-latest", "api_revision": "v1"},
    "google_decisions": {
        "provider": "google",
        "model": "gemini-decision-eap",
        "api_revision": "v1beta",
    },
}


@dataclass(kw_only=True)
class ContextClients(LiveProviderClients):
    """Expose the context flag for executor propagation checks."""

    canonical_decision_context: bool = False


class DecisionManifestBindingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.database = self.directory / "runs.sqlite3"

    def document(self, *, google=True, live=True):
        document = json.loads(LEGACY_PATH.read_text())
        document.update(schema_version=5, experiment_id="decision-test", run_group="decision-test")
        document["decision_models"] = copy.deepcopy(BINDINGS)
        if google:
            document["arms"].extend(GOOGLE_ARMS)
        else:
            del document["decision_models"]["google_decisions"]
        if not live:
            document["mode"] = "mock"
        return document

    def load(self, document):
        document = copy.deepcopy(document)
        for profile in document["profiles"]:
            profile["path"] = os.path.relpath(
                (LEGACY_PATH.parent / profile["path"]).resolve(),
                self.directory.resolve(),
            )
        path = self.directory / "manifest.json"
        path.write_text(json.dumps(document))
        return load_experiment_manifest(path)

    def clients(self):
        return SimpleNamespace(
            decision_model_binding={"service": "google_decisions", **BINDINGS["google_decisions"]},
            typesafe_model_reference=ModelReference("typesafe", "jev-latest", "jev-latest"),
        )

    def snapshot(self, manifest):
        snapshots, _ = make_case_results(
            manifest,
            manifest.profiles[0].scenario_ids[0],
            ExperimentArm.API_TYPESAFE,
        )
        document = snapshots[0].to_dict()
        config = document["experiment_input"]["spec"]["configuration"]
        config["typesafe_model"] = {"provider": "typesafe", "model": "jev-latest", "version": None}
        return RunSnapshot(json.dumps(document))

    def test_schema4_canonical_hash_is_frozen_and_has_no_binding(self):
        manifest = load_experiment_manifest(LEGACY_PATH)
        self.assertEqual(
            manifest.manifest_hash,
            "1ea3e2d105d7122ad8b94e31433425485c066a5bcac172e5bb4e66d65b960a9f",
        )
        self.assertNotIn("decision_models", json.loads(manifest.manifest_json))
        self.assertEqual(manifest.decision_models, {})

    def test_schema5_loads_both_services_without_changing_the_pinned_inputs(self):
        document = self.document()
        manifest = self.load(document)
        self.assertEqual(manifest.decision_models, BINDINGS)
        self.assertEqual(tuple(arm.value for arm in manifest.arms), tuple(document["arms"]))
        self.assertEqual(len(manifest.arms), 7)
        manifest.decision_models["google_decisions"]["model"] = "mutated"
        self.assertEqual(manifest.decision_models, BINDINGS)
        changed = self.document()
        changed["decision_models"]["google_decisions"]["model"] = "other-requested-model"
        self.assertNotEqual(self.load(changed).manifest_hash, manifest.manifest_hash)

    def test_schema4_rejects_new_arms_and_schema5_rejects_wrong_service_sets(self):
        documents = []
        old = self.document()
        old["schema_version"] = 4
        del old["decision_models"]
        documents.append(old)
        missing = self.document(google=False)
        del missing["decision_models"]["typesafe_systemone"]
        documents.append(missing)
        extra = self.document(google=False)
        extra["decision_models"]["google_decisions"] = BINDINGS["google_decisions"]
        documents.append(extra)
        wrong = self.document(google=False)
        wrong["decision_models"] = {"google_decisions": BINDINGS["google_decisions"]}
        documents.append(wrong)
        for document in documents:
            with (
                self.subTest(arms=document["arms"]),
                self.assertRaisesRegex(WorkflowError, "schema|service"),
            ):
                self.load(document)

    def test_schema5_requires_matching_provider_revision_and_nonempty_requested_model(self):
        for service, wrong_provider, wrong_revision in (
            ("typesafe_systemone", "google", "v1beta"),
            ("google_decisions", "typesafe", "v1"),
        ):
            for field, value in (
                ("provider", wrong_provider),
                ("api_revision", wrong_revision),
                ("model", ""),
                ("model", "  "),
                ("model", None),
            ):
                document = self.document()
                document["decision_models"][service][field] = value
                with (
                    self.subTest(service=service, field=field, value=value),
                    self.assertRaisesRegex(WorkflowError, "decision"),
                ):
                    self.load(document)
        document = self.document(live=False)
        with self.assertRaisesRegex(WorkflowError, "live"):
            self.load(document)

    def test_client_mismatch_fails_before_any_profile_work_including_baseline(self):
        manifest = self.load(self.document())
        for service in BINDINGS:
            clients = self.clients()
            if service == "google_decisions":
                clients.decision_model_binding["model"] = "wrong-model"
            else:
                clients.typesafe_model_reference = ModelReference("typesafe", "wrong-model", None)
            with (
                self.subTest(service=service),
                patch(
                    "soc_demo.experiment_execution.load_corpus_profile",
                ) as load_profile,
                self.assertRaisesRegex(WorkflowError, "decision.*binding"),
            ):
                execute_experiment_profiles(Mock(), manifest, live_provider_clients=clients)
            load_profile.assert_not_called()

    def test_missing_or_wrong_service_client_binding_fails_before_work(self):
        manifest = self.load(self.document())
        for binding in (
            None,
            {"service": "typesafe_systemone", **BINDINGS["google_decisions"]},
            {"service": "google_decisions", **BINDINGS["google_decisions"], "api_revision": "v1"},
        ):
            clients = self.clients()
            clients.decision_model_binding = binding
            with (
                self.subTest(binding=binding),
                patch(
                    "soc_demo.experiment_execution.load_corpus_profile",
                ) as load_profile,
                self.assertRaisesRegex(WorkflowError, "decision.*binding"),
            ):
                execute_experiment_profiles(Mock(), manifest, live_provider_clients=clients)
            load_profile.assert_not_called()

    def test_preflight_checks_only_invocation_arms_after_validating_full_manifest(self):
        manifest = self.load(self.document())
        profile = Mock()
        profile.run.side_effect = RuntimeError("reached profile")
        with (
            patch("soc_demo.experiment_execution.load_corpus_profile", return_value=profile),
            patch("soc_demo.experiment_execution._validate_profile_pin"),
            self.assertRaisesRegex(RuntimeError, "reached profile"),
        ):
            execute_experiment_profiles(Mock(), manifest, arms=(ExperimentArm.API_ONLY,))
        profile.run.assert_called_once()

    def test_loaded_arm_tampering_cannot_bypass_missing_service_preflight(self):
        manifest = self.load(self.document(google=False))
        manifest = replace(manifest, arms=(*manifest.arms, ExperimentArm(GOOGLE_ARMS[0])))
        with (
            patch(
                "soc_demo.experiment_execution.load_corpus_profile",
                side_effect=AssertionError("profile accessed before binding validation"),
            ),
            self.assertRaisesRegex(WorkflowError, "decision.*binding"),
        ):
            execute_experiment_profiles(Mock(), manifest, live_provider_clients=self.clients())

    def test_schema5_clones_clients_for_canonical_context_and_schema4_keeps_instance(self):
        manifests = (load_experiment_manifest(LEGACY_PATH), self.load(self.document(google=False)))
        for manifest in manifests:
            version = json.loads(manifest.manifest_json)["schema_version"]
            clients = ContextClients(budget=ProviderCallBudget(1))
            profile = Mock()
            profile.with_live_provider_clients.return_value = profile
            profile.run.side_effect = RuntimeError("reached profile")
            with (
                self.subTest(schema=version),
                patch("soc_demo.experiment_execution.load_corpus_profile", return_value=profile),
                patch("soc_demo.experiment_execution._validate_profile_pin"),
                self.assertRaisesRegex(RuntimeError, "reached profile"),
            ):
                execute_experiment_profiles(
                    Mock(),
                    manifest,
                    arms=(ExperimentArm.API_ONLY,),
                    live_provider_clients=clients,
                )
            supplied = profile.with_live_provider_clients.call_args.args[0]
            self.assertEqual(supplied.canonical_decision_context, version == 5)
            self.assertFalse(clients.canonical_decision_context)
            self.assertIs(supplied.budget, clients.budget)
            if version == 4:
                self.assertIs(supplied, clients)
            else:
                self.assertIsNot(supplied, clients)

    def test_membership_write_binds_jev_and_rejects_tampering_atomically(self):
        manifest = self.load(self.document(google=False, live=False))
        snapshot = self.snapshot(manifest)
        tampered = snapshot.to_dict()
        tampered["experiment_input"]["spec"]["configuration"]["typesafe_model"]["model"] = "other"
        with SqliteRunStore(self.database) as store:
            with self.assertRaisesRegex(RunStoreError, "decision.*binding"):
                store.save_experiment_runs(manifest, (RunSnapshot(json.dumps(tampered)),))
            self.assertEqual(store.list_runs(), ())
            self.assertIsNone(store.get_experiment_manifest(manifest.experiment_id))
            store.save_experiment_runs(manifest, (snapshot,))
            memberships = store.list_experiment_memberships(manifest.experiment_id, trial_index=0)
            self.assertEqual(len(memberships), 1)

    def test_membership_read_rejects_rehashed_binding_tampering(self):
        manifest = self.load(self.document(google=False, live=False))
        snapshot = self.snapshot(manifest)
        with SqliteRunStore(self.database) as store:
            store.save_experiment_runs(manifest, (snapshot,))
        document = snapshot.to_dict()
        document["experiment_input"]["spec"]["configuration"]["typesafe_model"]["model"] = "other"
        tampered = RunSnapshot(json.dumps(document))
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "UPDATE runs SET document_json = ?, content_hash = ?",
                (tampered.document_json, tampered.content_hash),
            )
        with SqliteRunStore(self.database) as store:
            with self.assertRaisesRegex(RunStoreError, "decision.*binding"):
                store.list_experiment_memberships(manifest.experiment_id, trial_index=0)

    def test_saved_google_failure_still_requires_full_requested_binding(self):
        document = self.document()
        # A failure has no response model. The requested treatment remains mandatory.
        config = {
            "arm": GOOGLE_ARMS[0],
            "mode": "live",
            "typesafe_model": None,
            "settings": {
                "decision_model": {
                    "service": "google_decisions",
                    **BINDINGS["google_decisions"],
                }
            },
        }
        snapshot = {
            "experiment_input": {"spec": {"configuration": config}},
            "triage_result": {"failure": {"kind": "provider_error"}},
        }
        validate = experiment_manifest.validate_snapshot_decision_binding
        validate(document, snapshot)
        for field, value in (
            ("service", "typesafe_systemone"),
            ("provider", "typesafe"),
            ("model", "other"),
            ("api_revision", "v1"),
        ):
            changed = copy.deepcopy(snapshot)
            settings = changed["experiment_input"]["spec"]["configuration"]["settings"]
            settings["decision_model"][field] = value
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(WorkflowError, "decision.*binding"),
            ):
                validate(document, changed)
        del config["settings"]["decision_model"]
        with self.assertRaisesRegex(WorkflowError, "decision.*binding"):
            validate(document, snapshot)

    def test_live_jev_snapshot_binds_both_config_and_live_settings(self):
        document = self.document(google=False)
        config = {
            "arm": "api_typesafe",
            "mode": "live",
            "typesafe_model": {"provider": "typesafe", "model": "jev-latest", "version": None},
            "settings": {"live_provider": {"typesafe": {"model": "jev-latest"}}},
        }
        snapshot = {"experiment_input": {"spec": {"configuration": config}}}
        validate = experiment_manifest.validate_snapshot_decision_binding
        validate(document, snapshot)
        config["settings"]["live_provider"]["typesafe"]["model"] = "other"
        with self.assertRaisesRegex(WorkflowError, "decision.*binding"):
            validate(document, snapshot)

    def test_google_snapshot_cannot_record_mock_mode_under_live_binding(self):
        manifest = self.load(self.document())
        snapshot = self.failed_snapshot(manifest, GOOGLE_ARMS[0]).to_dict()
        snapshot["experiment_input"]["spec"]["configuration"]["mode"] = "mock"
        with self.assertRaisesRegex(WorkflowError, "decision.*binding"):
            experiment_manifest.validate_snapshot_decision_binding(
                json.loads(manifest.manifest_json),
                snapshot,
            )

    def failed_snapshot(self, manifest, wire_arm):
        profile = load_corpus_profile(manifest.profiles[0].path)
        entry = next(
            entry
            for entry in profile.entries
            if entry.scenario.scenario_id == manifest.profiles[0].scenario_ids[0]
        )
        arm = ExperimentArm(wire_arm)
        source = profile.factories[ExperimentArm.API_TYPESAFE]
        if wire_arm == GOOGLE_ARMS[1]:
            source = profile.factories[ExperimentArm.API_LLM_TYPESAFE]
        factory = derive_google_decision_factory(
            source,
            arm,
            binding={"service": "google_decisions", **manifest.decision_models["google_decisions"]},
        )
        configuration = replace(
            factory.configuration,
            settings={
                **factory.configuration.settings,
                "decision_postprocessors": (),
            },
        )
        factory = replace(factory, configuration=configuration, run_group=manifest.run_group)
        experiment_input = factory(entry)
        failure = DecisionResult(
            decision=None,
            stage_spans=(StageSpan("failed-decision", "policy_evaluation", 0, 0),),
            failure=RunFailure("failed-decision", "provider_error", "RuntimeError"),
        )
        component = SimpleNamespace(decide=lambda _: failure)
        result = ExperimentRunner().run(
            experiment_input,
            component,
            factory.analyst_for(experiment_input),
        )
        return capture_run(experiment_input, result)

    def test_google_failure_memberships_bind_both_arms_on_write_and_read(self):
        manifest = self.load(self.document())
        for wire_arm in GOOGLE_ARMS:
            with self.subTest(arm=wire_arm):
                snapshot = self.failed_snapshot(manifest, wire_arm)
                self.assertEqual(snapshot.summary.terminal_outcome, "failed")
                self.assertEqual(snapshot.to_dict()["triage_result"]["typesafe_responses"], [])
                changed = snapshot.to_dict()
                config = changed["experiment_input"]["spec"]["configuration"]
                config["settings"]["decision_model"]["model"] = "other-requested-model"
                tampered = RunSnapshot(json.dumps(changed))
                database = self.directory / (wire_arm + ".sqlite3")
                with SqliteRunStore(database) as store:
                    with self.assertRaisesRegex(RunStoreError, "decision.*binding"):
                        store.save_experiment_runs(manifest, (tampered,))
                    self.assertEqual(store.list_runs(), ())
                    store.save_experiment_runs(manifest, (snapshot,))
                    self.assertEqual(
                        len(
                            store.list_experiment_memberships(
                                manifest.experiment_id,
                                trial_index=0,
                            )
                        ),
                        1,
                    )
                with closing(sqlite3.connect(database)) as connection, connection:
                    connection.execute(
                        "UPDATE runs SET document_json = ?, content_hash = ?",
                        (tampered.document_json, tampered.content_hash),
                    )
                with SqliteRunStore(database) as store:
                    with self.assertRaisesRegex(RunStoreError, "decision.*binding"):
                        store.list_experiment_memberships(manifest.experiment_id, trial_index=0)

    def test_stored_manifest_read_rejects_rehashed_missing_service(self):
        manifest = self.load(self.document(google=False, live=False))
        with SqliteRunStore(self.database) as store:
            store.register_experiment(manifest)
        document = json.loads(manifest.manifest_json)
        document["decision_models"] = {}
        encoded = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute(
                "UPDATE experiment_manifests SET manifest_json = ?, manifest_hash = ?",
                (encoded, digest),
            )
        with SqliteRunStore(self.database) as store:
            reads = (
                lambda: store.get_experiment_manifest(manifest.experiment_id),
                store.list_experiment_manifests,
                lambda: store.list_experiment_memberships(manifest.experiment_id, trial_index=0),
            )
            for read in reads:
                with self.subTest(read=read), self.assertRaisesRegex(RunStoreError, "manifest"):
                    read()

    def test_comparison_checks_bindings_even_with_incomplete_membership(self):
        manifest = self.load(self.document(google=False, live=False))
        snapshot = self.snapshot(manifest)
        with SqliteRunStore(self.database) as store:
            store.save_experiment_runs(manifest, (snapshot,))
            memberships = store.list_experiment_memberships(manifest.experiment_id, trial_index=0)
            stored = store.get_experiment_manifest(manifest.experiment_id)
            report = compare_experiment_runs(store, manifest.experiment_id, trial_index=0)
        self.assertEqual(report.paired_case_count, 0)
        tampered = snapshot.to_dict()
        tampered["experiment_input"]["spec"]["configuration"]["typesafe_model"]["model"] = "other"
        fake_store = Mock()
        fake_store.get_experiment_manifest.return_value = stored
        fake_store.list_experiment_memberships.return_value = memberships
        fake_store.get.return_value = RunSnapshot(json.dumps(tampered))
        with self.assertRaisesRegex(ComparisonError, "decision.*binding"):
            compare_experiment_runs(fake_store, manifest.experiment_id, trial_index=0)

    def test_eap_manifest_reuses_exact_live_v3_inputs_and_separate_cohort(self):
        legacy = json.loads(LEGACY_PATH.read_text())
        fresh = json.loads(EAP_PATH.read_text())
        self.assertEqual(fresh["profiles"], legacy["profiles"])
        self.assertNotEqual(fresh["experiment_id"], legacy["experiment_id"])
        self.assertNotEqual(fresh["run_group"], legacy["run_group"])
        self.assertEqual(fresh["arms"], legacy["arms"] + list(GOOGLE_ARMS))
        self.assertEqual(load_experiment_manifest(EAP_PATH).decision_models, BINDINGS)


if __name__ == "__main__":
    unittest.main()
