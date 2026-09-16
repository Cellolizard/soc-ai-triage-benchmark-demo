import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.domain import ArtifactRef, EnrichmentAccess, ExperimentArm
from soc_demo.scenarios import (
    ScenarioLoadError,
    derive_trial_seed,
    load_scenario,
    load_scenario_file,
    loads_scenario,
    random_stream,
    scenario_fingerprint,
    trial_seeds,
    validate_scenario_ref,
)


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def scenario_payload() -> dict:
    return {
        "scenario_id": "scenario-phishing-001",
        "version": "1.0",
        "title": "Synthetic malicious link report",
        "family": "phishing",
        "severity": "high",
        "environment": {
            "environment_id": "frontier-lab",
            "enterprise_name": "Frontier Bank",
            "jurisdictions": ["US", "UK", "CH", "UAE"],
            "security_executive": "CISO",
            "it_executive": "CIO",
            "teams": ["Security Operations", "Cloud Platform"],
            "technology_systems": ["Google Cloud", "CrowdStrike", "Google SecOps"],
            "sensitive_enclaves": ["payments"],
        },
        "case": {
            "case_id": "case-phishing-001",
            "status": "open",
            "opened_at": TIMESTAMP,
            "alerts": [
                {
                    "alert_id": "alert-phishing-001",
                    "source_namespace": "google-workspace-lab",
                    "source_product": "Google Workspace",
                    "alert_type": "user_reported_phishing",
                    "severity": "high",
                    "created_at": TIMESTAMP,
                    "event_ids": ["event-phishing-001"],
                    "entity_ids": ["entity-url-001", "entity-user-001"],
                    "raw_payload": {"synthetic": True},
                    "tags": ["user_report"],
                }
            ],
            "events": [
                {
                    "event_id": "event-phishing-001",
                    "source_namespace": "google-workspace-lab",
                    "event_type": "email_report",
                    "occurred_at": TIMESTAMP,
                    "payload": {"message_id": "synthetic-message-001"},
                }
            ],
            "entities": [
                {
                    "entity_id": "entity-url-001",
                    "source_namespace": "google-workspace-lab",
                    "entity_type": "url",
                    "value": "https://example.invalid/login",
                    "normalized_value": "https://example.invalid/login",
                },
                {
                    "entity_id": "entity-user-001",
                    "source_namespace": "google-workspace-lab",
                    "entity_type": "user",
                    "value": "analyst@example.invalid",
                    "normalized_value": "analyst@example.invalid",
                },
            ],
        },
        "sop_bundle_ref": {
            "artifact_id": "sop-phishing",
            "version": "1.0",
            "content_hash": "hash-sop-phishing",
        },
        "enrichment_fixtures": [
            {
                "fixture_id": "fixture-url-reputation-001",
                "provider": "VirusTotal",
                "operation": "url_lookup",
                "target": "https://example.invalid/login",
                "observed_at": TIMESTAMP,
                "evidence_status": "available",
                "modeled_latency_ms": 75,
                "response": {"reputation": "malicious"},
            }
        ],
        "fault_schedule": [],
        "sampling_tags": ["clear", "malicious"],
        "metadata": {"holdout": False},
    }


class ScenarioLoaderTest(unittest.TestCase):
    def test_loads_nested_scenario_records(self) -> None:
        scenario = load_scenario(scenario_payload())

        self.assertEqual(scenario.scenario_id, "scenario-phishing-001")
        self.assertEqual(scenario.case.alerts[0].severity.value, "high")
        self.assertEqual(scenario.enrichment_fixtures[0].provider, "VirusTotal")

    def test_rejects_unknown_top_level_fields(self) -> None:
        payload = scenario_payload()
        payload["unexpected"] = True

        with self.assertRaisesRegex(ScenarioLoadError, "unknown fields"):
            load_scenario(payload)

    def test_loads_utf8_json_file(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scenario.json"
            path.write_text(json.dumps(scenario_payload()), encoding="utf-8")

            scenario = load_scenario_file(path)

        self.assertEqual(scenario.title, "Synthetic malicious link report")

    def test_reports_invalid_json_file(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scenario.json"
            path.write_text("{invalid", encoding="utf-8")

            with self.assertRaisesRegex(ScenarioLoadError, "could not parse"):
                load_scenario_file(path)

    def test_rejects_duplicate_json_keys(self) -> None:
        with self.assertRaisesRegex(ScenarioLoadError, "duplicate object key"):
            loads_scenario('{"scenario_id": "one", "scenario_id": "two"}')

    def test_rejects_nonfinite_json_numbers(self) -> None:
        with self.assertRaisesRegex(ScenarioLoadError, "non-finite"):
            loads_scenario('{"value": NaN}')

    def test_fingerprint_and_trial_seeds_are_stable(self) -> None:
        scenario = load_scenario(scenario_payload())
        scenario_ref = ArtifactRef(
            scenario.scenario_id,
            scenario.version,
            scenario_fingerprint(scenario),
        )

        self.assertEqual(scenario_fingerprint(scenario), scenario_fingerprint(scenario))
        self.assertEqual(
            scenario_fingerprint(scenario),
            "9545fd2bbb92d8e972a53d6154065b83714a57b25737f4ddba5822a6d31cf05f",
        )
        validate_scenario_ref(scenario, scenario_ref)
        self.assertEqual(
            derive_trial_seed(scenario_ref, master_seed=7, trial_index=2),
            derive_trial_seed(scenario_ref, master_seed=7, trial_index=2),
        )
        self.assertEqual(
            derive_trial_seed(scenario_ref, master_seed=7, trial_index=2),
            22057164542603160866727478747148768739471387220264810447452864971452565220641,
        )
        self.assertNotEqual(
            derive_trial_seed(scenario_ref, master_seed=7, trial_index=1),
            derive_trial_seed(scenario_ref, master_seed=7, trial_index=2),
        )
        self.assertEqual(len(trial_seeds(scenario_ref, master_seed=7, repetitions=3)), 3)

    def test_fingerprint_normalizes_object_order_but_preserves_array_order(self) -> None:
        original = load_scenario(scenario_payload())
        reordered_payload = json.loads(json.dumps(scenario_payload(), sort_keys=True))
        reordered = load_scenario(reordered_payload)

        self.assertEqual(scenario_fingerprint(original), scenario_fingerprint(reordered))

        changed_payload = scenario_payload()
        changed_payload["sampling_tags"] = ["malicious", "clear"]
        changed = load_scenario(changed_payload)

        self.assertNotEqual(scenario_fingerprint(original), scenario_fingerprint(changed))

    def test_reference_mismatch_is_rejected(self) -> None:
        scenario = load_scenario(scenario_payload())
        reference = ArtifactRef(scenario.scenario_id, scenario.version, "wrong-hash")

        with self.assertRaisesRegex(ScenarioLoadError, "does not match"):
            validate_scenario_ref(scenario, reference)

    def test_loading_creates_isolated_payloads(self) -> None:
        payload = scenario_payload()
        first = load_scenario(payload)
        second = load_scenario(payload)

        first.case.alerts[0].raw_payload["mutated"] = True

        self.assertNotIn("mutated", second.case.alerts[0].raw_payload)

    def test_random_stream_does_not_change_global_state(self) -> None:
        scenario = load_scenario(scenario_payload())
        reference = ArtifactRef(
            scenario.scenario_id,
            scenario.version,
            scenario_fingerprint(scenario),
        )
        random.seed(11)
        before = random.getstate()

        stream = random_stream(7, reference, replicate=0, stream="latency")
        stream.random()

        self.assertEqual(random.getstate(), before)

    def test_random_streams_are_independent(self) -> None:
        scenario = load_scenario(scenario_payload())
        reference = ArtifactRef(
            scenario.scenario_id,
            scenario.version,
            scenario_fingerprint(scenario),
        )
        first = random_stream(7, reference, replicate=0, stream="latency")
        second = random_stream(7, reference, replicate=0, stream="errors")
        expected_first = random_stream(7, reference, replicate=0, stream="latency")

        second.random()
        second.random()

        self.assertEqual(first.random(), expected_first.random())

    def test_llm_only_access_remains_a_run_configuration_concern(self) -> None:
        self.assertEqual(EnrichmentAccess.MCP_TOOLS.value, "mcp_tools")
        self.assertEqual(ExperimentArm.LLM_ONLY.value, "llm_only")


if __name__ == "__main__":
    unittest.main()
