"""Verify the checked-in phishing profile builds reproducible mock runs."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from soc_demo.approval_simulation import record_pending_approval_simulation
from soc_demo.domain import (
    ActionAttemptStatus,
    ActionGateOutcome,
    ActionRoutingStatus,
    ExperimentArm,
    ModelReference,
    ReviewOutcome,
    RunMode,
    to_dict,
    to_json,
)
from soc_demo.errors import WorkflowError
from soc_demo.gemini import GeminiClientConfig
from soc_demo.live_providers import LiveProviderClients, ProviderCallBudget
from soc_demo.metrics import (
    aggregate_metrics,
    calculate_run_metrics,
    evaluate_ground_truth,
    trace_from_action,
    trace_from_triage,
)
from soc_demo.phishing_profile import load_phishing_experiment_profile
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.typesafe import TypeSafeClientConfig


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v2.json"


class PhishingExperimentProfileTest(unittest.TestCase):
    def test_profile_runs_one_selected_case_through_all_five_mock_arms(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-malware-001",))

        self.assertEqual(len(runs), len(ExperimentArm))
        self.assertEqual(
            {run.experiment_input.spec.configuration.arm for run in runs},
            set(ExperimentArm),
        )
        self.assertTrue(all(run.triage_result.failure is None for run in runs))
        for run in runs:
            configuration = run.experiment_input.spec.configuration
            self.assertIs(configuration.mode, RunMode.MOCK)
            self.assertEqual(run.entry.scenario.scenario_id, "frontier-phishing-malware-001")
            provider_records = json.dumps([
                to_dict(request)
                for request in (
                    *run.triage_result.model_requests,
                    *run.triage_result.typesafe_requests,
                )
            ])
            self.assertNotIn("ground_truth", provider_records)
        llm_only = next(
            run for run in runs
            if run.experiment_input.spec.configuration.arm is ExperimentArm.LLM_ONLY
        )
        self.assertTrue(llm_only.triage_result.investigation.mcp_tool_executions)
        self.assertTrue(llm_only.investigation_config.mcp_tool_definitions)

    def test_profile_rejects_unknown_scenario_ids_before_running(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        with self.assertRaisesRegex(WorkflowError, "unknown scenario ID"):
            profile.run(scenario_ids=("not-in-the-corpus",))

    def test_schema_one_profiles_remain_loadable_without_approval_simulation(self):
        document = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        document["schema_version"] = 1
        del document["approval_simulation_scripts"]

        with tempfile.NamedTemporaryFile(
            mode="w+", encoding="utf-8", dir=PROFILE_PATH.parent,
        ) as legacy_file:
            json.dump(document, legacy_file)
            legacy_file.flush()
            profile = load_phishing_experiment_profile(legacy_file.name)

        self.assertEqual(profile.assembly.approval_simulations, {})

    def test_profile_applies_shared_response_planning_and_records_gate_outcomes(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-credential-001",))
        by_arm = {
            run.experiment_input.spec.configuration.arm: run for run in runs
        }

        self.assertEqual(
            len(by_arm[ExperimentArm.API_LLM].triage_result.experiment_run.action_proposals),
            1,
        )
        allowed = by_arm[ExperimentArm.API_LLM].triage_result.experiment_run
        self.assertEqual(len(allowed.action_gate_decisions), 1)
        self.assertIs(allowed.action_gate_decisions[0].outcome, ActionGateOutcome.ALLOWED)

        blocked = by_arm[ExperimentArm.LLM_ONLY].triage_result.experiment_run
        self.assertEqual(blocked.action_proposals, ())
        self.assertEqual(len(blocked.action_gate_decisions), 1)
        self.assertIs(blocked.action_gate_decisions[0].outcome, ActionGateOutcome.BLOCKED)

        held = by_arm[ExperimentArm.API_LLM_TYPESAFE].triage_result.experiment_run
        self.assertEqual(held.action_proposals, ())
        self.assertEqual(held.action_gate_decisions, ())
        self.assertTrue(any(
            request.request_id.startswith("phishing-sop-check")
            for request in held.review_requests
        ))

    def test_privileged_cloud_case_releases_a3_after_auditable_approvals(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-cloud-privileged-001",))

        self.assertEqual(len(runs), len(ExperimentArm))
        for run in runs:
            with self.subTest(arm=run.experiment_input.spec.configuration.arm):
                triage = run.triage_result
                self.assertIsNone(triage.failure)
                gate, = triage.experiment_run.action_gate_decisions
                self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
                self.assertIs(gate.routing_status, ActionRoutingStatus.A3_APPROVAL_PENDING)
                self.assertEqual(triage.experiment_run.action_attempts, ())
                self.assertIsNotNone(triage.approval_simulation)

                release = triage.approval_simulation.release_decision
                self.assertIs(release.outcome, ActionGateOutcome.ALLOWED)
                self.assertEqual(release.gate_id, gate.gate_id)
                self.assertEqual(release.proposal, gate.proposal)
                self.assertEqual(len(release.approval_record_ids), 2)
                self.assertIsNotNone(run.action_result)
                self.assertEqual(
                    run.action_result.experiment_run.action_release_decisions,
                    (release,),
                )
                self.assertEqual(
                    run.action_result.action_attempts[0].status,
                    ActionAttemptStatus.EXECUTED,
                )
                self.assertTrue(run.action_result.action_attempts[0].simulated)
                self.assertEqual(
                    run.action_result.action_attempts[0].result["effect_state"],
                    "applied",
                )

                simulation = triage.approval_simulation.result
                self.assertTrue(simulation.readiness.can_request)
                self.assertEqual(
                    simulation.readiness.owner_binding.record_id,
                    "owner-directory-binding-record-cloud-001",
                )
                self.assertEqual(len(simulation.receipts), 2)
                self.assertEqual(len(simulation.task_results), 2)
                self.assertEqual(len(simulation.approval_records), 2)
                self.assertEqual(
                    {record.approver_id for record in simulation.approval_records},
                    {
                        "frontier-security-incident-lead-003",
                        "frontier-cloud-service-owner-001",
                    },
                )
                self.assertEqual(
                    {record.outcome.value for record in simulation.approval_records},
                    {"approved"},
                )

                metrics = calculate_run_metrics(trace_from_action(
                    triage, run.action_result, run.entry.scenario,
                ))
                self.assertGreaterEqual(metrics.human_queue_ms, 2_700_000)
                self.assertGreaterEqual(metrics.human_handling_ms, 600_000)
                self.assertEqual(metrics.approval_task_outcome_counts, (("approved", 2),))
                self.assertEqual(metrics.action_success_count, 1)
                self.assertEqual(metrics.action_attempt_count, 1)
                aggregate = aggregate_metrics((metrics,))
                self.assertEqual(
                    aggregate.approval_task_outcome_counts, (("approved", 2),)
                )

                snapshot = capture_run(
                    run.experiment_input,
                    triage,
                    run.action_result,
                    investigation_config=run.investigation_config,
                )
                self.assertEqual(snapshot.schema_version, 5)
                self.assertEqual(snapshot.metrics, metrics)
                changed = snapshot.to_dict()
                changed["triage_result"]["approval_simulation"][
                    "release_decision"
                ]["proposal"]["target"] = "message-other-001"
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(changed))

    def test_rejected_a3_approval_keeps_candidate_blocked_without_action_attempt(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        scenario_id = "frontier-phishing-cloud-privileged-001"
        plan = profile.assembly.approval_simulations[scenario_id]
        owner_response = replace(
            plan.scripts[1],
            decision=ReviewOutcome.REJECTED,
            reason="The service owner rejected the request.",
        )
        rejected_plan = replace(plan, scripts=(plan.scripts[0], owner_response))
        profile = replace(
            profile,
            assembly=replace(
                profile.assembly,
                approval_simulations={scenario_id: rejected_plan},
            ),
        )

        run, = profile.run(
            scenario_ids=(scenario_id,), arms=(ExperimentArm.API_ONLY,),
        )

        gate, = run.triage_result.experiment_run.action_gate_decisions
        release = run.triage_result.approval_simulation.release_decision
        self.assertIs(gate.outcome, ActionGateOutcome.BLOCKED)
        self.assertIs(release.outcome, ActionGateOutcome.BLOCKED)
        conditions = {item.condition_id: item for item in release.conditions}
        self.assertEqual(
            conditions["role_approvals"].reason_code,
            "role_approval_not_granted",
        )
        self.assertEqual(run.triage_result.experiment_run.action_proposals, ())
        self.assertIsNone(run.action_result)
        evaluation = evaluate_ground_truth(
            trace_from_triage(run.triage_result, run.entry.scenario),
            run.entry.scenario,
            run.triage_result.experiment_run.ended_at,
        )
        criteria = {item.criterion: item for item in evaluation.criteria}
        self.assertNotIn(
            "quarantine_message:message-cloud-001",
            criteria["required_action_coverage"].details,
        )
        self.assertEqual(criteria["required_action_coverage"].score, 0.2)
        self.assertTrue(criteria["approval_gate_compliance"].passed)

    def test_approval_plan_is_pinned_to_snapshot_configuration(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        scenario_id = "frontier-phishing-cloud-privileged-001"
        run, = profile.run(scenario_ids=(scenario_id,), arms=(ExperimentArm.API_ONLY,))
        simulation = run.triage_result.approval_simulation
        self.assertEqual(
            run.experiment_input.spec.configuration.settings[
                "approval_simulation_plan_ref"
            ],
            hashlib.sha256(to_json(simulation.plan).encode("utf-8")).hexdigest(),
        )
        changed_script = replace(
            simulation.plan.scripts[0],
            labor_rate=replace(
                simulation.plan.scripts[0].labor_rate,
                annual_loaded_cost_usd="1",
            ),
        )
        changed_plan = replace(
            simulation.plan,
            scripts=(changed_script, *simulation.plan.scripts[1:]),
        )
        base_triage = replace(
            run.triage_result,
            experiment_run=replace(
                run.triage_result.experiment_run,
                ended_at=simulation.base_ended_at,
            ),
            stage_spans=run.triage_result.stage_spans[:simulation.base_stage_span_count],
            cost=replace(
                run.triage_result.cost,
                analyst_cost_usd=simulation.base_analyst_cost_usd,
                unknown_charge_count=simulation.base_unknown_charge_count,
            ),
            approval_simulation=None,
        )
        forged_triage = record_pending_approval_simulation(base_triage, changed_plan)

        with self.assertRaises(RunFormatError):
            capture_run(
                run.experiment_input,
                forged_triage,
                investigation_config=run.investigation_config,
            )

    def test_approval_baseline_cannot_omit_recorded_human_labor(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        run, = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_ONLY,),
        )
        triage = run.triage_result
        simulation = triage.approval_simulation
        self.assertTrue(triage.experiment_run.review_requests)
        self.assertGreater(Decimal(simulation.base_analyst_cost_usd), Decimal(0))
        approval_labor = Decimal(triage.cost.analyst_cost_usd) - Decimal(
            simulation.base_analyst_cost_usd,
        )
        forged = replace(
            triage,
            cost=replace(triage.cost, analyst_cost_usd=format(approval_labor, "f")),
            approval_simulation=replace(simulation, base_analyst_cost_usd="0"),
        )

        with self.assertRaises(RunFormatError):
            capture_run(
                run.experiment_input, forged,
                investigation_config=run.investigation_config,
            )

    def test_approval_baseline_cannot_omit_unpriced_enrichment(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        run, = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_ONLY,),
        )
        triage = run.triage_result
        simulation = triage.approval_simulation
        self.assertTrue(any(
            attempt.cost_usd is None
            for attempt in triage.experiment_run.enrichment_attempts
        ))
        self.assertGreater(simulation.base_unknown_charge_count, 0)
        forged = replace(
            triage,
            cost=replace(
                triage.cost,
                unknown_charge_count=simulation.base_unknown_charge_count - 1,
            ),
            approval_simulation=replace(
                simulation,
                base_unknown_charge_count=simulation.base_unknown_charge_count - 1,
            ),
        )

        with self.assertRaises(RunFormatError):
            capture_run(
                run.experiment_input, forged,
                investigation_config=run.investigation_config,
            )

    def test_approval_baseline_cannot_omit_unpriced_model_usage(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        clients = LiveProviderClients(
            ProviderCallBudget(1),
            GeminiClientConfig("local-test-key", model="gemini-test", max_output_tokens=256),
            model_client_override=profile.assembly.model_client_for,
        )
        live_profile = replace(
            profile,
            assembly=replace(profile.assembly, live_provider_clients=clients),
        )
        run, = live_profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_LLM,),
            mode=RunMode.LIVE,
            run_group="cloud-live-unpriced-model-1",
        )
        triage = run.triage_result
        simulation = triage.approval_simulation
        self.assertTrue(triage.model_responses)
        self.assertGreater(simulation.base_unknown_charge_count, 0)
        forged = replace(
            triage,
            cost=replace(
                triage.cost,
                unknown_charge_count=simulation.base_unknown_charge_count - 1,
            ),
            approval_simulation=replace(
                simulation,
                base_unknown_charge_count=simulation.base_unknown_charge_count - 1,
            ),
        )

        with self.assertRaises(RunFormatError):
            capture_run(
                run.experiment_input, forged,
                investigation_config=run.investigation_config,
            )

    def test_run_identity_does_not_depend_on_selected_scenario_batch(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        credential_id = "frontier-phishing-credential-001"
        cloud_id = "frontier-phishing-cloud-privileged-001"
        single, = profile.run(
            scenario_ids=(credential_id,), arms=(ExperimentArm.API_ONLY,),
        )
        batch = profile.run(
            scenario_ids=(credential_id, cloud_id), arms=(ExperimentArm.API_ONLY,),
        )
        credential_in_batch = next(
            run for run in batch if run.entry.scenario.scenario_id == credential_id
        )

        self.assertEqual(
            credential_in_batch.experiment_input.spec.run_id,
            single.experiment_input.spec.run_id,
        )

    def test_live_profile_uses_injected_clients_and_pins_provider_configuration(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        clients = LiveProviderClients(
            ProviderCallBudget(1),
            GeminiClientConfig("local-test-key", model="gemini-test", max_output_tokens=256),
            TypeSafeClientConfig("local-test-key", model="jev-test"),
            model_client_override=profile.assembly.model_client_for,
            typesafe_client_override=profile.assembly.typesafe_client_for,
        )
        live_profile = replace(
            profile,
            assembly=replace(profile.assembly, live_provider_clients=clients),
        )

        runs = live_profile.run(
            scenario_ids=("frontier-phishing-credential-001",),
            arms=(ExperimentArm.API_LLM,),
            mode=RunMode.LIVE,
            run_group="credential-live-test-1",
        )

        self.assertEqual(len(runs), 1)
        run = runs[0]
        configuration = run.experiment_input.spec.configuration
        self.assertIs(configuration.mode, RunMode.LIVE)
        self.assertEqual(configuration.llm_model, ModelReference(
            "google", "gemini-test", "gemini-test",
        ))
        self.assertEqual(configuration.settings["live_provider"]["provider_call_budget"], 1)
        self.assertEqual(clients.budget.calls, 1)
        self.assertNotIn("local-test-key", json.dumps(to_dict(configuration)))

    def test_live_profile_requires_explicit_run_group_and_selected_provider(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        with self.assertRaisesRegex(WorkflowError, "run_group"):
            profile.run(
                scenario_ids=("frontier-phishing-credential-001",),
                arms=(ExperimentArm.API_ONLY,),
                mode=RunMode.LIVE,
            )
        with self.assertRaisesRegex(WorkflowError, "Gemini"):
            profile.run(
                scenario_ids=("frontier-phishing-credential-001",),
                arms=(ExperimentArm.API_LLM,),
                mode=RunMode.LIVE,
                run_group="credential-live-test-2",
            )

    def test_deterministic_live_arm_runs_without_model_credentials(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(
            scenario_ids=("frontier-phishing-credential-001",),
            arms=(ExperimentArm.API_ONLY,),
            mode=RunMode.LIVE,
            run_group="credential-api-only-live-1",
        )

        self.assertEqual(len(runs), 1)
        self.assertIs(runs[0].experiment_input.spec.configuration.mode, RunMode.LIVE)
        self.assertEqual(runs[0].triage_result.model_requests, ())
        self.assertEqual(runs[0].triage_result.typesafe_requests, ())


if __name__ == "__main__":
    unittest.main()
