"""Verify the checked-in phishing profile builds reproducible mock runs."""

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from threading import Barrier, BrokenBarrierError

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.approval_simulation import record_pending_approval_simulation
from soc_demo.domain import (
    ActionAttemptStatus,
    ActionGateOutcome,
    ActionRoutingStatus,
    ExperimentArm,
    ModelReference,
    ReviewOutcome,
    RunMode,
    TypeSafePlacement,
    to_dict,
    to_json,
)
from soc_demo.decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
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
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.models import ModelError, NormalizedJsonOutput
from soc_demo.typesafe import TypeSafeClientConfig, TypeSafeError


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v3.json"


class PhishingExperimentProfileTest(unittest.TestCase):
    def test_profile_pins_task_ownership_and_selected_comparison(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        configuration = profile.factories[ExperimentArm.API_LLM_TYPESAFE].configuration
        plan = TaskRoutingPlan.from_mapping(configuration.settings["decision_routing"])
        plan.validate_contract(phishing_decision_contract())

        self.assertEqual(configuration.typesafe_placements, (TypeSafePlacement.ROUTING,))
        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.LLM, include_comparisons=True),
            ("message_assessment", "privileged_access_exposure"),
        )

    def test_hybrid_routes_scoped_questions_and_merges_primary_findings(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE),
        )

        by_arm = {
            item.experiment_input.spec.configuration.arm: item for item in runs
        }
        api_llm = by_arm[ExperimentArm.API_LLM].triage_result
        run = by_arm[ExperimentArm.API_LLM_TYPESAFE]
        triage = run.triage_result
        self.assertIsNone(triage.failure)
        llm_request, = triage.model_requests
        typesafe_request, = triage.typesafe_requests
        llm_questions = tuple(
            item["question_id"]
            for item in llm_request.input["decision_contract"]["questions"]
        )
        typesafe_questions = tuple(typesafe_request.questions)
        self.assertEqual(
            llm_questions,
            ("message_assessment", "privileged_access_exposure"),
        )
        self.assertEqual(
            typesafe_questions,
            ("application_access_exposure", "privileged_access_exposure"),
        )
        self.assertEqual(
            {item.question_id for item in triage.experiment_run.decisions[-1].judgments},
            {question.question_id for question in phishing_decision_contract().questions},
        )
        self.assertNotIn("candidate", typesafe_request.state)
        self.assertEqual(llm_request.requested_at, typesafe_request.requested_at)
        self.assertIn(
            "empty action_proposals and reviews arrays",
            llm_request.system_instruction.lower(),
        )
        self.assertEqual(
            typesafe_request.state["sop"]["bundle"]["bundle_id"],
            llm_request.input["sop"]["bundle"]["bundle_id"],
        )
        self.assertEqual(
            typesafe_request.state["sop"]["requirements"],
            llm_request.input["sop"]["requirements"],
        )
        self.assertEqual(typesafe_request.state["sop"], llm_request.input["sop"])
        self.assertIn("content_markdown", json.dumps(typesafe_request.state["sop"]))
        attempt_ids = {
            item.attempt_id for item in triage.experiment_run.enrichment_attempts
        }
        self.assertEqual(set(llm_request.input["enrichment"]), attempt_ids)
        self.assertEqual(
            {item["attempt_id"] for item in typesafe_request.state["enrichment"].values()},
            attempt_ids,
        )
        baseline_enrichment = [
            {key: value for key, value in to_dict(item).items() if key != "attempt_id"}
            for item in api_llm.experiment_run.enrichment_attempts
        ]
        hybrid_enrichment = [
            {key: value for key, value in to_dict(item).items() if key != "attempt_id"}
            for item in triage.experiment_run.enrichment_attempts
        ]
        self.assertEqual(baseline_enrichment, hybrid_enrichment)
        self.assertEqual(triage.cost.llm_cost_usd, "0.00014")
        self.assertEqual(triage.cost.typesafe_cost_usd, "0.00007")
        llm_response, = triage.model_responses
        typesafe_response, = triage.typesafe_responses
        llm_findings = {
            item["question_id"]: item["value"]
            for item in llm_response.normalized_output.value["judgments"]
        }
        self.assertEqual(llm_findings["privileged_access_exposure"], "suspected")
        self.assertEqual(
            typesafe_response.answers["privileged_access_exposure"].choice,
            "confirmed",
        )
        primary_findings = {
            item.question_id: item.value
            for item in triage.experiment_run.decisions[-1].judgments
        }
        self.assertEqual(primary_findings["privileged_access_exposure"], "confirmed")
        provider_spans = tuple(
            span for span in triage.stage_spans
            if span.kind in {"llm_call", "typesafe_call"}
        )
        self.assertEqual(len(provider_spans), 2)
        self.assertEqual(
            {span.start_offset_ms for span in provider_spans},
            {provider_spans[0].start_offset_ms},
        )
        composition, = (
            span for span in triage.stage_spans
            if span.stage_id == "routed-decision-composition"
        )
        api_span, = (
            span for span in triage.stage_spans
            if span.stage_id == "routed-api-assessment"
        )
        self.assertEqual(
            composition.start_offset_ms,
            max(api_span.end_offset_ms, *(span.end_offset_ms for span in provider_spans)),
        )

    def test_api_model_arms_route_scoped_questions_with_the_same_full_sop(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        runs = profile.run(
            scenario_ids=("frontier-phishing-credential-001",),
            arms=(
                ExperimentArm.API_LLM,
                ExperimentArm.API_TYPESAFE,
                ExperimentArm.API_LLM_TYPESAFE,
            ),
        )
        by_arm = {
            item.experiment_input.spec.configuration.arm: item for item in runs
        }
        llm_only_request, = by_arm[ExperimentArm.API_LLM].triage_result.model_requests
        typesafe_only_request, = by_arm[ExperimentArm.API_TYPESAFE].triage_result.typesafe_requests
        hybrid = by_arm[ExperimentArm.API_LLM_TYPESAFE].triage_result
        hybrid_llm_request, = hybrid.model_requests
        hybrid_typesafe_request, = hybrid.typesafe_requests
        llm_questions = tuple(
            item["question_id"]
            for item in llm_only_request.input["decision_contract"]["questions"]
        )
        typesafe_questions = tuple(typesafe_only_request.questions)

        self.assertEqual(llm_questions, (
            "message_assessment", "application_access_exposure",
            "privileged_access_exposure",
        ))
        self.assertEqual(typesafe_questions, llm_questions)
        self.assertEqual(
            [item["question_id"] for item in hybrid_llm_request.input["decision_contract"]["questions"]],
            ["message_assessment", "privileged_access_exposure"],
        )
        self.assertEqual(
            list(hybrid_typesafe_request.questions),
            ["application_access_exposure", "privileged_access_exposure"],
        )
        self.assertEqual(
            llm_only_request.input["sop"],
            typesafe_only_request.state["sop"],
        )
        self.assertEqual(
            llm_only_request.input["sop"],
            hybrid_typesafe_request.state["sop"],
        )
        self.assertNotIn("candidate", typesafe_only_request.state)
        self.assertNotIn("candidate", hybrid_typesafe_request.state)

    def test_all_arms_use_the_shared_review_path_for_unresolved_findings(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        runs = profile.run(scenario_ids=("frontier-phishing-undetermined-001",))

        self.assertEqual({item.experiment_input.spec.configuration.arm for item in runs},
                         set(LEGACY_ARMS))
        review_shapes = []
        for run in runs:
            triage = run.triage_result
            self.assertIsNone(triage.failure)
            request, = triage.experiment_run.review_requests
            review_shapes.append((
                request.request_id,
                request.reason,
                request.analyst_tier,
                request.permitted_responses,
                request.queue_delay_ms,
                request.active_handling_time_ms,
                request.assessment_question_id,
            ))
        self.assertEqual(len(set(review_shapes)), 1)

    def test_hybrid_starts_llm_and_typesafe_calls_concurrently(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        barrier = Barrier(2)
        original_assembly = profile.assembly

        class ConcurrentModel:
            version = "concurrent-test-model"

            def __init__(self, delegate):
                self.delegate = delegate

            def generate(self, request):
                try:
                    barrier.wait(timeout=2)
                except BrokenBarrierError as error:
                    raise ModelError("provider calls did not overlap") from error
                return self.delegate.generate(request)

        class ConcurrentTypeSafe:
            version = "concurrent-test-typesafe"

            def __init__(self, delegate):
                self.delegate = delegate

            def evaluate(self, request):
                try:
                    barrier.wait(timeout=2)
                except BrokenBarrierError as error:
                    raise TypeSafeError("provider calls did not overlap") from error
                return self.delegate.evaluate(request)

        assembly = replace(
            profile.assembly,
            model_client_for=lambda inputs: ConcurrentModel(
                original_assembly.model_client_for(inputs)
            ),
            typesafe_client_for=lambda inputs: ConcurrentTypeSafe(
                original_assembly.typesafe_client_for(inputs)
            ),
        )
        profile = replace(profile, assembly=assembly)

        run, = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_LLM_TYPESAFE,),
        )

        self.assertIsNone(run.triage_result.failure)
        self.assertEqual(barrier.n_waiting, 0)

    def test_hybrid_rejects_route_maps_without_all_three_executors(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        run, = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_LLM_TYPESAFE,),
        )
        experiment_input = run.experiment_input
        configuration = experiment_input.spec.configuration
        api_only_routing = TaskRoutingPlan(
            "api-only-routing",
            tuple(
                DecisionTaskRoute(question.question_id, DecisionExecutor.API_AUTOMATION)
                for question in phishing_decision_contract().questions
            ),
        )
        invalid_configuration = replace(
            configuration,
            settings={**configuration.settings, "decision_routing": api_only_routing.as_input()},
        )
        invalid_input = replace(
            experiment_input,
            spec=replace(experiment_input.spec, configuration=invalid_configuration),
        )

        with self.assertRaisesRegex(WorkflowError, "at least one question assigned"):
            profile.assembly.component_for(invalid_input).decide(invalid_input)

    def test_hybrid_retains_both_executor_failures_and_unknown_duration(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)
        original_assembly = profile.assembly

        class InvalidModel:
            version = "invalid-output-model"

            def __init__(self, delegate):
                self.delegate = delegate

            def generate(self, request):
                response = self.delegate.generate(request)
                output = dict(response.normalized_output.value)
                output["judgments"] = output["judgments"][:-1]
                text = json.dumps(output, sort_keys=True)
                return replace(
                    response,
                    output_text=text,
                    normalized_output=NormalizedJsonOutput(output, text),
                )

        class FailedTypeSafe:
            version = "failed-typesafe"

            def evaluate(self, request):
                raise TypeSafeError("simulated TypeSafe request failure")

        profile = replace(
            profile,
            assembly=replace(
                original_assembly,
                model_client_for=lambda inputs: InvalidModel(
                    original_assembly.model_client_for(inputs)
                ),
                typesafe_client_for=lambda inputs: FailedTypeSafe(),
            ),
        )
        run, = profile.run(
            scenario_ids=("frontier-phishing-cloud-privileged-001",),
            arms=(ExperimentArm.API_LLM_TYPESAFE,),
        )

        failure = run.triage_result.failure
        self.assertIsNotNone(failure)
        self.assertEqual(failure.stage_id, "routed-decision-composition")
        self.assertEqual(failure.code, "llm:invalid_decision+typesafe:provider_error")
        self.assertEqual(
            failure.exception_type,
            "DecisionContractError+TypeSafeError",
        )
        self.assertFalse(failure.duration_known)
        metrics = calculate_run_metrics(trace_from_triage(run.triage_result))
        self.assertEqual(metrics.unknown_duration_count, 1)

    def test_profile_runs_one_selected_case_through_all_five_mock_arms(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-malware-001",))

        self.assertEqual(len(runs), len(LEGACY_ARMS))
        self.assertEqual(
            {run.experiment_input.spec.configuration.arm for run in runs},
            set(LEGACY_ARMS),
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
        document.pop("scenario_family")
        del document["approval_simulation_scripts"]
        del document["decision_routing"]

        with tempfile.NamedTemporaryFile(
            mode="w+", encoding="utf-8", dir=PROFILE_PATH.parent,
        ) as legacy_file:
            json.dump(document, legacy_file)
            legacy_file.flush()
            profile = load_phishing_experiment_profile(legacy_file.name)

        self.assertEqual(profile.assembly.approval_simulations, {})

    def test_schema_two_profiles_derive_task_routes_for_model_arms(self):
        document = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        document["schema_version"] = 2
        document.pop("scenario_family")
        del document["decision_routing"]

        with tempfile.NamedTemporaryFile(
            mode="w+", encoding="utf-8", dir=PROFILE_PATH.parent,
        ) as legacy_file:
            json.dump(document, legacy_file)
            legacy_file.flush()
            profile = load_phishing_experiment_profile(legacy_file.name)

        plan = TaskRoutingPlan.from_mapping(
            profile.factories[ExperimentArm.API_LLM_TYPESAFE].configuration.settings[
                "decision_routing"
            ]
        )
        plan.validate_contract(phishing_decision_contract())
        self.assertEqual(
            plan.question_ids_for(DecisionExecutor.LLM, include_comparisons=True),
            ("message_assessment", "privileged_access_exposure"),
        )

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

        routed_run = by_arm[ExperimentArm.API_LLM_TYPESAFE].triage_result
        routed = routed_run.experiment_run
        self.assertEqual(
            [
                (item.action_name, item.target, item.target_scope, item.risk)
                for item in routed.action_proposals
            ],
            [
                (item.action_name, item.target, item.target_scope, item.risk)
                for item in allowed.action_proposals
            ],
        )
        self.assertEqual(len(routed.action_gate_decisions), 1)
        self.assertIs(routed.action_gate_decisions[0].outcome, ActionGateOutcome.ALLOWED)
        self.assertEqual(
            tuple(request.call_id for request in routed_run.typesafe_requests),
            ("routed-typesafe-assessment",),
        )

    def test_privileged_cloud_case_releases_a3_after_auditable_approvals(self):
        profile = load_phishing_experiment_profile(PROFILE_PATH)

        runs = profile.run(scenario_ids=("frontier-phishing-cloud-privileged-001",))

        self.assertEqual(len(runs), len(LEGACY_ARMS))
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
