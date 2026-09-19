"""Verify deterministic acquisition, reassessment, evidence, and failures."""

import unittest
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

from soc_demo.api_investigation import API_INVESTIGATION_VERSION, ApiOnlyInvestigationComponent
from soc_demo.attestations import AttestationResponse
from soc_demo.domain import (
    AnalystTier, EnrichmentFixture, Event, EvidenceStatus, ReviewOutcome, to_dict,
)
from soc_demo.enrichment_plan import InvestigationLayer
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ExperimentInput, ExperimentRunner, ReviewStep, ScriptedAnalyst
from soc_demo.experiment import ScriptedResolution
from soc_demo.human_tasks import (
    HumanLaborRate, HumanTaskPhase, HumanTaskPhaseKind, HumanTaskScript, HumanTaskStatus,
    subject_from_event,
)
from soc_demo.investigation import InvestigationConfig
from soc_demo.metrics import calculate_run_metrics, trace_from_triage
from soc_demo.phishing_acquisition import INSTRUCTION_VERIFICATION_TASK, PhishingInstructionPlanner
from soc_demo.phishing_assessment import PhishingAssessmentPolicy
from soc_demo.phishing_decision import phishing_decision_contract
from soc_demo.phishing_investigation import PhishingInvestigationPlanner
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import SopBundleCatalog
from test_human_tasks import at
from test_instruction_verification import scope_review, signoff, verification_policy
from test_workflow import make_scenario, make_spec


ROOT = Path(__file__).parents[1]


class RecordingAssessment(PhishingAssessmentPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contexts = []
        self.assessments = []

    def evaluate(self, context):
        self.contexts.append(deepcopy(context))
        result = super().evaluate(context)
        self.assessments.append(result)
        context.evidence_by_step[next(iter(context.evidence_by_step))].response["mutated"] = True
        return result


class RecordingComponent(ApiOnlyInvestigationComponent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contexts = []

    def advance(self, context):
        self.contexts.append(deepcopy(context))
        return super().advance(context)


def findings(result):
    return {item.question_id: item.value for item in result.decision.judgments}


class ApiInvestigationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bundle = load_sop_markdown_bundle_file(ROOT / "sops/frontier-bank/requirements.json")
        catalog = SopBundleCatalog((bundle,))
        cls.resolved = catalog.resolve(catalog.references[0])
        cls.sop_ref = catalog.references[0]

    def setup_run(self, *, max_age=605, future=False, outcome=HumanTaskStatus.COMPLETED):
        scenario = make_scenario()
        events = (
            Event("message", "synthetic", "message_received", at(-5), {"message_id": "M"}),
            Event("instruction", "synthetic", "payment_instruction_sent", at(-3),
                  {"message_id": "M", "payment_id": "P", "beneficiary": "original"}),
            Event("payment", "synthetic", "payment_prepared", at(-2),
                  {"payment_id": "P", "state": "prepared"}),
            Event("credentials", "synthetic", "credential_submitted", at(-1),
                  {"message_id": "M", "credential_type": "password"}),
        )
        if future:
            events += (Event("later-instruction", "synthetic", "payment_instruction_sent", at(110),
                             {"message_id": "M", "payment_id": "Q"}),)
        case = replace(scenario.case, events=events,
                       alerts=(replace(scenario.case.alerts[0], event_ids=()),))
        fixtures = tuple(EnrichmentFixture(
            f"fixture-{operation}", provider, operation, target, at(0), EvidenceStatus.AVAILABLE,
            latency, response=response, cost_usd=0.01,
        ) for provider, operation, target, latency, response in (
            ("Google Threat Intelligence", "domain_lookup", "example.invalid", 20, {"risk": "low"}),
            ("Google Threat Intelligence", "url_lookup", "https://example.invalid/login", 30,
             {"risk": "low"}),
            ("Frontier Treasury System", "payment_lookup", "P", 40, {"state": "prepared"}),
        ))
        scenario = replace(scenario, case=case, enrichment_fixtures=fixtures,
                           sop_bundle_ref=self.sop_ref)
        policy = RecordingAssessment(
            self.resolved, review_step=ReviewStep(AnalystTier.TIER_2, 7, 30),
            payment_max_age_ms=max_age,
        )
        spec = replace(make_spec(scenario), policy_version=policy.version, policy_latency_ms=10)
        inputs = ExperimentInput(spec, scenario, self.resolved,
                                 decision_contract=phishing_decision_contract())
        planner = PhishingInstructionPlanner(self.resolved, requester_id="soc-investigator",
                                             timeout_ms=25 if outcome is HumanTaskStatus.TIMED_OUT
                                             else 1000)
        scripts = tuple(HumanTaskScript(
            f"script-{event.event_id}", "1", INSTRUCTION_VERIFICATION_TASK,
            subject_from_event(event),
            "fraud-operator", HumanLaborRate("fraud_operations", "120000", "2000"), (
                HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 20),
                HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 30),
                HumanTaskPhase(HumanTaskPhaseKind.EXTERNAL_WAIT, 450),
            ), HumanTaskStatus.COMPLETED if outcome is HumanTaskStatus.TIMED_OUT else outcome,
            {"claim": "instruction_verified"} if outcome in {
                HumanTaskStatus.COMPLETED, HumanTaskStatus.TIMED_OUT,
            } else None,
            error_code="contact_failed" if outcome is HumanTaskStatus.FAILED else None,
        ) for event in events if event.event_type == "payment_instruction_sent")
        config = InvestigationConfig("verification", "1", len(scripts), 1000, scripts)
        layer_planner = Mock(wraps=PhishingInvestigationPlanner())
        layers = (InvestigationLayer("phishing", layer_planner, 5),)
        component = RecordingComponent(inputs, policy, planner, investigation_layers=layers)
        return inputs, config, policy, planner, layers, component

    def run_component(self, inputs, config, component):
        return ExperimentRunner().run(inputs, component, ScriptedAnalyst({
            "phishing-assessment-review-tier_2": ScriptedResolution(
                ReviewOutcome.ESCALATED, "continue_investigation",
            ),
            "phishing-message-assessment-review-tier_2": ScriptedResolution(
                ReviewOutcome.ESCALATED, "continue_investigation",
            ),
        }), investigation=config)

    def test_recorded_signoffs_drive_continuation_without_hiding_other_instructions(self):
        for first_response, second_status, expected in (
            (AttestationResponse.CONFIRMED, HumanTaskStatus.COMPLETED, "verified"),
            (AttestationResponse.DENIED, HumanTaskStatus.COMPLETED, "failed"),
            (AttestationResponse.DENIED, HumanTaskStatus.NO_RESPONSE, "failed"),
        ):
            with self.subTest(first=first_response, second=second_status):
                inputs, config, _, planner, layers, _ = self.setup_run(future=True)
                events = tuple(replace(event, payload={
                    **event.payload, "relationship_id": "supplier-42", "beneficiary": "account-1",
                    "amount": "1000", "currency": "USD",
                }) if event.event_type == "payment_instruction_sent" else event
                    for event in inputs.scenario.case.events)
                instructions = tuple(event for event in events
                                     if event.event_type == "payment_instruction_sent")
                scenario = replace(inputs.scenario, case=replace(
                    inputs.scenario.case, events=(*events, scope_review(instructions, 610)),
                ))
                policy = RecordingAssessment(
                    self.resolved, review_step=ReviewStep(AnalystTier.TIER_2, 7, 30),
                    payment_max_age_ms=2000, instruction_verification=verification_policy(),
                )
                configuration = replace(inputs.spec.configuration, settings={
                    **inputs.spec.configuration.settings,
                    "instruction_verification": to_dict(policy.instruction_verification),
                })
                inputs = replace(inputs, scenario=scenario, spec=replace(
                    inputs.spec, policy_version=policy.version, configuration=configuration,
                    scenario_ref=replace(inputs.spec.scenario_ref,
                                         content_hash=scenario_fingerprint(scenario)),
                ))
                scripts = tuple(replace(
                    script, subject=subject_from_event(event),
                    outcome=HumanTaskStatus.COMPLETED if index == 0 else second_status,
                    observation={"attestation": to_dict(signoff(
                        event, first_response if index == 0 else AttestationResponse.CONFIRMED,
                        record_id=f"signoff-{index}",
                    ))} if index == 0 or second_status is HumanTaskStatus.COMPLETED else None,
                ) for index, (script, event) in enumerate(zip(config.scripts, instructions)))
                config = replace(config, scripts=scripts)
                component = RecordingComponent(inputs, policy, planner, investigation_layers=layers)
                result = self.run_component(inputs, config, component)
                self.assertIsNone(result.failure)
                self.assertEqual(len(result.investigation.task_results), 2)
                self.assertEqual(len(result.experiment_run.enrichment_attempts), 3)
                self.assertEqual(findings(policy.assessments[1])["instruction_verification"],
                                 "failed" if first_response is AttestationResponse.DENIED
                                 else "unknown")
                judgment = next(item for item in result.experiment_run.decisions[0].judgments
                                if item.question_id == "instruction_verification")
                self.assertEqual(judgment.value, expected)
                self.assertEqual([item.value for item in judgment.event_findings], [
                    "failed" if first_response is AttestationResponse.DENIED else "verified",
                    "verified" if second_status is HumanTaskStatus.COMPLETED else "unknown",
                ])
                reason = result.experiment_run.review_requests[0].reason
                self.assertEqual("instruction_verification:" in reason,
                                 second_status is not HumanTaskStatus.COMPLETED)
                self.assertEqual(result.experiment_run.action_proposals, ())
                self.assertIsNone(planner.plan(policy.contexts[-1], policy.assessments[-1],
                                               component.contexts[-1].task_updates))
                if second_status is HumanTaskStatus.COMPLETED:
                    self.assertIsNone(planner.plan(policy.contexts[-1], policy.assessments[-1], ()))

    def test_phishing_reassesses_freshness_without_requerying_or_granting_authority(self):
        for max_age, financial in ((605, "pending"), (604, "unknown")):
            with self.subTest(max_age=max_age):
                inputs, config, policy, planner, layers, component = self.setup_run(max_age=max_age)
                original = scenario_fingerprint(inputs.scenario)
                result = self.run_component(inputs, config, component)
                self.assertIsNone(result.failure)
                self.assertEqual(result.investigation.component_version,
                                 f"{API_INVESTIGATION_VERSION}:{policy.version}:{planner.version}")
                self.assertEqual([context.logical_time for context in policy.contexts],
                                 [at(95), at(605)])
                self.assertEqual(findings(policy.assessments[0])["financial_exposure"], "pending")
                final = findings(policy.assessments[1])
                self.assertEqual(final["financial_exposure"], financial)
                self.assertEqual(final["instruction_verification"], "unknown")
                self.assertEqual(final["credential_exposure"], "suspected")
                self.assertEqual(result.experiment_run.action_proposals, ())
                self.assertEqual(result.status, "pending_review")
                self.assertEqual(result.experiment_run.review_requests[0].requested_at, at(615))
                self.assertEqual(layers[0].planner.plan.call_count, 1)
                self.assertEqual(len(result.experiment_run.enrichment_attempts), 3)
                self.assertEqual(policy.contexts[0].evidence_by_step,
                                 policy.contexts[1].evidence_by_step)
                task = result.investigation.task_results[0]
                self.assertEqual(task.request.requested_at, at(105))
                self.assertEqual(task.request.requester_id, "soc-investigator")
                self.assertEqual(task.request.timeout_ms, 1000)
                self.assertEqual(task.request.subject,
                                 subject_from_event(inputs.scenario.case.events[1]))
                self.assertEqual(scenario_fingerprint(inputs.scenario), original)
                metrics = calculate_run_metrics(trace_from_triage(result))
                self.assertEqual(metrics.total_latency_ms, 652)
                self.assertEqual(metrics.human_handling_ms, 60)
                self.assertEqual(Decimal(metrics.cost.enrichment_cost_usd), Decimal("0.03"))
                self.assertEqual(Decimal(metrics.cost.analyst_cost_usd), Decimal("0.0005")
                                 + inputs.spec.analyst_cost_model.cost_for(AnalystTier.TIER_2, 30))
                policy_spans = [span for span in result.stage_spans
                                if span.kind == "policy_evaluation"]
                self.assertEqual(policy_spans[0].record_ids, ())
                self.assertEqual(policy_spans[1].record_ids,
                                 (result.experiment_run.decisions[0].decision_id,))

    def test_each_terminal_task_suppresses_retry_but_newly_visible_instruction_is_requested(self):
        for outcome in HumanTaskStatus:
            with self.subTest(outcome=outcome):
                inputs, config, policy, planner, layers, component = self.setup_run(
                    future=True, outcome=outcome,
                )
                result = self.run_component(inputs, config, component)
                self.assertIsNone(result.failure)
                tasks = result.investigation.task_results
                self.assertEqual([task.status for task in tasks], [outcome, outcome])
                self.assertEqual([task.request.subject.record_id for task in tasks],
                                 ["instruction", "later-instruction"])
                initial_layer = layers[0].planner.plan.call_args.args[0]
                self.assertNotIn("later-instruction",
                                 [event.event_id for event in initial_layer.case.events])
                self.assertEqual(len(result.experiment_run.enrichment_attempts), 3)
                self.assertEqual(len(policy.contexts), 3)
                self.assertEqual(findings(policy.assessments[-1])["instruction_verification"],
                                 "unknown")
                last_context = policy.contexts[-1]
                changed = replace(last_context.case.events[1], payload={
                    **last_context.case.events[1].payload, "beneficiary": "changed",
                })
                changed_case = replace(last_context.case, events=tuple(
                    changed if event.event_id == changed.event_id else event
                    for event in last_context.case.events
                ))
                intent = planner.plan(replace(last_context, case=changed_case),
                                      policy.assessments[-1], component.contexts[-1].task_updates)
                self.assertEqual(intent.subject, subject_from_event(changed))
                self.assertNotIn(intent.request_id, [task.request.request_id for task in tasks])

        inputs, config, policy, planner, layers, _ = self.setup_run()
        scenario = replace(inputs.scenario, case=replace(inputs.scenario.case, events=tuple(
            event for event in inputs.scenario.case.events
            if event.event_type != "payment_instruction_sent"
        )))
        inputs = replace(inputs, scenario=scenario, spec=replace(
            inputs.spec, scenario_ref=replace(inputs.spec.scenario_ref,
                                             content_hash=scenario_fingerprint(scenario)),
        ))
        component = ApiOnlyInvestigationComponent(inputs, policy, planner,
                                                 investigation_layers=layers)
        result = self.run_component(inputs, config, component)
        self.assertIsNone(result.failure)
        self.assertEqual(result.investigation.task_results, ())
        self.assertEqual(len(policy.contexts), 1)

    def test_adapter_rejects_cross_run_reuse_and_altered_retained_records(self):
        inputs, config, policy, planner, layers, component = self.setup_run()
        result = self.run_component(inputs, config, component)
        self.assertIsNone(result.failure)
        initial, resumed = component.contexts
        fresh = ApiOnlyInvestigationComponent(inputs, policy, planner, investigation_layers=layers)
        with self.assertRaisesRegex(WorkflowError, "bound experiment"):
            fresh.advance(replace(initial, run_id="another-run"))
        first = fresh.advance(initial)
        self.assertIsNotNone(first.human_task)
        altered = replace(resumed.enrichment_attempts[0], response={"same_id": "different_payload"})
        with self.assertRaisesRegex(WorkflowError, "completed enrichment history"):
            fresh.advance(replace(resumed, enrichment_attempts=(
                altered, *resumed.enrichment_attempts[1:],
            )))
        with self.assertRaisesRegex(WorkflowError, "issued requests"):
            fresh.advance(replace(resumed, task_updates=()))
        final = fresh.advance(resumed)
        self.assertIsNone(final.human_task)
        self.assertEqual(final.enrichment_attempts, ())
        with self.assertRaisesRegex(WorkflowError, "unused turn"):
            fresh.advance(initial)

    def test_partial_lookup_and_assessment_failures_preserve_paid_work(self):
        for failure in ("lookup", "assessment", "future-observation", "failure-stage-collision"):
            with self.subTest(failure=failure):
                inputs, config, policy, planner, layers, _ = self.setup_run()
                if failure != "assessment":
                    fixtures = inputs.scenario.enrichment_fixtures
                    if failure in {"lookup", "failure-stage-collision"}:
                        fixtures = fixtures[:2]
                    else:
                        fixtures = (*fixtures[:2], replace(fixtures[2], observed_at=at(10_000)))
                    scenario = replace(inputs.scenario, enrichment_fixtures=fixtures)
                    inputs = replace(inputs, scenario=scenario, spec=replace(
                        inputs.spec, scenario_ref=replace(
                            inputs.spec.scenario_ref, content_hash=scenario_fingerprint(scenario),
                        ),
                    ))
                    if failure == "failure-stage-collision":
                        steps = policy.plan(scenario.case)
                        policy.plan = Mock(return_value=(replace(steps[0], step_id="failure"),
                                                         *steps[1:]))
                else:
                    policy.evaluate = Mock(side_effect=RuntimeError("Do not record this payload."))
                component = ApiOnlyInvestigationComponent(inputs, policy, planner,
                                                         investigation_layers=layers)
                result = self.run_component(inputs, config, component)
                self.assertEqual(result.status, "failed")
                self.assertEqual(result.failure.code,
                                 "api_assessment_error" if failure == "assessment"
                                 else "api_enrichment_error")
                expected_calls = 2 if failure in {"lookup", "failure-stage-collision"} else 3
                self.assertEqual(len(result.experiment_run.enrichment_attempts), expected_calls)
                self.assertEqual(Decimal(result.cost.enrichment_cost_usd),
                                 Decimal("0.01") * expected_calls)
                self.assertEqual(result.experiment_run.review_requests, ())
                self.assertEqual(result.investigation.task_results, ())
                self.assertEqual(result.experiment_run.action_proposals, ())
                if failure == "future-observation":
                    self.assertEqual(policy.contexts, [])


if __name__ == "__main__":
    unittest.main()
