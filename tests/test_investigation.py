"""Verify resumed evidence visibility, bounded work, accounting, and storage isolation."""

import json
import unittest
from copy import deepcopy
from dataclasses import fields, replace
from decimal import Decimal, localcontext

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.decision_contracts import DecisionContract, DecisionQuestion
from soc_demo.domain import (
    AnalystTier,
    DecisionAccessPolicy,
    DecisionRecord,
    EnrichmentAccess,
    EnrichmentAttempt,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    Judgment,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    TypeSafePlacement,
)
from soc_demo.errors import WorkflowError
from soc_demo.experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    ExperimentSpec,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
)
from soc_demo.human_tasks import (
    HumanLaborRate,
    HumanTaskPhase,
    HumanTaskPhaseKind,
    HumanTaskScript,
    HumanTaskStatus,
    subject_from_event,
)
from soc_demo.investigation import HumanTaskIntent, InvestigationConfig
from soc_demo.metrics import calculate_run_metrics, trace_from_triage
from soc_demo.models import ModelRequest
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.scenarios import scenario_fingerprint
from soc_demo.trace import StageSpan
from test_human_tasks import at
from test_workflow import make_configuration, make_scenario, make_spec


def inputs(arm=ExperimentArm.API_ONLY):
    scenario = make_scenario()
    initial = replace(scenario.case.events[0], payload={"terms": {"beneficiary": "original"}})
    future = replace(initial, event_id="later-event", occurred_at=at(200))
    late = replace(initial, event_id="undelivered-event", occurred_at=at(340))
    entity = replace(scenario.case.entities[0], entity_id="future-only-entity")
    alert = replace(scenario.case.alerts[0], event_ids=(initial.event_id, future.event_id))
    future_alert = replace(alert, alert_id="future-alert", created_at=at(500),
                           event_ids=(late.event_id,), entity_ids=(entity.entity_id,))
    case = replace(scenario.case, events=(initial, future, late), alerts=(alert, future_alert),
                   entities=scenario.case.entities + (entity,))
    scenario = replace(scenario, case=case)
    uses_llm = arm in {
        ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE,
    }
    uses_typesafe = arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}
    config = replace(
        make_configuration(), arm=arm,
        llm_model=ModelReference("google", "gemini-test") if uses_llm else None,
        typesafe_model=ModelReference("typesafe", "test") if uses_typesafe else None,
        typesafe_placements=(TypeSafePlacement.PRIMARY_DECISION,) if uses_typesafe else (),
        decision_access=DecisionAccessPolicy(
            InitialContext.ALERT_AND_CASE, EnrichmentAccess.MCP_TOOLS, mcp_tools_enabled=True,
        ) if arm is ExperimentArm.LLM_ONLY else make_configuration().decision_access,
    )
    base = make_spec(scenario)
    spec = ExperimentSpec(**{
        item.name: config if item.name == "configuration" else getattr(base, item.name)
        for item in fields(ExperimentSpec) if item.init
    })
    experiment_input = ExperimentInput(spec, scenario)
    intent = HumanTaskIntent("verify-1", "verify_instruction", subject_from_event(initial),
                             "soc-investigator", 10_000, "Confirm the instruction independently.")
    script = HumanTaskScript(
        "verification", "1", intent.task_type, intent.subject, "fraud-operator",
        HumanLaborRate("fraud_operations", "120000", "2000"), (
            HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 20),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 30),
            HumanTaskPhase(HumanTaskPhaseKind.EXTERNAL_WAIT, 150),
        ), HumanTaskStatus.COMPLETED, {"statement": "did_not_authorize"},
    )
    configuration = InvestigationConfig("acquisition", "1", 1, 10_000, (script,))
    return experiment_input, intent, configuration


def turn(context, *, intent=None, refs=(), duration=50, cost="2", **changes):
    end = context.offset_ms + duration
    result = DecisionResult(
        decision=None if intent else DecisionRecord(
            "final", "test-component", at(end), evidence_refs=refs,
        ),
        human_task=intent,
        stage_spans=(StageSpan(f"turn-{context.turn_index}", "policy_evaluation",
                               context.offset_ms, duration),),
        completion_offset_ms=end, component_version="test-component",
        cost=ExperimentCost(other_cost_usd=cost),
    )
    return replace(result, **changes)


class Component:
    def __init__(self, callback):
        self.callback = callback
        self.contexts = []

    def advance(self, context):
        self.contexts.append(deepcopy(context))
        return self.callback(context)


def run(experiment_input, component, configuration, analyst=None):
    return ExperimentRunner().run(experiment_input, component, analyst or ScriptedAnalyst({}),
                                  investigation=configuration)


class InvestigationTest(unittest.TestCase):
    def test_shared_loop_releases_evidence_before_final_decision_and_then_runs_review(self):
        for arm in LEGACY_ARMS:
            with self.subTest(arm=arm):
                experiment_input, intent, configuration = inputs(arm)
                original_hash = scenario_fingerprint(experiment_input.scenario)
                contract = DecisionContract("verification", "1", "Assess the observation.", (
                    DecisionQuestion("verified", "Was authority denied?",
                                     {"denied": "The contact denied authority.",
                                      "unknown": "Evidence is insufficient."}, "unknown"),
                ))
                experiment_input = replace(experiment_input, decision_contract=contract)

                def advance(context):
                    if context.turn_index == 0:
                        context.case.events[0].payload["terms"]["beneficiary"] = "mutated"
                        return turn(context, intent=intent, duration=100, cost="1")
                    event = context.case.events[-1]
                    refs = (EvidenceRef("event", event.event_id),)
                    context.case.events[-1].payload["observation"]["statement"] = "mutated"
                    result = turn(context, refs=refs)
                    return replace(result, decision=replace(result.decision, judgments=(
                        Judgment("judgment", "verified", "denied", "test-component", at(350),
                                 evidence_refs=refs),
                    )), review_specs=(ReviewSpec(
                        "follow-up", "Review the next response step.", ("continue",),
                        (ReviewStep(AnalystTier.TIER_1, 10, 20),),
                    ),))

                component = Component(advance)
                with localcontext() as decimal_context:
                    decimal_context.prec = 4
                    result = run(experiment_input, component, configuration, ScriptedAnalyst({
                        "follow-up-tier_1": ScriptedResolution(ReviewOutcome.APPROVED, "continue"),
                    }))
                self.assertIsNone(result.failure)
                before, after = component.contexts
                self.assertEqual(before.offset_ms, 0)
                self.assertEqual([event.event_id for event in before.case.events], ["event-1"])
                self.assertEqual(before.case.alerts[0].event_ids, ("event-1",))
                self.assertEqual(len(before.case.entities), 1)
                self.assertEqual(after.offset_ms, 300)
                self.assertEqual(after.case.events[0].payload["terms"]["beneficiary"], "original")
                self.assertEqual(after.case.events[1].event_id, "later-event")
                self.assertEqual(len(after.case.alerts), 1)
                self.assertFalse(hasattr(before, "scenario"))
                self.assertFalse(hasattr(before, "scripts"))
                self.assertFalse(hasattr(after.task_updates[0], "labor_rate"))
                task = result.investigation.task_results[0]
                self.assertEqual(task.request.requested_at, at(100))
                self.assertEqual(task.completed_at, at(300))
                self.assertEqual(task.evidence_event.payload["observation"]["statement"],
                                 "did_not_authorize")
                self.assertEqual(result.investigation.configuration_ref, configuration.reference)
                self.assertEqual(result.investigation.turn_offsets_ms, (0, 300))
                self.assertEqual(result.experiment_run.review_requests[0].requested_at, at(350))
                self.assertEqual(scenario_fingerprint(experiment_input.scenario), original_hash)
                metrics = calculate_run_metrics(trace_from_triage(result))
                self.assertEqual(metrics.total_latency_ms, 380)
                self.assertEqual(metrics.human_queue_ms, 30)
                self.assertEqual(metrics.human_handling_ms, 50)
                self.assertEqual(metrics.time_to_human_queue_ms, 100)
                self.assertEqual(metrics.review_request_count, 1)
                self.assertEqual(Decimal(metrics.cost.other_cost_usd), Decimal("3"))
                self.assertEqual(Decimal(metrics.cost.analyst_cost_usd), Decimal("0.0005")
                                 + experiment_input.spec.analyst_cost_model.cost_for(
                                     AnalystTier.TIER_1, 20))

    def test_timeout_and_unsuccessful_contact_resume_without_fabricated_evidence(self):
        for status, timeout, handling in (
            (HumanTaskStatus.TIMED_OUT, 25, 5),
            (HumanTaskStatus.TIMED_OUT, 10, 0),
            (HumanTaskStatus.NO_RESPONSE, 10_000, 30),
            (HumanTaskStatus.FAILED, 10_000, 30),
        ):
            with self.subTest(status=status, timeout=timeout):
                experiment_input, intent, configuration = inputs()
                script = configuration.scripts[0]
                if status is not HumanTaskStatus.TIMED_OUT:
                    script = replace(script, outcome=status, observation=None,
                                     error_code="contact_failed" if status is HumanTaskStatus.FAILED
                                     else None)
                script = replace(script, labor_rate=HumanLaborRate("fraud_operations", None, None))
                configuration = replace(configuration, scripts=(script,))
                component = Component(lambda context: turn(
                    context, intent=replace(intent, timeout_ms=timeout) if context.turn_index == 0
                    else None, duration=100 if context.turn_index == 0 else 50,
                ))
                result = run(experiment_input, component, configuration)
                task = result.investigation.task_results[0]
                self.assertEqual(task.status, status)
                self.assertIsNone(task.evidence_event)
                self.assertEqual(task.handling_ms, handling)
                self.assertEqual(component.contexts[1].task_updates[0].status, status)
                self.assertEqual(result.cost.unknown_charge_count, int(handling > 0))
                self.assertFalse(any(event.source_namespace == "human-task-simulator"
                                     for event in component.contexts[1].case.events))
                self.assertIsNone(result.failure)

    def test_bounds_and_request_reuse_stop_with_incurred_work_preserved(self):
        for violation in ("count", "timeout", "reuse", "zero-duration", "deadline-overflow"):
            with self.subTest(violation=violation):
                experiment_input, intent, configuration = inputs()
                if violation == "zero-duration":
                    configuration = replace(configuration, scripts=(replace(
                        configuration.scripts[0],
                        phases=(HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 0),),
                    ),))
                if violation in {"reuse", "deadline-overflow"}:
                    configuration = replace(configuration, max_human_tasks=2)
                if violation == "deadline-overflow":
                    configuration = replace(configuration, max_task_timeout_ms=10**30)
                def advance(context):
                    requested = intent
                    if context.turn_index:
                        requested = replace(intent, request_id="verify-2",
                                            timeout_ms=10_001 if violation == "timeout" else 10_000)
                        if violation == "reuse":
                            requested = intent
                        if violation == "deadline-overflow":
                            requested = replace(requested, timeout_ms=10**30)
                    return turn(context, intent=requested, duration=100, cost="1")
                if violation == "timeout":
                    configuration = replace(configuration, max_human_tasks=2)
                component = Component(advance)
                result = run(experiment_input, component, configuration)
                self.assertEqual(len(component.contexts), 2)
                self.assertEqual(len(result.investigation.task_results), 1)
                self.assertEqual(result.experiment_run.decisions, ())
                self.assertEqual(result.experiment_run.review_requests, ())
                self.assertEqual(result.failure.code, {
                    "count": "human_task_limit", "timeout": "human_task_timeout_limit",
                    "reuse": "human_task_request_reused", "zero-duration": "human_task_limit",
                    "deadline-overflow": "human_task_configuration_error",
                }[violation])
                self.assertEqual(Decimal(result.cost.other_cost_usd), Decimal("2"))
                self.assertEqual(Decimal(result.cost.analyst_cost_usd),
                                 Decimal("0" if violation == "zero-duration" else "0.0005"))

    def test_hidden_subjects_and_undelivered_citations_cannot_be_used(self):
        experiment_input, intent, configuration = inputs()
        hidden = subject_from_event(experiment_input.scenario.case.events[1])
        script = replace(configuration.scripts[0], subject=hidden)
        component = Component(lambda context: turn(context, intent=replace(intent, subject=hidden)))
        result = run(experiment_input, component, replace(configuration, scripts=(script,)))
        self.assertEqual(result.failure.code, "human_task_subject_unavailable")
        self.assertEqual(result.investigation.task_results, ())

        component = Component(lambda context: turn(
            context, intent=intent if context.turn_index == 0 else None,
            refs=(EvidenceRef("event", "undelivered-event"),),
            duration=100 if context.turn_index == 0 else 50,
        ))
        result = run(experiment_input, component, configuration)
        self.assertEqual(result.failure.code, "invalid_decision")
        self.assertEqual(result.experiment_run.ended_at, at(350))
        self.assertEqual(Decimal(result.cost.other_cost_usd), Decimal("4"))

        scenario = experiment_input.scenario
        microsecond_event = replace(scenario.case.events[1],
                                    occurred_at="2026-09-16T12:00:00.000001+00:00")
        scenario = replace(scenario, case=replace(
            scenario.case, events=(scenario.case.events[0], microsecond_event),
            alerts=(scenario.case.alerts[0],),
        ))
        experiment_input = ExperimentInput(make_spec(scenario), scenario)
        configuration = replace(configuration, scripts=(replace(
            configuration.scripts[0], phases=(HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 1),),
        ),))
        component = Component(lambda context: turn(
            context, intent=intent if context.turn_index == 0 else None, duration=0,
        ))
        result = run(experiment_input, component, configuration)
        self.assertIsNone(result.failure)
        self.assertEqual(len(component.contexts[0].case.events), 1)
        self.assertEqual(component.contexts[1].offset_ms, 1)
        self.assertEqual(component.contexts[1].case.events[1], microsecond_event)

    def test_invalid_or_crashed_turn_retains_prior_work_without_dispatch(self):
        for violation in ("backwards", "duplicate", "exception", "overflow", "reserved"):
            with self.subTest(violation=violation):
                experiment_input, intent, configuration = inputs()
                def advance(context):
                    if context.turn_index == 0:
                        return turn(context, intent=intent, duration=100, cost="1",
                                    model_requests=(ModelRequest(
                                        context.run_id, "call-1", "google", "test", "input", at(0),
                                    ),))
                    if violation == "exception":
                        raise RuntimeError("Do not record this payload.")
                    if violation == "backwards":
                        return turn(context, stage_spans=(), completion_offset_ms=0)
                    if violation == "overflow":
                        return turn(context, completion_offset_ms=10**30)
                    if violation == "reserved":
                        return turn(context, stage_spans=(StageSpan(
                            "decision-contract-validation", "policy_evaluation", 300, 50,
                        ),))
                    return turn(context, model_requests=(ModelRequest(
                        context.run_id, "call-1", "google", "test", "input", context.logical_time,
                    ),))
                result = run(experiment_input, Component(advance), configuration)
                self.assertEqual(result.status, "failed")
                self.assertFalse(result.failure.duration_known)
                self.assertEqual(len(result.model_requests), 1)
                self.assertEqual(Decimal(result.cost.other_cost_usd), Decimal("1"))
                self.assertEqual(Decimal(result.cost.analyst_cost_usd), Decimal("0.0005"))
                self.assertEqual(result.experiment_run.decisions, ())
                self.assertEqual(result.cost.unknown_charge_count, 1)

    def test_enrichment_survives_resume_and_cannot_be_cited_before_collection(self):
        experiment_input, intent, configuration = inputs()
        attempt = EnrichmentAttempt(
            "lookup-1", "fixture", "treasury", "instruction_lookup", "payment-1",
            at(0), at(100), EvidenceStatus.AVAILABLE, 1, 100,
            response={"state": {"value": "pending"}},
        )
        refs = (EvidenceRef("enrichment", attempt.attempt_id),)
        def advance(context):
            if context.turn_index == 0:
                return turn(context, intent=intent, duration=100, enrichment_attempts=(attempt,))
            self.assertEqual(context.enrichment_attempts, (attempt,))
            context.enrichment_attempts[0].response["state"]["value"] = "mutated"
            return turn(context, refs=refs)
        result = run(experiment_input, Component(advance), configuration)
        self.assertIsNone(result.failure)
        self.assertEqual(result.experiment_run.enrichment_attempts, (attempt,))

        for created_at in (at(0), at(100)):
            with self.subTest(created_at=created_at):
                component = Component(lambda context: turn(
                    context, duration=100, enrichment_attempts=(attempt,),
                    decision=DecisionRecord("final", "test-component", created_at,
                                            evidence_refs=refs),
                ))
                result = run(experiment_input, component, configuration)
                self.assertEqual(result.failure is None, created_at == at(100))
                self.assertEqual(result.experiment_run.enrichment_attempts, (attempt,))
                self.assertEqual(Decimal(result.cost.other_cost_usd), Decimal("2"))

    def test_continuation_requires_opt_in_and_cannot_enter_legacy_snapshots(self):
        experiment_input, intent, configuration = inputs()
        component = Component(lambda context: turn(context))
        result = run(experiment_input, component, configuration)
        with self.assertRaisesRegex(RunFormatError, "investigation_config"):
            capture_run(experiment_input, result)
        legacy = replace(result, investigation=None)
        document = capture_run(experiment_input, legacy).to_dict()
        document["triage_result"].pop("investigation")
        self.assertEqual(RunSnapshot(json.dumps(document)).summary.run_id,
                         experiment_input.spec.run_id)
        document["triage_result"]["investigation"] = {"task_results": []}
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(document))
        pending = Component(lambda context: turn(context, intent=intent))
        pending.decide = lambda _: pending.advance(component.contexts[0])
        with self.assertRaisesRegex(WorkflowError, "configured resumable"):
            ExperimentRunner().run(experiment_input, pending, ScriptedAnalyst({}))
        with self.assertRaisesRegex(WorkflowError, "pending evidence"):
            replace(pending.decide(experiment_input), decision=legacy.experiment_run.decisions[0])


if __name__ == "__main__":
    unittest.main()
