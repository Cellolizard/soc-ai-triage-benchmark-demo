"""Verify resumable API+TypeSafe assessments and their retained work."""

import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.api_typesafe_investigation import run_api_typesafe_investigation
from soc_demo.domain import (
    ActionProposal,
    ActionRisk,
    AnalystTier,
    DecisionRecord,
    EvidenceRef,
    ExperimentArm,
    ReviewOutcome,
)
from soc_demo.experiment import (
    PolicyResult,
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
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.sqlite_runs import SqliteRunStore
from soc_demo.typesafe import (
    NoulAnswer,
    NoulQuestion,
    ScriptedTypeSafeClient,
    TypeSafeResponse,
    TypeSafeUsage,
)
from soc_demo.typesafe_decision import TypeSafeCostModel
from soc_demo.scenarios import scenario_fingerprint
from test_api_typesafe import make_api_typesafe_input
from test_workflow import MaliciousUrlPolicy


def make_input(*, include_future_event=False):
    experiment_input = make_api_typesafe_input()
    if not include_future_event:
        return experiment_input
    scenario = experiment_input.scenario
    future_event = replace(
        scenario.case.events[0],
        event_id="future-event",
        occurred_at="2026-09-16T12:00:01+00:00",
        payload={"marker": "not-yet-visible"},
    )
    alert = replace(
        scenario.case.alerts[0],
        event_ids=(*scenario.case.alerts[0].event_ids, future_event.event_id),
    )
    case = replace(
        scenario.case,
        alerts=(alert,),
        events=(*scenario.case.events, future_event),
    )
    scenario = replace(scenario, case=case)
    return replace(
        experiment_input,
        scenario=scenario,
        spec=replace(
            experiment_input.spec,
            scenario_ref=replace(
                experiment_input.spec.scenario_ref,
                content_hash=scenario_fingerprint(scenario),
            ),
        ),
    )


class IsMaliciousQuestionPlanner:
    version = "is-malicious-question-v1"

    def plan(self, state):
        return {"is_malicious": NoulQuestion("Does the evidence indicate malicious activity?")}


class EvidenceDecisionPolicy:
    version = "typesafe-evidence-policy-v1"

    def evaluate(self, context):
        answer = context.response.answers["is_malicious"]
        if not isinstance(answer, NoulAnswer) or answer.noul < 0.9:
            return PolicyResult(
                decision=DecisionRecord(
                    "decision-insufficient-evidence",
                    "typesafe_policy",
                    context.response.received_at,
                    abstained=True,
                )
            )

        attempt = context.evidence_by_step["url-reputation"]
        evidence_ref = EvidenceRef("enrichment", attempt.attempt_id)
        proposal = ActionProposal(
            "proposal-quarantine-host",
            "quarantine_host",
            "host-1",
            ActionRisk.HIGH,
            True,
            "typesafe_policy",
            context.response.received_at,
            (evidence_ref,),
        )
        return PolicyResult(
            decision=DecisionRecord(
                "decision-malicious",
                "typesafe_policy",
                context.response.received_at,
                proposed_action_ids=(proposal.proposal_id,),
                evidence_refs=(evidence_ref,),
            ),
            action_proposals=(proposal,),
            review_specs=(
                ReviewSpec(
                    "review-quarantine-host",
                    "Quarantining a host requires analyst approval.",
                    ("approve", "reject"),
                    (ReviewStep(AnalystTier.TIER_1, 5, 7),),
                    (proposal.proposal_id,),
                ),
            ),
        )


class CollectEvidencePlanner:
    version = "mock-evidence-planner-v1"

    def plan(self, context, assessment, completed_tasks):
        if not assessment.decision.abstained or completed_tasks:
            return None
        event = context.case.events[0]
        return HumanTaskIntent(
            "collect-message-review",
            "inspect_reported_message",
            subject_from_event(event),
            "soc-analyst-1",
            100,
            "Collect the outstanding message review record.",
        )


class NoHumanEvidencePlanner:
    version = "no-human-evidence-planner-v1"

    def plan(self, context, assessment, completed_tasks):
        return None


def make_task_configuration(experiment_input):
    event = experiment_input.scenario.case.events[0]
    subject = subject_from_event(event)
    script = HumanTaskScript(
        "private-script-id",
        "1",
        "inspect_reported_message",
        subject,
        "tier-1-analyst",
        HumanLaborRate("tier_1", "104000", "2080"),
        (
            HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 2),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 3),
            HumanTaskPhase(HumanTaskPhaseKind.EXTERNAL_WAIT, 8),
        ),
        HumanTaskStatus.COMPLETED,
        {"record_id": "review-record-1", "result": "confirmed"},
    )
    return InvestigationConfig("typesafe-evidence", "1", 1, 100, (script,))


def make_response(call_id, noul, received_at):
    return TypeSafeResponse(
        call_id=call_id,
        response_id=f"response-{call_id}",
        model="jev-latest",
        answers={"is_malicious": NoulAnswer(noul)},
        usage=TypeSafeUsage(input_tokens=100, output_tokens=20),
        received_at=received_at,
        simulated_latency_ms=15,
    )


def make_client(
    *, include_second=True, first_answer=0.1, second_answer=0.99,
    second_received_at="2026-09-16T12:00:00.118000+00:00",
):
    responses = {
        "typesafe-assessment-turn-0": make_response(
            "typesafe-assessment-turn-0", first_answer,
            "2026-09-16T12:00:00.090000+00:00",
        ),
    }
    if include_second:
        responses["typesafe-assessment-turn-1"] = make_response(
            "typesafe-assessment-turn-1", second_answer,
            second_received_at,
        )
    return ScriptedTypeSafeClient(responses)


def run_investigation(
    *, include_future_event=False, include_second=True, analyst_response=ReviewOutcome.REJECTED,
    first_answer=0.1, answer=0.99, human_planner=None, second_received_at=None,
    client_exception=False,
):
    experiment_input = make_input(include_future_event=include_future_event)
    client = make_client(
        include_second=include_second,
        first_answer=first_answer,
        second_answer=answer,
        second_received_at=(
            second_received_at or "2026-09-16T12:00:00.118000+00:00"
        ),
    )
    if client_exception:
        client = RuntimeErrorOnSecondTypeSafeCall(client)
    task_configuration = make_task_configuration(experiment_input)
    analyst = ScriptedAnalyst({
        "review-quarantine-host-tier_1": ScriptedResolution(
            analyst_response,
            "reject" if analyst_response is ReviewOutcome.REJECTED else "approve",
        ),
    })
    result = run_api_typesafe_investigation(
        experiment_input,
        client,
        MaliciousUrlPolicy(),
        IsMaliciousQuestionPlanner(),
        EvidenceDecisionPolicy(),
        human_planner or CollectEvidencePlanner(),
        analyst,
        task_configuration,
        TypeSafeCostModel(input_cost_per_1k_usd="1", output_cost_per_1k_usd="2"),
    )
    return experiment_input, client, task_configuration, result


def _insert_future_event_into_first_request(document):
    scenario_case = document["experiment_input"]["scenario"]["case"]
    future_event = next(
        event for event in scenario_case["events"] if event["event_id"] == "future-event"
    )
    request_case = document["triage_result"]["typesafe_requests"][0]["state"]["case"]
    request_case["events"].append(deepcopy(future_event))
    request_case["alerts"][0]["event_ids"].append("future-event")


class RuntimeErrorOnSecondTypeSafeCall:
    def __init__(self, scripted_client):
        self.scripted_client = scripted_client
        self.version = scripted_client.version
        self.calls = []

    def evaluate(self, request):
        self.calls.append(deepcopy(request))
        if request.call_id == "typesafe-assessment-turn-1":
            raise RuntimeError("provider transport interruption")
        return self.scripted_client.evaluate(request)


class ApiTypeSafeInvestigationTest(unittest.TestCase):
    def test_reassessment_sees_collected_evidence_and_keeps_approval_gate(self):
        experiment_input, client, configuration, result = run_investigation(
            include_future_event=True,
        )

        self.assertIsNone(result.failure)
        self.assertEqual(result.status, "triage_complete")
        self.assertEqual(result.investigation.turn_offsets_ms, (0, 103))
        self.assertEqual(len(result.investigation.task_results), 1)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(len(result.typesafe_requests), 2)
        self.assertEqual(len(result.typesafe_responses), 2)
        self.assertEqual(
            [event["event_id"] for event in client.calls[0].state["case"]["events"]],
            ["event-1"],
        )
        resumed_events = client.calls[1].state["case"]["events"]
        self.assertEqual(
            [event["event_id"] for event in resumed_events],
            ["event-1", result.investigation.task_results[0].evidence_event.event_id],
        )
        self.assertEqual(
            resumed_events[1]["payload"]["observation"],
            {"record_id": "review-record-1", "result": "confirmed"},
        )
        self.assertNotIn("future-event", json.dumps(client.calls[1].state))
        for request in client.calls:
            self.assertNotIn("private-script-id", json.dumps(request.state))
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.typesafe_cost_usd, "0.28")
        self.assertEqual(
            [span.duration_ms for span in result.stage_spans if span.kind == "typesafe_call"],
            [15, 15],
        )
        self.assertEqual(len(result.experiment_run.review_requests), 1)
        self.assertEqual(
            result.experiment_run.review_requests[0].resolution.outcome,
            ReviewOutcome.REJECTED,
        )
        self.assertTrue(result.experiment_run.action_proposals[0].requires_approval)
        self.assertEqual(
            configuration.reference,
            result.investigation.configuration_ref,
        )
        self.assertEqual(experiment_input.spec.configuration.arm, ExperimentArm.API_TYPESAFE)

    def test_sufficient_evidence_skips_collection_but_does_not_skip_approval(self):
        _, client, _, result = run_investigation(
            include_second=False,
            first_answer=0.99,
            human_planner=NoHumanEvidencePlanner(),
        )

        self.assertIsNone(result.failure)
        self.assertEqual(result.status, "triage_complete")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result.investigation.task_results, ())
        self.assertEqual(len(result.experiment_run.review_requests), 1)
        self.assertEqual(
            result.experiment_run.review_requests[0].resolution.outcome,
            ReviewOutcome.REJECTED,
        )

    def test_second_evaluation_failure_preserves_work_without_issuing_a_decision(self):
        _, client, configuration, result = run_investigation(
            include_second=False,
            client_exception=True,
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "provider_error")
        self.assertFalse(result.failure.duration_known)
        self.assertEqual(result.failure.exception_type, "TypeSafeError")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(len(result.typesafe_requests), 2)
        self.assertEqual(len(result.typesafe_responses), 1)
        self.assertEqual(len(result.investigation.task_results), 1)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.experiment_run.decisions, ())
        self.assertEqual(result.experiment_run.action_proposals, ())
        self.assertEqual(result.experiment_run.review_requests, ())
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.typesafe_cost_usd, "0.14")
        self.assertEqual(result.cost.unknown_charge_count, 1)
        self.assertEqual(configuration.reference, result.investigation.configuration_ref)

    def test_invalid_response_time_keeps_request_cost_and_elapsed_time(self):
        _, _, _, result = run_investigation(
            include_future_event=True,
            second_received_at="2026-09-16T12:00:00+00:00",
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.failure.code, "invalid_response")
        self.assertEqual(len(result.typesafe_requests), 2)
        self.assertEqual(len(result.typesafe_responses), 1)
        self.assertEqual(len(result.investigation.task_results), 1)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(result.cost.typesafe_cost_usd, "0.28")
        self.assertEqual(result.cost.unknown_charge_count, 0)
        self.assertEqual(
            [span.duration_ms for span in result.stage_spans if span.kind == "typesafe_call"],
            [15, 15],
        )
        self.assertEqual(result.experiment_run.ended_at, "2026-09-16T12:00:00.118000+00:00")
        self.assertEqual(result.experiment_run.decisions, ())
        self.assertEqual(result.experiment_run.review_requests, ())

    def test_saved_two_turn_run_round_trips_without_provider_execution(self):
        experiment_input, client, configuration, result = run_investigation(
            include_future_event=True,
        )
        snapshot = capture_run(
            experiment_input,
            result,
            investigation_config=configuration,
        )

        self.assertEqual(snapshot.schema_version, 2)
        document = snapshot.to_dict()
        self.assertEqual(
            [request["call_id"] for request in document["triage_result"]["typesafe_requests"]],
            ["typesafe-assessment-turn-0", "typesafe-assessment-turn-1"],
        )
        self.assertEqual(
            len(document["triage_result"]["typesafe_responses"]),
            2,
        )
        restored = RunSnapshot(snapshot.document_json)
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            with SqliteRunStore(database) as store:
                store.save(restored)
            with SqliteRunStore(database, read_only=True) as store:
                loaded = store.get(snapshot.summary.run_id)

        self.assertEqual(loaded, snapshot)
        self.assertEqual(loaded.metrics, snapshot.metrics)

    def test_snapshot_reconciles_typesafe_time_evidence_and_responses(self):
        experiment_input, _, configuration, result = run_investigation(
            include_future_event=True,
        )
        snapshot = capture_run(
            experiment_input,
            result,
            investigation_config=configuration,
        )
        changes = (
            lambda document: document["triage_result"]["typesafe_requests"][0].update(
                requested_at="2026-09-16T11:59:59.999000+00:00"
            ),
            lambda document: _insert_future_event_into_first_request(document),
            lambda document: document["triage_result"].update(typesafe_responses=[]),
        )

        for change in changes:
            document = snapshot.to_dict()
            change(document)
            with self.subTest(change=change), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(document))


if __name__ == "__main__":
    unittest.main()
