"""Verify service-specific comparisons over stored decision model treatments."""

import json
import unittest
from copy import deepcopy
from dataclasses import fields, replace
from types import SimpleNamespace

from test_sqlite_runs import make_snapshot

from soc_demo.arm_capabilities import LEGACY_ARMS
from soc_demo.comparison import compare_runs
from soc_demo.comparison_records import ComparisonError, ComparisonPair
from soc_demo.comparison_validation import validate_pairs
from soc_demo.domain import ExperimentArm, RunMode
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunSnapshot

BINDING = {
    "provider": "google",
    "service": "google_decisions",
    "model": "gemini-decision-eap",
    "api_revision": "v1beta",
}
GOOGLE_ARMS = (ExperimentArm.API_GEMINI_DECISION, ExperimentArm.API_LLM_GEMINI_DECISION)
SOURCE_ARMS = (ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE)


def _configuration(document):
    return document["experiment_input"]["spec"]["configuration"]


def paired_documents(index=0, failed=False):
    """Build detached projections to test comparison controls in isolation."""
    documents = [make_snapshot(arm).to_dict() for arm in LEGACY_ARMS]
    for google, source in zip(GOOGLE_ARMS, SOURCE_ARMS):
        document = deepcopy(next(doc for doc in documents if _configuration(doc)["arm"] == source))
        config = _configuration(document)
        config.update(arm=google.value, typesafe_model=None, typesafe_placements=[])
        config["settings"]["decision_model"] = dict(BINDING)
        config["settings"]["decision_placements"] = ["routing"]
        for route in config["settings"]["decision_routing"]["routes"]:
            if route["primary_executor"] == "typesafe":
                route["primary_executor"] = "decision_model"
            route["comparison_executors"] = [
                "decision_model" if executor == "typesafe" else executor
                for executor in route["comparison_executors"]
            ]
        documents.append(document)
    for document in documents:
        config = _configuration(document)
        document["experiment_input"]["spec"]["run_id"] = f"case-{index}-{config['arm']}"
        config["settings"]["live_provider"] = {
            "gemini_decision": {**BINDING, "timeout_seconds": 30},
            "gemini_decision_rate_card_usd_per_1k": {"input": "0", "output": "0"},
        }
        if failed:
            document["triage_result"]["failure"] = {"code": "provider_error"}
            document["triage_result"]["decision_calls"] = []
    return documents


def as_pair(documents, index=0):
    pair = ComparisonPair(
        f"case-{index}",
        tuple(doc["experiment_input"]["spec"]["run_id"] for doc in documents),
    )
    return pair, tuple(SimpleNamespace(to_dict=lambda doc=doc: deepcopy(doc)) for doc in documents)


class DecisionComparisonValidationTest(unittest.TestCase):
    def test_seven_arms_share_controls_with_distinct_decision_services(self):
        documents = paired_documents()
        before = deepcopy(documents)
        validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)
        self.assertEqual(documents, before)

    def test_rejects_google_model_revision_rate_and_timeout_drift_even_without_responses(self):
        for location, key, value in (
            ("binding", "model", "different-model"),
            ("binding", "api_revision", "v1"),
            ("client", "timeout_seconds", 99),
            ("rates", "input", "0.01"),
        ):
            with self.subTest(location=location, key=key):
                first = paired_documents()
                second = paired_documents(1, failed=True)
                for document in second:
                    config = _configuration(document)
                    if config["arm"] not in {arm.value for arm in GOOGLE_ARMS}:
                        continue
                    settings = config["settings"]
                    target = (
                        settings["decision_model"]
                        if location == "binding"
                        else settings["live_provider"][
                            "gemini_decision"
                            if location == "client"
                            else "gemini_decision_rate_card_usd_per_1k"
                        ]
                    )
                    target[key] = value
                with self.assertRaises(ComparisonError):
                    validate_pairs(
                        (as_pair(first), as_pair(second, 1)),
                        ExperimentArm.API_ONLY,
                        profile_setting_overrides=("decision_model", "live_provider"),
                    )

    def test_rejects_conflicting_google_binding_and_client_identity(self):
        documents = paired_documents()
        google = documents[-1]
        _configuration(google)["settings"]["live_provider"]["gemini_decision"]["model"] = "other"
        with self.assertRaises(ComparisonError):
            validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)

    def test_matching_jev_google_routes_require_version_ownership_and_overlap_equality(self):
        for alteration in ("version", "primary", "comparison", "question"):
            with self.subTest(alteration=alteration):
                documents = paired_documents()
                plan = _configuration(documents[-1])["settings"]["decision_routing"]
                if alteration == "version":
                    plan["version"] += "-changed"
                elif alteration == "primary":
                    plan["routes"][0]["primary_executor"] = "llm"
                elif alteration == "comparison":
                    plan["routes"][0]["comparison_executors"] = []
                else:
                    plan["routes"][0]["question_id"] += "-changed"
                with self.assertRaisesRegex(ComparisonError, "routing"):
                    validate_pairs(
                        (as_pair(documents),),
                        ExperimentArm.API_ONLY,
                        profile_setting_overrides=("decision_routing",),
                    )

    def test_still_rejects_changed_sop_or_analyst_controls(self):
        for field in ("sop_bundle", "scenario"):
            documents = paired_documents()
            documents[-1]["experiment_input"][field] = {"changed": True}
            with self.subTest(field=field), self.assertRaises(ComparisonError):
                validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)
        documents = paired_documents()
        documents[-1]["experiment_input"]["spec"]["review_timing"] = [{"changed": True}]
        with self.assertRaises(ComparisonError):
            validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)

    def test_route_normalization_preserves_literal_identifiers(self):
        documents = paired_documents()
        for document in documents:
            config = _configuration(document)
            plan = config["settings"].get("decision_routing")
            if plan:
                plan["version"] = "typesafe-in-version"
                plan["routes"][0]["question_id"] = "typesafe_in_question"
        validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)

    def test_google_route_cannot_retain_the_legacy_executor_token(self):
        documents = paired_documents()
        plan = _configuration(documents[-2])["settings"]["decision_routing"]
        plan["routes"][0]["primary_executor"] = "typesafe"
        with self.assertRaisesRegex(ComparisonError, "routing"):
            validate_pairs((as_pair(documents),), ExperimentArm.API_ONLY)


class DecisionComparisonReportTest(unittest.TestCase):
    def test_seven_captured_arms_compare_with_service_costs_and_a_failed_call(self):
        snapshots = seven_snapshots(failed_google=True)
        store = SimpleNamespace(
            get={snapshot.summary.run_id: snapshot for snapshot in snapshots}.get
        )
        report = compare_runs(
            store,
            (ComparisonPair("case", tuple(snapshot.summary.run_id for snapshot in snapshots)),),
            baseline_arm=ExperimentArm.API_ONLY,
        )
        self.assertEqual(len(report.summaries), 7)
        self.assertEqual(report.typesafe_model.provider, "typesafe")
        self.assertEqual(report.decision_models, {"google_decisions": BINDING})
        google = next(item for item in report.comparisons if item.arm is GOOGLE_ARMS[0])
        self.assertEqual(google.metrics.terminal_outcome, "failed")
        self.assertEqual(google.metrics.cost.decision_model_costs, {"google_decisions": "0"})
        self.assertIsNone(google.total_cost_delta_usd)

    def test_report_keeps_requested_google_binding_separate_from_jev(self):
        google = make_google_snapshot()
        baseline = make_snapshot(run_id="baseline", mode=RunMode.LIVE)
        document = baseline.to_dict()
        _configuration(document)["settings"]["live_provider"] = {}
        baseline = RunSnapshot(json.dumps(document))
        store = SimpleNamespace(
            get={baseline.summary.run_id: baseline, google.summary.run_id: google}.get
        )
        report = compare_runs(
            store,
            (ComparisonPair("case", (baseline.summary.run_id, google.summary.run_id)),),
            baseline_arm=ExperimentArm.API_ONLY,
        )
        self.assertEqual(report.decision_models, {"google_decisions": BINDING})
        self.assertIsNone(report.typesafe_model)
        self.assertEqual(
            report.comparisons[1].metrics.cost.decision_model_costs, {"google_decisions": "0.003"}
        )


def make_google_snapshot(*, failed=False, reported_model=None, reported_id=None, hybrid=False):
    """Capture an offline call with an explicitly authored response and tariff."""
    from fault_support import make_harness
    from test_phishing_response_gate import CandidateComponent
    from test_workflow import make_scenario

    from soc_demo.decision_call_records import DecisionCallRecord
    from soc_demo.decision_models import (
        ChoiceAnswer,
        ChoiceQuestion,
        DecisionRequest,
        DecisionResponse,
        DecisionService,
        DecisionUsage,
    )
    from soc_demo.experiment import ExperimentRunner, ExperimentSpec, _timestamp_at
    from soc_demo.failures import RunFailure
    from soc_demo.trace import StageSpan

    harness = make_harness(
        ExperimentArm.API_LLM if hybrid else ExperimentArm.API_ONLY, make_scenario()
    )
    inputs = harness.experiment_input
    result = harness.component.decide(inputs)
    arm = ExperimentArm.API_LLM_GEMINI_DECISION if hybrid else ExperimentArm.API_GEMINI_DECISION
    source = make_harness(SOURCE_ARMS[1 if hybrid else 0], make_scenario())
    routes = deepcopy(source.experiment_input.spec.configuration.settings["decision_routing"])
    for route in routes["routes"]:
        if route["primary_executor"] == "typesafe":
            route["primary_executor"] = "decision_model"
        route["comparison_executors"] = [
            "decision_model" if executor == "typesafe" else executor
            for executor in route["comparison_executors"]
        ]
    config = replace(
        inputs.spec.configuration,
        arm=arm,
        mode=RunMode.LIVE,
        settings={
            **inputs.spec.configuration.settings,
            "decision_model": dict(BINDING),
            "decision_routing": routes,
            "decision_placements": ["routing"],
            "live_provider": {
                "gemini_decision": {**BINDING, "timeout_seconds": 30},
                "gemini_decision_rate_card_usd_per_1k": {"input": "0.03", "output": "0"},
                "llm_rate_card_usd_per_1k": {"input": "1", "output": "2"},
            },
        },
    )
    spec = {field.name: getattr(inputs.spec, field.name) for field in fields(ExperimentSpec)}
    inputs = replace(
        inputs,
        spec=ExperimentSpec(
            **{**spec, "configuration": config, "run_id": f"report-{arm.value}-trial-0-case"}
        ),
    )
    result = replace(
        result,
        model_requests=tuple(
            replace(request, run_id=inputs.spec.run_id) for request in result.model_requests
        ),
    )
    start = result.completion_offset_ms
    request = DecisionRequest(
        inputs.spec.run_id,
        "recorded-google",
        _timestamp_at(inputs.spec.started_at, start),
        DecisionService.GOOGLE_DECISIONS,
        BINDING["model"],
        {},
        {"q": ChoiceQuestion("Which outcome?", {"a": "First", "b": "Second"})},
    )
    response = (
        None
        if failed
        else DecisionResponse(
            request.call_id,
            request.service,
            request.requested_model,
            _timestamp_at(inputs.spec.started_at, start + 5),
            {"q": ChoiceAnswer("a", {"a": 1, "b": 0}, 1)},
            usage=DecisionUsage(100, 0),
            reported_model=reported_model,
            provider_response_id=reported_id,
            simulated_latency_ms=5,
        )
    )
    span = StageSpan("google-assessment", "decision_model_call", start, 5, (request.call_id,))
    failure = (
        RunFailure(span.stage_id, "provider_error", "DecisionProviderError", False)
        if failed
        else None
    )
    amount = "0" if failed else "0.003"
    call = DecisionCallRecord(request, response, span, amount, failed, failure)
    result = replace(
        result,
        decision_calls=(call,),
        stage_spans=(*result.stage_spans, span),
        completion_offset_ms=start + 5,
        failure=failure,
        cost=replace(
            result.cost,
            decision_model_costs={"google_decisions": amount},
            unknown_charge_count=result.cost.unknown_charge_count + int(failed),
        ),
        **({"decision": None, "action_proposals": (), "review_specs": ()} if failed else {}),
    )
    triage = ExperimentRunner().run(inputs, CandidateComponent(result), harness.analyst)
    return capture_run(inputs, triage)


def seven_snapshots(*, failed_google=False):
    snapshots = [
        make_snapshot(arm, run_id=f"report-{arm.value}-trial-0-case", mode=RunMode.LIVE)
        for arm in LEGACY_ARMS
    ]
    snapshots.extend(
        (make_google_snapshot(failed=failed_google), make_google_snapshot(hybrid=True))
    )
    live = {
        "gemini": {"model": "gemini-test", "timeout_seconds": 30},
        "llm_rate_card_usd_per_1k": {"input": "1", "output": "2"},
        "typesafe": {"model": "jev-test", "timeout_seconds": 30},
        "typesafe_rate_card_usd_per_1k": {"input": "1", "output": "2"},
        "gemini_decision": {**BINDING, "timeout_seconds": 30},
        "gemini_decision_rate_card_usd_per_1k": {"input": "0.03", "output": "0"},
    }
    captured = []
    for snapshot in snapshots:
        document = snapshot.to_dict()
        _configuration(document)["settings"]["live_provider"] = deepcopy(live)
        captured.append(RunSnapshot(json.dumps(document)))
    return tuple(captured)


if __name__ == "__main__":
    unittest.main()
