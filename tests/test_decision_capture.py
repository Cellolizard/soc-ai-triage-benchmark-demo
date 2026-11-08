"""Pin historical captures and exercise normalized Google decision accounting."""

import json
import unittest
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from fault_support import make_harness
from test_actions import AllowPolicy, RecordingSimulator, make_spec_for_actions
from test_phishing_response_gate import CandidateComponent
from test_workflow import make_scenario

from soc_demo.actions import ActionExecutionService, execution_input_from_triage
from soc_demo.domain import ExperimentArm, RunMode
from soc_demo.experiment import ExperimentRunner, ExperimentSpec, _timestamp_at
from soc_demo.failures import RunFailure
from soc_demo.models import ModelError
from soc_demo.run_capture import capture_run
from soc_demo.run_records import RunFormatError, RunSnapshot
from soc_demo.sqlite_runs import SqliteRunStore
from soc_demo.trace import StageSpan


def legacy_snapshots():
    """Recreate one historical capture per workflow schema."""
    from test_investigation_snapshots import bec_snapshot, mcp_snapshot

    harness = make_harness(ExperimentArm.API_LLM, make_scenario())
    yield capture_run(harness.experiment_input, harness.run())
    yield bec_snapshot()[0]
    yield mcp_snapshot()[0]
    for inputs, triage, action, config in approval_runs():
        yield capture_run(inputs, triage, action, investigation_config=config)


def approval_runs():
    """Build the historical pending, release, and post-approval recheck fixtures."""
    import test_endpoint_malware_profile as endpoint
    import test_phishing_profile as phishing
    from test_phishing_response_gate import (
        PhishingResponseGateTest,
        record_pending_approval_simulation,
    )

    PhishingResponseGateTest.setUpClass()
    inputs, result, plan = PhishingResponseGateTest().pending_a3_context()
    yield inputs, record_pending_approval_simulation(result, plan), None, None
    for profile, scenario_id in (
        (
            phishing.load_phishing_experiment_profile(phishing.PROFILE_PATH),
            "frontier-phishing-cloud-privileged-001",
        ),
        (
            endpoint.load_corpus_profile(endpoint.PROFILE_PATH),
            "frontier-endpoint-malware-workstation-001",
        ),
    ):
        (run,) = profile.run(scenario_ids=(scenario_id,), arms=(ExperimentArm.API_ONLY,))
        yield run.experiment_input, run.triage_result, run.action_result, run.investigation_config


class LegacyHashTest(unittest.TestCase):
    def test_legacy_canonical_hashes(self):
        expected = (
            "0cc908b956d41ef9d929ef4d7d9102ce2f84d0ad911670572ba886d738b54d15",
            "0c813b5bc995a9cfddc267a29a98798279dc31232b82e13da9e86da5600efcca",
            "268117f645ecf3d9bf034838f6cb7809ba1071d3060a6e1ce7aa71ff5c19f511",
            "f8a308db49b549f1d21ab77a6f039e8f3589231438aceaaade6de5b63d0f450d",
            "7e4fcb358997d87a79e12fbe47ce2c6676f778d6ec31f379723b42550895c9dd",
            "aab70f7b8637add51ae22f283d3865959229467a9a0b806d19cb5ecafae04f37",
        )
        self.assertEqual(
            [(s.schema_version, s.content_hash) for s in legacy_snapshots()],
            list(enumerate(expected, 1)),
        )


def google_snapshot(*, usage=(100, 0), failed=False, hybrid=False, action=False, both_failed=False):
    from soc_demo.decision_call_records import DecisionCallRecord
    from soc_demo.decision_models import (
        ChoiceAnswer,
        ChoiceQuestion,
        DecisionRequest,
        DecisionResponse,
        DecisionService,
        DecisionUsage,
    )

    harness = make_harness(
        ExperimentArm.API_LLM if hybrid else ExperimentArm.API_ONLY, make_scenario()
    )
    inputs = harness.experiment_input
    if both_failed:
        harness.model.responses["api-llm-decision"] = ModelError("scripted")
    base = harness.component.decide(inputs)
    service = DecisionService.GOOGLE_DECISIONS
    model = "gemini-decision-eap"
    config = replace(
        inputs.spec.configuration,
        mode=RunMode.LIVE,
        arm=ExperimentArm("api_llm_gemini_decision" if hybrid else "api_gemini_decision"),
        settings={
            **inputs.spec.configuration.settings,
            "decision_placements": ["routing"],
            "decision_model": {
                "provider": "google",
                "service": service.value,
                "model": model,
                "api_revision": "v1beta",
            },
            "live_provider": {
                "gemini_decision_rate_card_usd_per_1k": {"input": "1", "output": "2"},
                "llm_rate_card_usd_per_1k": {"input": "1", "output": "2"},
            },
        },
    )
    spec = {item.name: getattr(inputs.spec, item.name) for item in fields(ExperimentSpec)}
    inputs = replace(inputs, spec=ExperimentSpec(**{**spec, "configuration": config}))
    start = base.completion_offset_ms
    span = StageSpan("decision-stage", "decision_model_call", start, 4, ("decision-call",))
    request = DecisionRequest(
        inputs.spec.run_id,
        "decision-call",
        _timestamp_at(inputs.spec.started_at, start),
        service,
        model,
        {},
        {"q": ChoiceQuestion("Which?", {"a": "First", "b": "Second"})},
    )
    counters = None if usage is None else DecisionUsage(*usage)
    response = (
        None
        if failed
        else DecisionResponse(
            "decision-call",
            service,
            model,
            _timestamp_at(inputs.spec.started_at, start + 4),
            {"q": ChoiceAnswer("a", {"a": 1.0, "b": 0.0}, 1.0)},
            usage=counters,
            actual_latency_ms=4,
        )
    )
    failure = (
        RunFailure(span.stage_id, "provider_error", "DecisionProviderError") if failed else None
    )
    unknown = failed or usage is None or None in usage
    amount = (
        "0"
        if failed or usage is None
        else str((Decimal(usage[0] or 0) + 2 * Decimal(usage[1] or 0)) / 1000)
    )
    call = DecisionCallRecord(request, response, span, amount, unknown, failure)
    cost = replace(
        base.cost,
        decision_model_costs={service.value: amount},
        unknown_charge_count=base.cost.unknown_charge_count + int(unknown),
    )
    terminal = dict(decision=None, action_proposals=(), review_specs=()) if failed else {}
    spans = (*base.stage_spans, span)
    if both_failed:
        spans = tuple(s for s in spans if s.stage_id != "routed-decision-composition") + (
            StageSpan("routed-decision-composition", "policy_evaluation", span.end_offset_ms, 0),
        )
        failure = RunFailure(
            "routed-decision-composition",
            f"llm:{base.failure.code}+decision_model:{failure.code}",
            f"{base.failure.exception_type}+{failure.exception_type}",
            base.failure.duration_known and failure.duration_known,
        )
    result = replace(
        base,
        **terminal,
        decision_calls=(call,),
        cost=cost,
        failure=failure,
        completion_offset_ms=call.completion_offset_ms,
        stage_spans=spans,
    )
    triage = ExperimentRunner().run(inputs, CandidateComponent(result), harness.analyst)
    action_result = None
    if action:
        action_result = ActionExecutionService().execute(
            make_spec_for_actions(AllowPolicy(), RecordingSimulator([])),
            execution_input_from_triage(triage),
        )
    return capture_run(inputs, triage, action_result), base.cost


class DecisionCaptureTest(unittest.TestCase):
    def test_known_cost_once_in_hybrid_action_and_reopened_store(self):
        snapshot, base = google_snapshot(hybrid=True, action=True)
        doc = snapshot.to_dict()
        self.assertEqual((snapshot.schema_version, doc["workflow_schema_version"]), (7, 1))
        triage = doc["triage_result"]
        self.assertEqual(len(triage["decision_calls"]), 1)
        self.assertEqual((triage["typesafe_requests"], triage["typesafe_responses"]), ([], []))
        self.assertEqual(triage["cost"]["decision_model_costs"], {"google_decisions": "0.1"})
        self.assertGreater(Decimal(base.llm_cost_usd), 0)
        self.assertEqual(snapshot.metrics.cost.llm_cost_usd, base.llm_cost_usd)
        self.assertEqual(
            Decimal(snapshot.summary.total_known_cost_usd),
            Decimal(base.total_known_cost_usd)
            + Decimal("0.1")
            + Decimal(triage["cost"]["analyst_cost_usd"]),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runs.sqlite"
            with SqliteRunStore(path) as store:
                store.save(snapshot)
            with SqliteRunStore(path, read_only=True) as store:
                self.assertEqual(store.get(snapshot.summary.run_id), snapshot)

    def test_google_approval_workflows_preserve_feature_gates(self):
        from soc_demo.decision_call_records import DecisionCallRecord
        from soc_demo.decision_models import (
            DecisionRequest,
            DecisionResponse,
            DecisionService,
            DecisionUsage,
            NoulAnswer,
            NoulQuestion,
        )

        for version, (inputs, triage, action, investigation) in enumerate(approval_runs(), 4):
            with self.subTest(version=version):
                config = inputs.spec.configuration
                binding = {
                    "provider": "google",
                    "service": "google_decisions",
                    "model": "gemini-decision-eap",
                    "api_revision": "v1beta",
                }
                config = replace(
                    config,
                    arm=ExperimentArm("api_gemini_decision"),
                    mode=RunMode.LIVE,
                    settings={
                        **config.settings,
                        "decision_model": binding,
                        "live_provider": {
                            "gemini_decision_rate_card_usd_per_1k": {"input": "0", "output": "0"}
                        },
                    },
                )
                spec = {
                    field.name: getattr(inputs.spec, field.name) for field in fields(ExperimentSpec)
                }
                inputs = replace(inputs, spec=ExperimentSpec(**{**spec, "configuration": config}))
                request = DecisionRequest(
                    inputs.spec.run_id,
                    "approval-assessment",
                    inputs.spec.started_at,
                    DecisionService.GOOGLE_DECISIONS,
                    binding["model"],
                    {},
                    {"q": NoulQuestion("Is review required?")},
                )
                response = DecisionResponse(
                    request.call_id,
                    request.service,
                    binding["model"],
                    request.requested_at,
                    {"q": NoulAnswer(1)},
                    usage=DecisionUsage(10, 0),
                )
                span = StageSpan(
                    "approval-assessment", "decision_model_call", 0, 0, (request.call_id,)
                )
                simulation = triage.approval_simulation
                triage = replace(
                    triage,
                    decision_calls=(DecisionCallRecord(request, response, span, "0", False),),
                    stage_spans=(span, *triage.stage_spans),
                    cost=replace(triage.cost, decision_model_costs={"google_decisions": "0"}),
                    approval_simulation=replace(
                        simulation, base_stage_span_count=simulation.base_stage_span_count + 1
                    ),
                    experiment_run=replace(triage.experiment_run, arm=config.arm, mode=config.mode),
                )
                if action:
                    action = replace(
                        action,
                        experiment_run=replace(
                            action.experiment_run, arm=config.arm, mode=config.mode
                        ),
                    )
                doc = capture_run(
                    inputs, triage, action, investigation_config=investigation
                ).to_dict()
                self.assertEqual(
                    (doc["schema_version"], doc["workflow_schema_version"]), (7, version)
                )
                doc["workflow_schema_version"] = 5 if version == 6 else 6
                with self.assertRaises(RunFormatError):
                    RunSnapshot(json.dumps(doc))

    def test_missing_partial_zero_and_failed_usage(self):
        for usage, failed, amount, unknown in (
            (None, False, "0", True),
            ((100, None), False, "0.1", True),
            ((0, 0), False, "0", False),
            (None, True, "0", True),
        ):
            with self.subTest(usage=usage, failed=failed):
                snapshot, base = google_snapshot(usage=usage, failed=failed)
                (call,) = snapshot.to_dict()["triage_result"]["decision_calls"]
                self.assertIs(call["unknown_charge"], unknown)
                self.assertEqual(call["cost_usd"], amount)
                self.assertEqual(
                    snapshot.summary.unknown_charge_count, base.unknown_charge_count + int(unknown)
                )
                self.assertEqual(call["response"] is None, failed)

    def test_tampered_neutral_records_are_rejected(self):
        snapshot, _ = google_snapshot()
        for path, value in (
            (("request", "service"), "typesafe_systemone"),
            (("request", "run_id"), "other"),
            (("response", "call_id"), "other"),
            (("request", "requested_model"), "other"),
            (("response", "received_at"), "2025-01-01T00:00:00Z"),
            (("request", "requested_at"), "2025-01-01T00:00:00Z"),
            (("response", "answers", "q", "probabilities"), {"a": 1, "c": 0}),
            (("response", "answers", "q", "confidence"), 2),
            (("response", "headers"), {}),
            (("response", "raw_response"), {}),
            (("response", "usage", "credentials"), {}),
            (("response",), None),
            (("stage_span", "record_ids"), ["other"]),
            (("cost_usd",), "0"),
            (("unknown_charge",), True),
        ):
            doc = snapshot.to_dict()
            target = doc["triage_result"]["decision_calls"][0]
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(doc))

    def test_google_cannot_report_output_tokens_even_if_the_cost_reconciles(self):
        snapshot, _ = google_snapshot()
        doc = snapshot.to_dict()
        triage = doc["triage_result"]
        (call,) = triage["decision_calls"]
        call["response"]["usage"]["output_tokens"] = 1
        call["cost_usd"] = "0.102"
        for cost in (triage["cost"], doc["metrics"]["cost"]):
            cost["decision_model_costs"]["google_decisions"] = "0.102"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(doc))

    def test_decision_cost_cannot_also_be_charged_as_generation(self):
        snapshot, _ = google_snapshot(hybrid=True)
        doc = snapshot.to_dict()
        for cost in (doc["triage_result"]["cost"], doc["metrics"]["cost"]):
            cost["llm_cost_usd"] = str(
                Decimal(cost["llm_cost_usd"])
                + Decimal(cost["decision_model_costs"]["google_decisions"])
            )
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(doc))

    def test_parallel_failures_match_the_decision_cause_in_the_composite(self):
        snapshot, base = google_snapshot(usage=None, failed=True, hybrid=True, both_failed=True)
        triage = snapshot.to_dict()["triage_result"]
        (call,) = triage["decision_calls"]
        self.assertIsNone(call["response"])
        self.assertEqual(call["failure"]["stage_id"], call["stage_span"]["stage_id"])
        self.assertEqual(snapshot.summary.unknown_charge_count, base.unknown_charge_count + 1)
        for field, wrong in (
            ("code", "llm:provider_error+typesafe:provider_error"),
            ("code", "llm:provider_error+decision_model:wrong_error"),
            ("exception_type", "ModelError+WrongDecisionError"),
            ("stage_id", call["stage_span"]["stage_id"]),
        ):
            doc = snapshot.to_dict()
            doc["triage_result"]["failure"][field] = wrong
            with self.subTest(field=field, wrong=wrong), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(doc))

    def test_response_less_call_requires_the_same_recorded_failure(self):
        snapshot, _ = google_snapshot(usage=None, failed=True)
        doc = snapshot.to_dict()
        doc["triage_result"]["decision_calls"][0]["failure"]["code"] = "different"
        with self.assertRaises(RunFormatError):
            RunSnapshot(json.dumps(doc))

    def test_rejects_mixed_records_wrong_feature_levels_and_coordinated_cost_edits(self):
        snapshot, _ = google_snapshot()
        for change in ("mixed", "feature", "subtotal", "rates", "duplicate", "unknown", "binding"):
            doc = snapshot.to_dict()
            triage = doc["triage_result"]
            if change == "mixed":
                triage["typesafe_requests"] = [{"run_id": snapshot.summary.run_id}]
            elif change == "feature":
                doc["workflow_schema_version"] = 5
            elif change == "subtotal":
                for cost in (triage["cost"], doc["metrics"]["cost"]):
                    cost["decision_model_costs"] = {"google_decisions": "1"}
                triage["decision_calls"][0]["cost_usd"] = "1"
            elif change == "rates":
                doc["experiment_input"]["spec"]["configuration"]["settings"]["live_provider"][
                    "gemini_decision_rate_card_usd_per_1k"
                ]["input"] = "8"
            elif change == "binding":
                settings = doc["experiment_input"]["spec"]["configuration"]["settings"]
                settings["live_provider"]["gemini_decision"] = {
                    **settings["decision_model"],
                    "model": "different-model",
                }
            elif change == "duplicate":
                triage["decision_calls"] *= 2
            else:
                for cost in (triage["cost"], doc["metrics"]["cost"]):
                    cost["unknown_charge_count"] += 1
            with self.subTest(change=change), self.assertRaises(RunFormatError):
                RunSnapshot(json.dumps(doc))
