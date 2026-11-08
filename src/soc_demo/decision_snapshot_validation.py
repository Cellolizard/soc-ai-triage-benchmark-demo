"""Reconcile normalized decision calls in version-seven snapshots."""

from collections import Counter
from dataclasses import fields
from datetime import datetime, timedelta
from decimal import Decimal

from .arm_capabilities import GOOGLE_DECISION_ARMS
from .decision_call_records import DecisionCallRecord
from .decision_model_stage import DecisionCostModel
from .decision_models import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    DecisionService,
    DecisionUsage,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
)
from .domain import ExperimentArm, SchemaError
from .failures import RunFailure
from .llm_decision import LlmCostModel
from .models import ModelUsage
from .trace import StageSpan


def workflow_feature_level(triage, investigation_config):
    """Return the schema the historical writer would select for this workflow."""
    simulation = triage.get("approval_simulation")
    release = simulation.get("release_decision") if simulation is not None else None
    if (
        release
        and any(item["condition_id"].startswith("post_approval_") for item in release["conditions"])
    ) or any(
        attempt["operation"]
        in {
            "configuration_item_release_check",
            "host_state_release_check",
            "export_scope_release_check",
        }
        for attempt in triage["experiment_run"]["enrichment_attempts"]
    ):
        return 6
    if release is not None:
        return 5
    if simulation is not None:
        return 4
    if investigation_config is not None:
        return 3 if investigation_config.get("mcp_tool_definitions") else 2
    return 1


def _record_values(record_type, value):
    keys = {item.name for item in fields(record_type) if item.init}
    if not isinstance(value, dict) or keys != value.keys():
        raise SchemaError("decision record fields do not match the snapshot schema")
    return dict(value)


def _typed_values(mapping, variants):
    if not isinstance(mapping, dict):
        raise SchemaError("decision questions and answers must be objects")
    result = {}
    for key, value in mapping.items():
        if not isinstance(value, dict):
            raise SchemaError("decision questions and answers must contain typed objects")
        data = value.copy()
        variant = variants.get(data.pop("type", None))
        if variant is None:
            raise SchemaError("unrecognized decision question or answer type")
        result[key] = variant(**_record_values(variant, data))
    return result


def _decision_call(value):
    data = _record_values(DecisionCallRecord, value)
    request = _record_values(DecisionRequest, data["request"])
    request["service"] = DecisionService(request["service"])
    request["questions"] = _typed_values(
        request["questions"],
        {
            "noul": NoulQuestion,
            "choice": ChoiceQuestion,
            "score": ScoreQuestion,
        },
    )
    data["request"] = DecisionRequest(**request)
    if data["response"] is not None:
        response = _record_values(DecisionResponse, data["response"])
        response["service"] = DecisionService(response["service"])
        response["answers"] = _typed_values(
            response["answers"],
            {
                "noul": NoulAnswer,
                "choice": ChoiceAnswer,
                "score": ScoreAnswer,
            },
        )
        if response["usage"] is not None:
            response["usage"] = DecisionUsage(**_record_values(DecisionUsage, response["usage"]))
        data["response"] = DecisionResponse(**response)
    stage = _record_values(StageSpan, data["stage_span"])
    if not isinstance(stage["record_ids"], list):
        raise SchemaError("decision stage record_ids must be an array")
    data["stage_span"] = StageSpan(**{**stage, "record_ids": tuple(stage["record_ids"])})
    if data["failure"] is not None:
        data["failure"] = RunFailure(**_record_values(RunFailure, data["failure"]))
    return DecisionCallRecord(**data)


def _matches_routed_failure(call, failure, arm, spans, triage):
    """Match the decision cause recorded alongside a concurrent generation failure."""
    if (
        arm is not ExperimentArm.API_LLM_GEMINI_DECISION
        or failure is None
        or failure.stage_id != "routed-decision-composition"
        or call.failure is None
    ):
        return False
    codes = failure.code.split("+")
    exceptions = failure.exception_type.split("+")
    if (
        len(codes) != 2
        or codes[0]
        not in {
            "llm:provider_error",
            "llm:invalid_response",
            "llm:invalid_decision",
        }
        or codes[1] != f"decision_model:{call.failure.code}"
        or len(exceptions) != 2
        or not exceptions[0]
        or exceptions[1] != call.failure.exception_type
        or (failure.duration_known and not call.failure.duration_known)
    ):
        return False
    composition = next((span for span in spans if span.stage_id == failure.stage_id), None)
    if (
        composition is None
        or composition.kind != "policy_evaluation"
        or composition.duration_ms
        or composition.start_offset_ms < call.completion_offset_ms
    ):
        return False
    # The routed hybrid runs one generation call alongside the decision assessment.
    requests = triage["model_requests"]
    if len(requests) != 1:
        return False
    (request,) = requests
    call_id = request["call_id"]
    response = next(
        (
            r
            for r in triage["model_responses"]
            if all(r[key] == request[key] for key in ("call_id", "provider", "model"))
        ),
        None,
    )
    if codes[0] == "llm:provider_error" and triage["model_responses"]:
        return False
    if codes[0] == "llm:invalid_decision" and response is None:
        return False
    response_id = response.get("response_id") if response is not None else None
    suffix = (response_id or "local") if response is not None else "failed"
    return any(
        span.kind == "llm_call"
        and span.stage_id == f"{call_id}-{suffix}"
        and span.record_ids == (response_id or call_id,)
        and span.end_offset_ms <= composition.start_offset_ms
        for span in spans
    )


def _validate_generation_subtotal(triage, live, arm, cost):
    """Reconcile the separate generation charge so decision usage is counted once."""
    requests = triage["model_requests"]
    responses = triage["model_responses"]
    if (requests or responses) and arm is not ExperimentArm.API_LLM_GEMINI_DECISION:
        raise SchemaError("generation records require the hybrid Google decision arm")
    rates = live.get("llm_rate_card_usd_per_1k", {})
    prices = LlmCostModel(rates.get("input"), rates.get("output"))
    responses_by_call = {response["call_id"]: response for response in responses}
    known = Decimal(0)
    unknown = 0
    for request in requests:
        response = responses_by_call.get(request["call_id"])
        # A mismatched generation response is retained on a failed run but incurs
        # an unknown charge, just as in record_provider_call.
        if response is None or any(response[k] != request[k] for k in ("provider", "model")):
            unknown += 1
            continue
        amount, is_unknown = prices.cost_for(ModelUsage(**(response["usage"] or {})))
        known += amount
        unknown += int(is_unknown)
    if known != Decimal(cost.llm_cost_usd):
        raise SchemaError("generation subtotal does not match its own requests and rates")
    return unknown


def validate_decision_calls(document, run, spans, cost, failure):
    """Verify provider bindings, timelines and subtotals and return unknown provider charges."""
    configuration = document["experiment_input"]["spec"]["configuration"]
    triage = document["triage_result"]
    settings = configuration["settings"]
    binding = settings.get("decision_model")
    if (
        run.arm not in GOOGLE_DECISION_ARMS
        or not isinstance(binding, dict)
        or set(binding) != {"provider", "service", "model", "api_revision"}
        or binding["provider"] != "google"
        or binding["service"] != "google_decisions"
        or binding["api_revision"] != "v1beta"
        or not isinstance(binding["model"], str)
        or not binding["model"].strip()
        or configuration["typesafe_model"] is not None
        or configuration["typesafe_placements"] != []
    ):
        raise SchemaError("decision calls require a pinned Google Decisions binding")
    if (
        triage["typesafe_requests"] != []
        or triage["typesafe_responses"] != []
        or Decimal(cost.typesafe_cost_usd)
        or any(s.kind == "typesafe_call" for s in spans)
    ):
        raise SchemaError("Google decision capture contains legacy TypeSafe records")
    live = settings.get("live_provider", {})
    if "gemini_decision" in live:
        live_binding = live["gemini_decision"]
        if not isinstance(live_binding, dict) or any(
            live_binding.get(key) != value for key, value in binding.items()
        ):
            raise SchemaError("live decision binding differs from the configured decision model")
    rates = live.get("gemini_decision_rate_card_usd_per_1k", {})
    prices = DecisionCostModel(rates.get("input"), rates.get("output"))
    if not isinstance(triage["decision_calls"], list):
        raise SchemaError("decision_calls must be an array")
    calls = [_decision_call(value) for value in triage["decision_calls"]]
    if Counter(call.stage_span for call in calls) != Counter(
        span for span in spans if span.kind == "decision_model_call"
    ):
        raise SchemaError("decision calls must match their recorded stages")
    if len({call.request.call_id for call in calls}) != len(calls):
        raise SchemaError("decision call IDs must be unique")
    if {call.request.call_id for call in calls}.intersection(
        request["call_id"] for request in triage["model_requests"]
    ):
        raise SchemaError("generation and decision calls must have distinct IDs")
    started = datetime.fromisoformat(run.started_at.replace("Z", "+00:00"))
    totals = {}
    unknown = _validate_generation_subtotal(triage, live, run.arm, cost)
    for call in calls:
        request, response, span = call.request, call.response, call.stage_span
        if (
            request.run_id != run.run_id
            or request.service.value != binding["service"]
            or request.requested_model != binding["model"]
        ):
            raise SchemaError("decision request does not match its configured run and model")
        requested = datetime.fromisoformat(request.requested_at.replace("Z", "+00:00"))
        if requested != started + timedelta(milliseconds=span.start_offset_ms):
            raise SchemaError("decision request does not start at its linked stage")
        if response is not None:
            if response.usage is not None and response.usage.output_tokens not in (None, 0):
                raise SchemaError("Google Decisions output token usage must be zero when reported")
            received = datetime.fromisoformat(response.received_at.replace("Z", "+00:00"))
            duration = response.simulated_latency_ms or response.actual_latency_ms or 0
            if duration != span.duration_ms or received != requested + timedelta(
                milliseconds=duration
            ):
                raise SchemaError("decision response timing does not match its stage")
        if (call.failure is not None or (failure and failure.stage_id == span.stage_id)) and (
            call.failure != failure
            and not _matches_routed_failure(call, failure, run.arm, spans, triage)
        ):
            raise SchemaError("decision failure does not match the recorded run failure")
        amount, is_unknown = prices.cost_for(response.usage if response else None)
        if Decimal(call.cost_usd) != amount or call.unknown_charge != is_unknown:
            raise SchemaError("decision cost does not match its usage and pinned rate card")
        totals[request.service.value] = totals.get(request.service.value, Decimal(0)) + amount
        unknown += int(is_unknown)
    if {
        service: Decimal(amount) for service, amount in cost.decision_model_costs.items()
    } != totals:
        raise SchemaError("decision service subtotals do not match their calls")
    return unknown
