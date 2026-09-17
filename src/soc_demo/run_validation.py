"""Reconcile saved metrics with their source run records."""

from dataclasses import fields
from typing import Any

from .actions import ActionExecutionResult, AuditEvent
from .decision_contracts import DecisionContract, DecisionQuestion
from .domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionProposal,
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    CacheMode,
    DecisionRecord,
    EnrichmentAttempt,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    ExperimentRun,
    Judgment,
    ReviewOutcome,
    ReviewRequest,
    ReviewResolution,
    RunMode,
    SchemaError,
)
from .experiment import ExperimentInput, TriageResult
from .failures import RunFailure
from .metric_records import CostBreakdown, RunMetrics, RunTrace
from .metrics import calculate_run_metrics
from .scenarios import load_scenario, validate_scenario_ref
from .trace import StageSpan


def validate_snapshot_metrics(document: dict[str, Any], metrics: RunMetrics) -> None:
    """Reject missing source records or metrics that disagree with them."""
    inputs = document["experiment_input"]
    triage = document["triage_result"]
    action = document["action_result"]
    _require_fields(ExperimentInput, inputs)
    _require_fields(TriageResult, triage)
    if action is not None:
        _require_fields(ActionExecutionResult, action)
    run = _record(ExperimentRun, (action or triage)["experiment_run"])
    scenario = load_scenario(inputs["scenario"])
    validate_scenario_ref(scenario, run.scenario_ref)
    failure = _record(RunFailure, triage["failure"]) if triage["failure"] is not None else None
    if inputs.get("decision_contract") is not None:
        contract = _record(DecisionContract, inputs["decision_contract"])
        for decision in run.decisions:
            contract.validate(
                decision, scenario.case, run.enrichment_attempts, run.action_proposals
            )
    if (triage["status"] == "failed") != (failure is not None):
        raise SchemaError("failed triage requires a failure record")
    spans = _records(StageSpan, triage["stage_spans"])
    if action is not None:
        spans += _records(StageSpan, action["stage_spans"])
    trace = RunTrace(
        experiment_run=run,
        stage_spans=spans,
        cost=_record(CostBreakdown, triage["cost"]),
        audit_events=_records(AuditEvent, action["audit_events"]) if action is not None else (),
        scenario_family=scenario.family.value,
        severity=scenario.severity.value,
        failure=failure,
    )
    if metrics != calculate_run_metrics(trace):
        raise SchemaError("snapshot metrics do not match the source records")
    if any(span.end_offset_ms > metrics.total_latency_ms for span in spans):
        raise SchemaError("snapshot stage extends beyond the recorded run")


def _record(record_type, value):
    _require_fields(record_type, value)
    converted = dict(value)
    for name, converter in _CONVERTERS.get(record_type, {}).items():
        converted[name] = converter(value[name])
    return record_type(**converted)


def _require_fields(record_type, value):
    expected = {field.name for field in fields(record_type) if field.init}
    optional = {"decision_contract"} if record_type is ExperimentInput else set()
    if (
        not isinstance(value, dict)
        or set(value) - expected
        or (expected - set(value)) - optional
    ):
        raise SchemaError("saved record fields do not match the snapshot schema")


def _tuple(value):
    if not isinstance(value, list):
        raise SchemaError("saved record sequences must be JSON arrays")
    return tuple(value)


def _records(record_type, values):
    return tuple(_record(record_type, value) for value in _tuple(values))


_CONVERTERS = {
    DecisionContract: {"questions": lambda value: _records(DecisionQuestion, value)},
    ExperimentRun: {
        "scenario_ref": lambda value: _record(ArtifactRef, value),
        "sop_bundle_ref": lambda value: _record(ArtifactRef, value),
        "configuration_ref": lambda value: _record(ArtifactRef, value),
        "arm": ExperimentArm,
        "mode": RunMode,
        "cache_mode": CacheMode,
        "decisions": lambda value: _records(DecisionRecord, value),
        "enrichment_attempts": lambda value: _records(EnrichmentAttempt, value),
        "action_proposals": lambda value: _records(ActionProposal, value),
        "action_attempts": lambda value: _records(ActionAttempt, value),
        "review_requests": lambda value: _records(ReviewRequest, value),
    },
    DecisionRecord: {
        "judgments": lambda value: _records(Judgment, value),
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "proposed_action_ids": _tuple,
    },
    Judgment: {"evidence_refs": lambda value: _records(EvidenceRef, value)},
    EnrichmentAttempt: {"evidence_status": EvidenceStatus},
    ActionProposal: {
        "risk": ActionRisk,
        "evidence_refs": lambda value: _records(EvidenceRef, value),
    },
    ActionAttempt: {"status": ActionAttemptStatus},
    ReviewRequest: {
        "analyst_tier": AnalystTier,
        "permitted_responses": _tuple,
        "evidence_refs": lambda value: _records(EvidenceRef, value),
        "resolution": lambda value: _record(ReviewResolution, value) if value is not None else None,
    },
    ReviewResolution: {"outcome": ReviewOutcome},
    StageSpan: {"record_ids": _tuple},
    AuditEvent: {"related_record_ids": _tuple},
}
