"""Capture synthetic run inputs, normalized results, and calculated metrics."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from decimal import Decimal
from enum import Enum
from typing import Any

from .actions import ActionExecutionResult
from .experiment import ExperimentInput, TriageResult
from .investigation import InvestigationConfig
from .metrics import calculate_run_metrics, trace_from_action, trace_from_triage
from .models import ModelResponse
from .run_records import RunFormatError, RunSnapshot
from .typesafe import TypeSafeResponse


def capture_run(
    experiment_input: ExperimentInput,
    triage_result: TriageResult,
    action_result: ActionExecutionResult | None = None,
    *,
    investigation_config: InvestigationConfig | None = None,
) -> RunSnapshot:
    """Capture a terminal run without provider clients or raw response bodies.

    Inputs must contain only synthetic data. The snapshot preserves normalized
    model text and structured outputs; it is not a general-purpose secret filter.
    """
    if not isinstance(experiment_input, ExperimentInput):
        raise RunFormatError("experiment_input must be an ExperimentInput value")
    if not isinstance(triage_result, TriageResult):
        raise RunFormatError("triage_result must be a TriageResult value")
    if triage_result.investigation is not None:
        if not isinstance(investigation_config, InvestigationConfig):
            raise RunFormatError("investigation_config is required for investigation snapshots")
        if investigation_config.reference != triage_result.investigation.configuration_ref:
            raise RunFormatError("investigation_config does not match the recorded investigation")
        mcp_enabled = bool(investigation_config.mcp_tool_definitions)
        if not mcp_enabled and (
            triage_result.investigation.mcp_tool_executions
            or any(request.tools for request in triage_result.model_requests)
        ):
            raise RunFormatError(
                "MCP calls require configured MCP tools"
            )
    elif investigation_config is not None:
        raise RunFormatError("investigation_config requires an investigation trace")
    else:
        mcp_enabled = False
    if action_result is not None and not isinstance(action_result, ActionExecutionResult):
        raise RunFormatError("action_result must be an ActionExecutionResult value")
    approval_release = (
        triage_result.approval_simulation.release_decision
        if triage_result.approval_simulation is not None else None
    )
    has_release_rechecks = approval_release is not None and any(
        condition.condition_id.startswith("post_approval_")
        for condition in approval_release.conditions
    )
    has_release_rechecks = has_release_rechecks or any(
        attempt.operation in {
            "configuration_item_release_check",
            "host_state_release_check",
            "export_scope_release_check",
        }
        for attempt in triage_result.experiment_run.enrichment_attempts
    )
    trace = (
        trace_from_triage(triage_result, experiment_input.scenario)
        if action_result is None
        else trace_from_action(triage_result, action_result, experiment_input.scenario)
    )
    triage_document = _serialize(triage_result)
    if triage_result.investigation is not None and not mcp_enabled:
        triage_document["investigation"].pop("turns", None)
        triage_document["investigation"].pop("mcp_tool_executions", None)
    document = {
        "schema_version": (
            6 if has_release_rechecks else 5 if approval_release is not None
            else 4 if triage_result.approval_simulation is not None
            else 3 if mcp_enabled else 2 if investigation_config is not None else 1
        ),
        "experiment_input": _serialize(experiment_input),
        "triage_result": triage_document,
        "action_result": _serialize(action_result),
        "metrics": _serialize(calculate_run_metrics(trace)),
    }
    if investigation_config is not None:
        document["investigation_config"] = _serialize(investigation_config)
    try:
        return RunSnapshot(json.dumps(document, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise RunFormatError("run records must contain finite JSON values") from error


def _serialize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    if is_dataclass(value):
        excluded = (
            {"raw_response"} if isinstance(value, (ModelResponse, TypeSafeResponse)) else set()
        )
        return {
            item.name: _serialize(getattr(value, item.name))
            for item in fields(value) if item.init and item.name not in excluded
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise RunFormatError("run record mappings must use string keys")
        return {key: _serialize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    return value
