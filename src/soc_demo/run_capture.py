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
        if investigation_config.mcp_tool_definitions or any(
            request.tools for request in triage_result.model_requests
        ):
            raise RunFormatError(
                "MCP investigation snapshots require a compatible snapshot schema"
            )
    elif investigation_config is not None:
        raise RunFormatError("investigation_config requires an investigation trace")
    if action_result is not None and not isinstance(action_result, ActionExecutionResult):
        raise RunFormatError("action_result must be an ActionExecutionResult value")
    trace = (
        trace_from_triage(triage_result, experiment_input.scenario)
        if action_result is None
        else trace_from_action(triage_result, action_result, experiment_input.scenario)
    )
    document = {
        "schema_version": 2 if investigation_config is not None else 1,
        "experiment_input": _serialize(experiment_input),
        "triage_result": _serialize(triage_result),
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
