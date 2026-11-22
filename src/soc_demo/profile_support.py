"""Parse configuration shared by scenario-family experiment profiles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .arm_capabilities import GOOGLE_DECISION_ARMS, LLM_ARMS, TYPESAFE_ARMS
from .domain import (
    AnalystTier,
    CacheMode,
    DecisionAccessPolicy,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    TypeSafePlacement,
)
from .errors import WorkflowError
from .experiment import AnalystCostModel, AnalystRate, ReviewStep, ScriptedResolution


def build_run_configuration(
    arm: ExperimentArm,
    profile_id: str,
    seed: int,
    settings: Mapping[str, Any],
) -> RunConfiguration:
    """Build one arm configuration with the profile's shared access policy."""
    if arm in GOOGLE_DECISION_ARMS:
        raise WorkflowError("Google Decision arms require live factory derivation")
    llm_only = arm is ExperimentArm.LLM_ONLY
    placements = (
        (TypeSafePlacement.ROUTING,)
        if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}
        else ()
    )
    return RunConfiguration(
        configuration_id=f"{profile_id}-{arm.value}",
        arm=arm,
        mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD,
        seed=seed,
        decision_access=DecisionAccessPolicy(
            initial_context=(
                InitialContext.ALERT_AND_CASE
                if llm_only else InitialContext.STRUCTURED_ENRICHMENT
            ),
            enrichment_access=(
                EnrichmentAccess.MCP_TOOLS if llm_only else EnrichmentAccess.PRECOMPUTED
            ),
            mcp_tools_enabled=llm_only,
        ),
        llm_model=(
            ModelReference("google", "gemini-scripted")
            if arm in LLM_ARMS else None
        ),
        typesafe_model=(
            ModelReference("typesafe", "jev-scripted")
            if arm in TYPESAFE_ARMS else None
        ),
        typesafe_placements=placements,
        settings=settings,
    )


def analyst_cost_model(value: object, version: str) -> AnalystCostModel:
    """Parse loaded labor rates for every analyst tier."""
    rates = []
    for record in records(value, "analyst_rates"):
        if set(record) != {"tier", "annual_loaded_cost_usd", "annual_workable_hours"}:
            raise WorkflowError("analyst rate fields are invalid")
        try:
            tier = AnalystTier(record["tier"])
            rates.append(AnalystRate(
                tier, record["annual_loaded_cost_usd"], record["annual_workable_hours"],
            ))
        except (TypeError, ValueError) as error:
            raise WorkflowError("analyst rate entry is invalid") from error
    return AnalystCostModel(tuple(rates), version=version)


def review_timing(value: object) -> tuple[ReviewStep, ...]:
    """Parse simulated queue and active handling times for every analyst tier."""
    steps = []
    for record in records(value, "review_timing"):
        if set(record) != {"tier", "queue_delay_ms", "active_handling_time_ms"}:
            raise WorkflowError("review timing fields are invalid")
        try:
            steps.append(ReviewStep(
                AnalystTier(record["tier"]),
                nonnegative_integer(record["queue_delay_ms"], "queue_delay_ms"),
                nonnegative_integer(
                    record["active_handling_time_ms"], "active_handling_time_ms",
                ),
            ))
        except ValueError as error:
            raise WorkflowError("review timing entry is invalid") from error
    if {item.tier for item in steps} != set(AnalystTier) or len(steps) != len(AnalystTier):
        raise WorkflowError("review_timing must define every analyst tier exactly once")
    return tuple(steps)


def analyst_responses(
    value: object,
    scenario_ids: set[str],
) -> dict[str, dict[str, ScriptedResolution]]:
    """Parse explicit analyst responses for each profile scenario."""
    if not isinstance(value, Mapping) or set(value) != scenario_ids:
        raise WorkflowError("analyst_responses must define exactly the profile scenarios")
    parsed = {}
    for scenario_id, script in value.items():
        if not isinstance(script, Mapping):
            raise WorkflowError("each analyst response script must be an object")
        parsed_script = {}
        for request_id, response in script.items():
            if not isinstance(response, Mapping) or set(response) != {"outcome", "response"}:
                raise WorkflowError("analyst response fields are invalid")
            try:
                parsed_script[request_id] = ScriptedResolution(
                    ReviewOutcome(response["outcome"]), response["response"],
                )
            except (TypeError, ValueError) as error:
                raise WorkflowError("analyst response is invalid") from error
        parsed[scenario_id] = parsed_script
    return parsed


def provider_calls(value: object) -> dict[str, Any]:
    """Parse modeled provider latency, token use, and rate assumptions."""
    fields = {
        "model_latency_ms", "model_input_tokens", "model_output_tokens",
        "model_input_cost_per_1k_usd", "model_output_cost_per_1k_usd",
        "typesafe_latency_ms", "typesafe_input_tokens", "typesafe_output_tokens",
        "typesafe_input_cost_per_1k_usd", "typesafe_output_cost_per_1k_usd",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise WorkflowError("provider_calls fields are invalid")
    result = dict(value)
    for key in (
        "model_latency_ms", "model_input_tokens", "model_output_tokens",
        "typesafe_latency_ms", "typesafe_input_tokens", "typesafe_output_tokens",
    ):
        result[key] = nonnegative_integer(result[key], key)
    for key in (
        "model_input_cost_per_1k_usd", "model_output_cost_per_1k_usd",
        "typesafe_input_cost_per_1k_usd", "typesafe_output_cost_per_1k_usd",
    ):
        if not isinstance(result[key], (str, int, float)) or isinstance(result[key], bool):
            raise WorkflowError(f"{key} must be a decimal value")
    return result


def records(value: object, name: str) -> tuple[Mapping[str, Any], ...]:
    """Require a list of object records and return it as an immutable tuple."""
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise WorkflowError(f"{name} must be a list of objects")
    return tuple(value)


def fingerprint(value: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 fingerprint for a JSON profile mapping."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys while parsing profile JSON objects."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("profile JSON must not contain duplicate keys")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    """Reject nonstandard numeric constants in profile JSON."""
    raise ValueError(f"profile JSON contains invalid value: {value}")


def identifier(value: object, name: str) -> str:
    """Validate a nonempty profile identifier without whitespace."""
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty identifier")
    return value


def nonnegative_integer(value: object, name: str) -> int:
    """Validate a profile value that must be a nonnegative integer."""
    if type(value) is not int or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
    return value


def positive_integer(value: object, name: str) -> int:
    """Validate a profile value that must be a positive integer."""
    result = nonnegative_integer(value, name)
    if result == 0:
        raise WorkflowError(f"{name} must be a positive integer")
    return result
