"""Validate explicit pairings of saved terminal runs without executing them."""

from __future__ import annotations

import json
from typing import Any

from .arm_capabilities import GOOGLE_DECISION_ARMS, LLM_ARMS, TYPESAFE_ARMS
from .comparison_records import ComparisonError, ComparisonPair
from .domain import ExperimentArm, ModelReference, SchemaError
from .run_records import RunSnapshot


_SHARED_SPEC_FIELDS = (
    "scenario_ref", "sop_bundle_ref", "workflow_version", "policy_version",
    "cache_latency_ms", "cache_seed", "analyst_cost_model",
)
_SHARED_CONFIGURATION_FIELDS = ("seed", "mode", "cache_mode", "settings")
_CONFIGURATION_FIELDS = (
    "arm", "mode", "cache_mode", "decision_access", "llm_model", "typesafe_model",
    "typesafe_placements", "settings",
)
_SCENARIO_CONFIGURATION_SETTINGS = ("approval_simulation_plan_ref",)
_ARM_CONFIGURATION_SETTINGS = ("decision_routing", "decision_model", "decision_placements")
_LIVE_PROVIDER_SHARED_SETTINGS = {
    "provider_call_budget",
    "llm_rate_card_usd_per_1k",
    "typesafe_rate_card_usd_per_1k",
    "gemini",
    "typesafe",
    "gemini_decision",
    "gemini_decision_rate_card_usd_per_1k",
}
_MISSING = object()


def validate_pairs(
    pairs: tuple[tuple[ComparisonPair, tuple[RunSnapshot, ...]], ...],
    baseline_arm: ExperimentArm,
    *,
    profile_setting_overrides: tuple[str, ...] = (),
) -> None:
    """Require compatible controls and stable treatments for every selected run.

    Scenario inputs and seeds may vary between pairs. Requested model references
    must agree throughout the corpus, including runs that failed before inference.

    Args:
        pairs: Explicit pair descriptors and their loaded snapshots.
        baseline_arm: Architecture present in every pair.
        profile_setting_overrides: Manifest-declared setting names excluded from
            cross-profile treatment equality checks.

    Raises:
        ComparisonError: If pair membership or shared controls are inconsistent.
    """
    if not pairs:
        raise ComparisonError("pairs must not be empty")
    if not isinstance(baseline_arm, ExperimentArm):
        raise ComparisonError("baseline_arm must be an ExperimentArm value")
    if (
        not isinstance(profile_setting_overrides, tuple)
        or any(not isinstance(name, str) or not name.strip()
               for name in profile_setting_overrides)
        or len(set(profile_setting_overrides)) != len(profile_setting_overrides)
    ):
        raise ComparisonError("profile_setting_overrides must contain unique setting names")

    pair_ids: set[str] = set()
    run_ids: set[str] = set()
    expected_arms: set[ExperimentArm] | None = None
    configurations: dict[ExperimentArm, dict[str, Any]] = {}
    policy_latencies: dict[ExperimentArm, Any] = {}
    models: dict[str, Any] = {}
    decision_models: dict[str, Any] = {}
    live_provider_settings: dict[str, dict[str, Any]] = {}
    for pair, snapshots in pairs:
        if pair.pair_id in pair_ids:
            raise ComparisonError("pair_id must be unique across pairs")
        pair_ids.add(pair.pair_id)
        documents = tuple(snapshot.to_dict() for snapshot in snapshots)
        loaded_ids = tuple(document["experiment_input"]["spec"]["run_id"]
                           for document in documents)
        if loaded_ids != pair.run_ids:
            raise ComparisonError("run_ids must match loaded snapshots exactly in order")
        if run_ids.intersection(loaded_ids):
            raise ComparisonError("run_ids must not be reused across pairs")
        run_ids.update(loaded_ids)
        arms = tuple(ExperimentArm(document["experiment_input"]["spec"]["configuration"]["arm"])
                     for document in documents)
        arm_set = set(arms)
        if len(arm_set) < 2:
            raise ComparisonError("arm must include at least two distinct arms per pair")
        if len(arm_set) != len(arms):
            raise ComparisonError("arm must occur exactly once per pair")
        if baseline_arm not in arm_set:
            raise ComparisonError("baseline_arm must be present in every pair")
        if expected_arms is not None and arm_set != expected_arms:
            raise ComparisonError("arm set must be identical across pairs")
        expected_arms = arm_set
        _validate_decision_routes(dict(zip(arms, documents)))

        controls: dict[str, Any] | None = None
        action_policy: Any = _MISSING
        for arm, document in zip(arms, documents):
            action_result = document["action_result"]
            if action_result is not None:
                current_action_policy = action_result.get("role_approval_policy")
                if action_policy is not _MISSING and not _same_json(
                    current_action_policy, action_policy,
                ):
                    raise ComparisonError(
                        "action_result.role_approval_policy must match within each pair"
                    )
                action_policy = current_action_policy
            inputs = document["experiment_input"]
            spec = inputs["spec"]
            configuration = spec["configuration"]
            _validate_decision_binding(configuration, arm, decision_models)
            _validate_live_provider_settings(
                configuration, arm, live_provider_settings,
            )
            current_controls = {
                f"spec.{name}": _required(spec, name, f"spec.{name}")
                for name in _SHARED_SPEC_FIELDS
            }
            for name in _SHARED_CONFIGURATION_FIELDS:
                value = _required(configuration, name, f"configuration.{name}")
                if name == "settings" and isinstance(value, dict):
                    value = _shared_settings(value)
                current_controls[f"configuration.{name}"] = value
            current_controls.update({
                "spec.review_timing": spec.get("review_timing", []),
                "experiment_input.scenario": inputs["scenario"],
                "experiment_input.sop_bundle": inputs["sop_bundle"],
                "experiment_input.decision_contract": inputs.get("decision_contract"),
                "triage_result.analyst_version": document["triage_result"]["analyst_version"],
                "investigation_config": _shared_investigation_configuration(document),
                "investigation_version": _shared_investigation_version(document),
            })
            if controls is not None:
                for label, value in current_controls.items():
                    if not _same_json(value, controls[label]):
                        raise ComparisonError(f"{label} must match within each pair")
            controls = current_controls

            for name, required_arms in (("llm_model", LLM_ARMS),
                                        ("typesafe_model", TYPESAFE_ARMS)):
                model = _required(configuration, name, f"configuration.{name}")
                if arm in required_arms and model is None:
                    raise ComparisonError(f"configuration.{name} is required for this arm")
                if arm not in required_arms and model is not None:
                    raise ComparisonError(f"configuration.{name} must be None for this arm")
                if model is not None:
                    try:
                        ModelReference(**model)
                    except (TypeError, SchemaError):
                        raise ComparisonError(
                            f"configuration.{name} must be a valid ModelReference"
                        ) from None
                    if name in models and not _same_json(model, models[name]):
                        raise ComparisonError(
                            f"configuration.{name} must match across selected runs"
                        )
                    models[name] = model

            treatment = _arm_treatment(configuration, profile_setting_overrides)
            if arm in configurations:
                previous = configurations[arm]
                for name in _CONFIGURATION_FIELDS:
                    if not _same_json(treatment.get(name, _MISSING), previous.get(name, _MISSING)):
                        raise ComparisonError(f"configuration.{name} must remain equal per arm")
                if not _same_json(treatment, previous):
                    raise ComparisonError("configuration must remain equal per arm")
            configurations[arm] = treatment
            if arm is ExperimentArm.API_ONLY:
                latency = spec.get("policy_latency_ms", _MISSING)
                if arm in policy_latencies and not _same_json(latency, policy_latencies[arm]):
                    raise ComparisonError("spec.policy_latency_ms must remain equal per arm")
                policy_latencies[arm] = latency


def _required(record: dict[str, Any], name: str, label: str) -> Any:
    if name not in record:
        raise ComparisonError(f"{label} is required")
    return record[name]


def _arm_treatment(
    configuration: dict[str, Any],
    profile_setting_overrides: tuple[str, ...],
) -> dict[str, Any]:
    """Return arm controls without references pinned to individual scenarios."""
    treatment = {name: value for name, value in configuration.items()
                 if name not in {"configuration_id", "seed"}}
    settings = treatment.get("settings")
    if isinstance(settings, dict):
        arm_settings = _arm_settings(
            settings, ExperimentArm(configuration["arm"]),
        )
        for name in profile_setting_overrides:
            arm_settings.pop(name, None)
        treatment["settings"] = arm_settings
    return treatment


def _shared_settings(settings: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        name: value for name, value in settings.items()
        if name not in _ARM_CONFIGURATION_SETTINGS
    }
    live_provider = normalized.get("live_provider")
    if isinstance(live_provider, dict):
        normalized["live_provider"] = {
            name: value for name, value in live_provider.items()
            if name not in _LIVE_PROVIDER_SHARED_SETTINGS
        }
    return normalized


def _arm_settings(settings: dict[str, Any], arm: ExperimentArm) -> dict[str, Any]:
    normalized = {
        name: value for name, value in settings.items()
        if name not in _SCENARIO_CONFIGURATION_SETTINGS
    }
    live_provider = normalized.get("live_provider")
    if isinstance(live_provider, dict):
        live_provider = dict(live_provider)
        live_provider.pop("provider_call_budget", None)
        if arm not in LLM_ARMS:
            live_provider.pop("gemini", None)
            live_provider.pop("llm_rate_card_usd_per_1k", None)
        if arm not in TYPESAFE_ARMS:
            live_provider.pop("typesafe", None)
            live_provider.pop("typesafe_rate_card_usd_per_1k", None)
        if arm not in GOOGLE_DECISION_ARMS:
            live_provider.pop("gemini_decision", None)
            live_provider.pop("gemini_decision_rate_card_usd_per_1k", None)
        normalized["live_provider"] = live_provider
    return normalized


def _validate_live_provider_settings(
    configuration: dict[str, Any],
    arm: ExperimentArm,
    recorded: dict[str, dict[str, Any]],
) -> None:
    settings = configuration.get("settings", {})
    live_provider = settings.get("live_provider", {}) if isinstance(settings, dict) else {}
    if not isinstance(live_provider, dict):
        live_provider = {}
    for provider, arms, client_key, rate_key in (
        ("LLM", LLM_ARMS, "gemini", "llm_rate_card_usd_per_1k"),
        ("TypeSafe", TYPESAFE_ARMS, "typesafe", "typesafe_rate_card_usd_per_1k"),
        ("Gemini Decision", GOOGLE_DECISION_ARMS, "gemini_decision",
         "gemini_decision_rate_card_usd_per_1k"),
    ):
        if arm not in arms:
            continue
        controls = {
            "client": live_provider.get(client_key),
            "rate_card": live_provider.get(rate_key),
        }
        previous = recorded.get(provider)
        if previous is not None and not _same_json(controls, previous):
            raise ComparisonError(f"live {provider} settings must match across selected runs")
        recorded[provider] = controls


def _validate_decision_binding(configuration, arm, recorded):
    """Keep requested Google bindings stable, including runs without responses."""
    if arm not in GOOGLE_DECISION_ARMS:
        return
    settings = configuration.get("settings", {})
    binding = settings.get("decision_model")
    if (
        not isinstance(binding, dict)
        or set(binding) != {"provider", "service", "model", "api_revision"}
        or binding.get("provider") != "google"
        or binding.get("service") != "google_decisions"
        or any(not isinstance(value, str) or not value.strip() for value in binding.values())
        or settings.get("decision_placements") != ["routing"]
    ):
        raise ComparisonError("Google Decision arm requires a valid decision_model binding and placement")
    previous = recorded.get(binding["service"])
    if previous is not None and not _same_json(binding, previous):
        raise ComparisonError("decision_model binding must match across selected Google runs")
    recorded[binding["service"]] = binding
    client = settings.get("live_provider", {}).get("gemini_decision")
    if client is not None and (
        not isinstance(client, dict)
        or any(client.get(key) != value for key, value in binding.items())
    ):
        raise ComparisonError("live Gemini Decision client must match its requested binding")


def _validate_decision_routes(documents):
    """Require matching Jev and Google treatments to retain the same task plan."""
    for jev, google in (
        (ExperimentArm.API_TYPESAFE, ExperimentArm.API_GEMINI_DECISION),
        (ExperimentArm.API_LLM_TYPESAFE, ExperimentArm.API_LLM_GEMINI_DECISION),
    ):
        if jev not in documents or google not in documents:
            continue
        plans = []
        for arm in (jev, google):
            executors = {"typesafe": "decision_model"} if arm is jev else {}
            settings = documents[arm]["experiment_input"]["spec"]["configuration"]["settings"]
            plan = settings.get("decision_routing")
            if not isinstance(plan, dict) or not isinstance(plan.get("routes"), list):
                raise ComparisonError("paired decision models require decision_routing plans")
            routes = []
            for route in plan["routes"]:
                if not isinstance(route, dict) or not isinstance(route.get("comparison_executors"), list):
                    raise ComparisonError("paired decision_routing contains an invalid route")
                routes.append({
                    **route,
                    "primary_executor": executors.get(
                        route.get("primary_executor"), route.get("primary_executor"),
                    ),
                    "comparison_executors": [
                        executors.get(executor, executor)
                        for executor in route["comparison_executors"]
                    ],
                })
            plans.append({**plan, "routes": routes})
        if not _same_json(*plans):
            raise ComparisonError("paired Jev and Google decision_routing must match")


def _shared_investigation_configuration(document: dict[str, Any]) -> dict[str, Any] | None:
    """Return human-task controls that must remain equal across experiment arms."""
    configuration = document.get("investigation_config")
    if configuration is None:
        return None
    if (
        not configuration["scripts"]
        and not configuration["max_human_tasks"]
        and not configuration["max_task_timeout_ms"]
    ):
        return None
    return {
        name: configuration[name]
        for name in (
            "configuration_id", "version", "max_human_tasks", "max_task_timeout_ms", "scripts",
        )
    }


def _shared_investigation_version(document: dict[str, Any]) -> str | None:
    """Return the runner version only when the pair shares human-task work."""
    if _shared_investigation_configuration(document) is None:
        return None
    investigation = document["triage_result"].get("investigation")
    return None if investigation is None else investigation.get("version")


def _same_json(left: Any, right: Any) -> bool:
    if left is _MISSING or right is _MISSING:
        return left is right
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )
