"""Validate explicit pairings of saved terminal runs without executing them."""

from __future__ import annotations

import json
from typing import Any

from .comparison_records import ComparisonError, ComparisonPair
from .domain import ExperimentArm, ModelReference, SchemaError
from .run_records import RunSnapshot


_LLM_ARMS = {ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE}
_TYPESAFE_ARMS = {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}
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
_ARM_CONFIGURATION_SETTINGS = ("decision_routing",)
_MISSING = object()


def validate_pairs(
    pairs: tuple[tuple[ComparisonPair, tuple[RunSnapshot, ...]], ...],
    baseline_arm: ExperimentArm,
) -> None:
    """Require compatible controls and stable treatments for every selected run.

    Scenario inputs and seeds may vary between pairs. Requested model references
    must agree throughout the corpus, including runs that failed before inference.
    """
    if not pairs:
        raise ComparisonError("pairs must not be empty")
    if not isinstance(baseline_arm, ExperimentArm):
        raise ComparisonError("baseline_arm must be an ExperimentArm value")

    pair_ids: set[str] = set()
    run_ids: set[str] = set()
    expected_arms: set[ExperimentArm] | None = None
    configurations: dict[ExperimentArm, dict[str, Any]] = {}
    policy_latencies: dict[ExperimentArm, Any] = {}
    models: dict[str, Any] = {}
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
            current_controls = {
                f"spec.{name}": _required(spec, name, f"spec.{name}")
                for name in _SHARED_SPEC_FIELDS
            }
            for name in _SHARED_CONFIGURATION_FIELDS:
                value = _required(configuration, name, f"configuration.{name}")
                if name == "settings" and isinstance(value, dict):
                    value = {
                        key: item for key, item in value.items()
                        if key not in _ARM_CONFIGURATION_SETTINGS
                    }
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

            for name, required_arms in (("llm_model", _LLM_ARMS),
                                        ("typesafe_model", _TYPESAFE_ARMS)):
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

            treatment = _arm_treatment(configuration)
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


def _arm_treatment(configuration: dict[str, Any]) -> dict[str, Any]:
    """Return arm controls without references pinned to individual scenarios."""
    treatment = {name: value for name, value in configuration.items()
                 if name not in {"configuration_id", "seed"}}
    settings = treatment.get("settings")
    if isinstance(settings, dict):
        treatment["settings"] = {
            name: value for name, value in settings.items()
            if name not in _SCENARIO_CONFIGURATION_SETTINGS
        }
    return treatment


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
