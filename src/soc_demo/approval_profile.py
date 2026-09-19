"""Load explicit synthetic approval policies and response schedules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .action_scripts import ActionSimulationScript, EffectState
from .approval_routing import OwnerIdentityBinding
from .approval_simulation import ApprovalResponseScript, ApprovalSimulationPlan
from .approvals import (
    ApprovalPlan,
    ApprovalPrincipal,
    ApprovalRequirement,
    AuthorityScope,
    RoleApprovalPolicy,
    RoleGrant,
)
from .domain import ActionAttemptStatus, ApprovalRole, ReviewOutcome
from .errors import WorkflowError
from .human_tasks import HumanLaborRate, HumanTaskPhase, HumanTaskPhaseKind


def load_approval_simulation_plans(
    path: str | Path,
) -> dict[str, ApprovalSimulationPlan]:
    """Load versioned approval plans keyed by scenario ID.

    Args:
        path: JSON file containing synthetic approval policies and responses.

    Returns:
        A mapping from scenario IDs to validated approval simulation plans.

    Raises:
        WorkflowError: The file does not match the supported schema.
    """
    try:
        document = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load approval simulation plans") from error
    if not isinstance(document, Mapping) or set(document) != {"schema_version", "scenarios"}:
        raise WorkflowError("approval simulation file must contain schema_version and scenarios")
    if type(document["schema_version"]) is not int or document["schema_version"] not in {1, 2}:
        raise WorkflowError("unsupported approval simulation schema version")
    if not isinstance(document["scenarios"], Mapping) or not document["scenarios"]:
        raise WorkflowError("approval simulation scenarios must be a non-empty object")
    try:
        return {
            scenario_id: _scenario_plan(
                scenario_id, value, document["schema_version"],
            )
            for scenario_id, value in document["scenarios"].items()
        }
    except (KeyError, TypeError, ValueError) as error:
        raise WorkflowError("approval simulation scenario is invalid") from error


def _scenario_plan(
    scenario_id: str,
    value: object,
    schema_version: int,
) -> ApprovalSimulationPlan:
    _identifier(scenario_id, "scenario ID")
    scenario_fields = {"policy", "owner_bindings", "responses"}
    if schema_version == 2:
        scenario_fields.add("release_action")
    record = _fields(value, scenario_fields, "scenario")
    policy_data = _fields(
        record["policy"], {"version", "principals", "scopes", "plans"}, "policy",
    )
    policy = RoleApprovalPolicy(
        policy_data["version"],
        tuple(_principal(item) for item in _list(policy_data["principals"], "principals")),
        tuple(_scope(item) for item in _list(policy_data["scopes"], "scopes")),
        tuple(_plan(item) for item in _list(policy_data["plans"], "plans")),
    )
    bindings = tuple(
        OwnerIdentityBinding(
            _text(item.get("source_owner_id"), "source_owner_id"),
            _text(item.get("principal_id"), "principal_id"),
            _text(item.get("record_id"), "record_id"),
        )
        for item in _objects(record["owner_bindings"], "owner_bindings", {
            "source_owner_id", "principal_id", "record_id",
        })
    )
    responses = tuple(_response(item) for item in _objects(
        record["responses"], "responses", {
            "script_id", "version", "requirement_id", "approver_id",
            "request_offset_ms", "timeout_ms", "phases", "labor_rate",
            "decision", "valid_for_ms", "reason",
        },
    ))
    action_script = (
        _action_script(record["release_action"])
        if schema_version == 2 else None
    )
    return ApprovalSimulationPlan(policy, bindings, responses, action_script)


def _action_script(value: object) -> ActionSimulationScript:
    record = _fields(value, {
        "script_id", "version", "action_name", "target", "timeout_ms", "status",
        "modeled_latency_ms", "effect_state", "result", "error_code",
    }, "release action")
    return ActionSimulationScript(
        _text(record.get("script_id"), "script_id"),
        _text(record.get("version"), "version"),
        _text(record.get("action_name"), "action_name"),
        _text(record.get("target"), "target"),
        _integer(record.get("timeout_ms"), "timeout_ms"),
        ActionAttemptStatus(_text(record.get("status"), "status")),
        _integer(record.get("modeled_latency_ms"), "modeled_latency_ms"),
        EffectState(_text(record.get("effect_state"), "effect_state")),
        record.get("result"),
        _optional_text(record.get("error_code"), "error_code"),
    )


def _principal(value: object) -> ApprovalPrincipal:
    record = _fields(value, {"principal_id", "human", "person_id", "grants"}, "principal")
    grants = tuple(
        RoleGrant(ApprovalRole(item["role"]), _text(item.get("scope"), "scope"))
        for item in _objects(record["grants"], "grants", {"role", "scope"})
    )
    return ApprovalPrincipal(
        _text(record.get("principal_id"), "principal_id"),
        _boolean(record.get("human"), "human"),
        _optional_text(record.get("person_id"), "person_id"),
        grants,
    )


def _scope(value: object) -> AuthorityScope:
    record = _fields(value, {"scope_id", "action_targets"}, "authority scope")
    targets = tuple(
        (
            _text(item.get("action_name"), "action_name"),
            _text(item.get("target"), "target"),
        )
        for item in _objects(
            record["action_targets"], "action_targets", {"action_name", "target"},
        )
    )
    return AuthorityScope(_text(record.get("scope_id"), "scope_id"), targets)


def _plan(value: object) -> ApprovalPlan:
    record = _fields(
        value,
        {"proposal_id", "requester_id", "requirements", "independent", "distinct_approvers"},
        "approval plan",
    )
    requirements = []
    for item in _objects(
        record["requirements"], "requirements", {"requirement_id", "authority"},
    ):
        authority = _fields(item.get("authority"), {"role", "scope"}, "authority")
        requirements.append(ApprovalRequirement(
            _text(item.get("requirement_id"), "requirement_id"),
            RoleGrant(
                ApprovalRole(_text(authority.get("role"), "role")),
                _text(authority.get("scope"), "scope"),
            ),
        ))
    return ApprovalPlan(
        _text(record.get("proposal_id"), "proposal_id"),
        _text(record.get("requester_id"), "requester_id"),
        tuple(requirements),
        _boolean(record.get("independent"), "independent"),
        _boolean(record.get("distinct_approvers"), "distinct_approvers"),
    )


def _response(value: Mapping[str, Any]) -> ApprovalResponseScript:
    rate = _fields(
        value["labor_rate"],
        {"role", "annual_loaded_cost_usd", "annual_workable_hours"},
        "labor rate",
    )
    phases = tuple(
        HumanTaskPhase(
            HumanTaskPhaseKind(item["kind"]),
            _integer(item.get("duration_ms"), "duration_ms"),
        )
        for item in _objects(value["phases"], "phases", {"kind", "duration_ms"})
    )
    decision = value["decision"]
    return ApprovalResponseScript(
        _text(value.get("script_id"), "script_id"),
        _text(value.get("version"), "version"),
        _text(value.get("requirement_id"), "requirement_id"),
        _text(value.get("approver_id"), "approver_id"),
        _integer(value.get("request_offset_ms"), "request_offset_ms"),
        _integer(value.get("timeout_ms"), "timeout_ms"),
        phases,
        HumanLaborRate(
            _text(rate.get("role"), "role"),
            _text(rate.get("annual_loaded_cost_usd"), "annual_loaded_cost_usd"),
            _text(rate.get("annual_workable_hours"), "annual_workable_hours"),
        ),
        None if decision is None else ReviewOutcome(_text(decision, "decision")),
        value["valid_for_ms"],
        _optional_text(value["reason"], "reason"),
    )


def _fields(value: object, names: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != names:
        raise WorkflowError(f"{label} fields are invalid")
    return value


def _objects(value: object, name: str, fields: set[str]) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, list):
        raise WorkflowError(f"{name} must be a list")
    return tuple(_fields(item, fields, name) for item in value)


def _list(value: object, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise WorkflowError(f"{name} must be a list")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    return value


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _text(value, name)


def _boolean(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise WorkflowError(f"{name} must be a boolean")
    return value


def _integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
    return value


def _identifier(value: str, name: str) -> None:
    _text(value, name)
    if any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("approval simulation JSON must not contain duplicate keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"approval simulation JSON contains invalid value: {value}")
