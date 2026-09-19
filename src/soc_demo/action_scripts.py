"""Define immutable, exact-target scripts for simulated actions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .domain import ActionAttemptStatus
from .errors import WorkflowError


class EffectState(str, Enum):
    """Describe the simulated state of an external action effect."""

    NOT_APPLIED = "not_applied"
    APPLIED = "applied"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ActionSimulationScript:
    """Define one versioned, exact-target action outcome for the simulator."""

    script_id: str
    version: str
    action_name: str
    target: str
    timeout_ms: int
    status: ActionAttemptStatus
    modeled_latency_ms: int
    effect_state: EffectState
    result: Mapping[str, Any] = field(default_factory=dict)
    error_code: str | None = None

    def __post_init__(self) -> None:
        for name in ("script_id", "version", "action_name", "target"):
            _identifier(getattr(self, name), name)
        _duration(self.timeout_ms, "timeout_ms")
        if self.status not in {ActionAttemptStatus.EXECUTED, ActionAttemptStatus.FAILED}:
            raise WorkflowError("script status must be EXECUTED or FAILED")
        _duration(self.modeled_latency_ms, "modeled_latency_ms")
        if not isinstance(self.effect_state, EffectState):
            raise WorkflowError("effect_state must be an EffectState value")
        if not isinstance(self.result, Mapping) or any(
            not isinstance(key, str) for key in self.result
        ):
            raise WorkflowError("result must be a JSON object with string keys")
        copied = deepcopy(dict(self.result))
        try:
            json.dumps(copied, ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise WorkflowError("result must contain only JSON-compatible values") from error
        object.__setattr__(self, "result", copied)
        if self.error_code is not None:
            _identifier(self.error_code, "error_code")

    def simulate(self, invocation):
        """Return the configured outcome only for its exact action and target."""
        from .actions import ActionExecutionError, ActionInvocation, SimulatedActionResult

        if not isinstance(invocation, ActionInvocation):
            raise ActionExecutionError("invocation must be an ActionInvocation value")
        if (
            invocation.proposal.action_name != self.action_name
            or invocation.proposal.target != self.target
        ):
            raise ActionExecutionError("action invocation does not match the simulation script")
        return SimulatedActionResult(
            self.status,
            self.modeled_latency_ms,
            self.effect_state,
            self.result,
            self.error_code,
        )


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty identifier")


def _duration(value: object, name: str) -> None:
    if type(value) is not int or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
