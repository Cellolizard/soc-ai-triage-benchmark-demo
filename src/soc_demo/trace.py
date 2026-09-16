"""Shared execution-trace contracts."""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ContractError


@dataclass(frozen=True, slots=True)
class StageSpan:
    """Records one deterministic logical stage interval."""

    stage_id: str
    kind: str
    start_offset_ms: int
    duration_ms: int
    record_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.stage_id, "stage_id")
        _require_identifier(self.kind, "kind")
        _require_nonnegative_integer(self.start_offset_ms, "start_offset_ms")
        _require_nonnegative_integer(self.duration_ms, "duration_ms")
        for record_id in self.record_ids:
            _require_identifier(record_id, "record ID")
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ContractError("record_ids must not contain duplicates")

    @property
    def end_offset_ms(self) -> int:
        """Return the logical end offset for this stage."""
        return self.start_offset_ms + self.duration_ms


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ContractError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ContractError(f"{name} must be a non-negative integer")
