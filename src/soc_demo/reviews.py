"""Shared review and approval relationship contracts."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import ArtifactRef
from .errors import ContractError


class ReviewError(ContractError):
    """Raised when a review relationship is invalid."""


@dataclass(frozen=True, slots=True)
class ReviewBinding:
    """Associates a review request with proposals and SOP requirements."""

    request_id: str
    proposal_ids: tuple[str, ...] = ()
    requirement_refs: tuple[ArtifactRef, ...] = ()
    chain_id: str | None = None
    sequence_index: int | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.request_id, "request_id")
        for proposal_id in self.proposal_ids:
            _require_identifier(proposal_id, "proposal ID")
        if len(set(self.proposal_ids)) != len(self.proposal_ids):
            raise ReviewError("proposal_ids must not contain duplicates")
        for requirement_ref in self.requirement_refs:
            if not isinstance(requirement_ref, ArtifactRef):
                raise ReviewError("requirement_refs must contain ArtifactRef values")
        if len(set(self.requirement_refs)) != len(self.requirement_refs):
            raise ReviewError("requirement_refs must not contain duplicates")
        if self.chain_id is not None:
            _require_identifier(self.chain_id, "chain_id")
        if self.sequence_index is not None:
            _require_nonnegative_integer(self.sequence_index, "sequence_index")
        if (self.chain_id is None) != (self.sequence_index is None):
            raise ReviewError("chain_id and sequence_index must be supplied together")


@dataclass(frozen=True, slots=True)
class ReviewChain:
    """Defines an ordered analyst review escalation chain."""

    chain_id: str
    request_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_identifier(self.chain_id, "chain_id")
        if not self.request_ids:
            raise ReviewError("request_ids must not be empty")
        for request_id in self.request_ids:
            _require_identifier(request_id, "request ID")
        if len(set(self.request_ids)) != len(self.request_ids):
            raise ReviewError("request_ids must not contain duplicates")


def _require_identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ReviewError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise ReviewError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ReviewError(f"{name} must be a non-negative integer")
