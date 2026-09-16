"""Shared contract exceptions."""

from .domain import SchemaError


class ContractError(SchemaError):
    """Raised when a shared contract is invalid."""


WorkflowError = ContractError
