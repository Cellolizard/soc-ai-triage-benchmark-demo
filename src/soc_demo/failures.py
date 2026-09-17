"""Describe failed stages without storing provider error payloads."""

from dataclasses import dataclass

from .errors import WorkflowError


@dataclass(frozen=True, slots=True)
class RunFailure:
    """Identify a failed stage and whether its duration is known."""

    stage_id: str
    code: str
    exception_type: str
    duration_known: bool = True

    def __post_init__(self) -> None:
        for name in ("stage_id", "code", "exception_type"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or any(c.isspace() for c in value):
                raise WorkflowError(f"{name} must be a non-empty identifier")
        if not isinstance(self.duration_known, bool):
            raise WorkflowError("duration_known must be a boolean")
