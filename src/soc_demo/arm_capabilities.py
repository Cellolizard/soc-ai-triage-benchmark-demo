"""Describe provider requirements for the experiment arms."""

from .domain import ExperimentArm
from .errors import WorkflowError


LEGACY_ARMS = (
    ExperimentArm.API_ONLY,
    ExperimentArm.LLM_ONLY,
    ExperimentArm.API_LLM,
    ExperimentArm.API_LLM_TYPESAFE,
    ExperimentArm.API_TYPESAFE,
)
LLM_ARMS = frozenset({
    ExperimentArm.LLM_ONLY,
    ExperimentArm.API_LLM,
    ExperimentArm.API_LLM_TYPESAFE,
    ExperimentArm.API_LLM_GEMINI_DECISION,
})
TYPESAFE_ARMS = frozenset({ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE})
GOOGLE_DECISION_ARMS = frozenset({
    ExperimentArm.API_GEMINI_DECISION,
    ExperimentArm.API_LLM_GEMINI_DECISION,
})
DECISION_MODEL_ARMS = TYPESAFE_ARMS | GOOGLE_DECISION_ARMS


def service_for_arm(arm: ExperimentArm) -> str | None:
    """Return the typed decision service used by an experiment arm."""
    if not isinstance(arm, ExperimentArm):
        raise WorkflowError("arm must be an ExperimentArm value")
    if arm in TYPESAFE_ARMS:
        return "typesafe_systemone"
    if arm in GOOGLE_DECISION_ARMS:
        return "google_decisions"
    return None
