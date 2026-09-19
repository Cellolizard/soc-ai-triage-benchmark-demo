"""Describe provider requirements for the experiment arms."""

from .domain import ExperimentArm


LLM_ARMS = frozenset({
    ExperimentArm.LLM_ONLY,
    ExperimentArm.API_LLM,
    ExperimentArm.API_LLM_TYPESAFE,
})
TYPESAFE_ARMS = frozenset({ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE})
