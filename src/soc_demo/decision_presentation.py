"""Present recorded architecture and decision service identities consistently."""

from decimal import Decimal

from .arm_capabilities import GOOGLE_DECISION_ARMS, LEGACY_ARMS
from .domain import ExperimentArm

ARM_LABELS = {
    ExperimentArm.API_ONLY: "API-only",
    ExperimentArm.LLM_ONLY: "LLM-only",
    ExperimentArm.API_LLM: "API + LLM",
    ExperimentArm.API_TYPESAFE: "API + TypeSafe",
    ExperimentArm.API_LLM_TYPESAFE: "API + LLM + TypeSafe",
    ExperimentArm.API_GEMINI_DECISION: "API + Gemini Decision",
    ExperimentArm.API_LLM_GEMINI_DECISION: "API + LLM + Gemini Decision",
}
ARM_AXIS_LABELS = {
    **ARM_LABELS,
    ExperimentArm.API_LLM_TYPESAFE: "API + LLM\n+ TypeSafe",
    ExperimentArm.API_GEMINI_DECISION: "API + Gemini\nDecision",
    ExperimentArm.API_LLM_GEMINI_DECISION: "API + LLM\n+ Gemini Decision",
}
ARM_COLORS = {
    ExperimentArm.API_ONLY: "#7AB6AD",
    ExperimentArm.LLM_ONLY: "#B3A0D1",
    ExperimentArm.API_LLM: "#A1B772",
    ExperimentArm.API_TYPESAFE: "#D3A267",
    ExperimentArm.API_LLM_TYPESAFE: "#79A7CC",
    ExperimentArm.API_GEMINI_DECISION: "#C18DA8",
    ExperimentArm.API_LLM_GEMINI_DECISION: "#B7ADA0",
}
SERVICE_LABELS = {
    "typesafe_systemone": "TypeSafe",
    "google_decisions": "Gemini Decision",
}


def cohort_arms(arms):
    """Keep historical five-arm coverage unless the cohort selects Google."""
    return tuple(ExperimentArm) if GOOGLE_DECISION_ARMS.intersection(arms) else LEGACY_ARMS


def cost_categories(cost):
    """Return known amounts by source, retaining each decision service's identity."""
    categories = {
        "Enrichment": cost.enrichment_cost_usd,
        "Human labor": cost.analyst_cost_usd,
        "LLM": cost.llm_cost_usd,
        "TypeSafe": cost.typesafe_cost_usd,
        "Other": cost.other_cost_usd,
    }
    for service, amount in getattr(cost, "decision_model_costs", {}).items():
        label = SERVICE_LABELS.get(service, service)
        total = Decimal(categories.get(label, "0")) + Decimal(amount)
        categories[label] = format(total, "f")
    return categories
