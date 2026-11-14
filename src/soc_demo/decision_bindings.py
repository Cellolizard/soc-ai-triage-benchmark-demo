"""Bind live decision services to factories from pinned legacy profiles."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

from .corpus_configuration import CorpusRunFactory
from .domain import ExperimentArm, RunMode, TypeSafePlacement
from .errors import WorkflowError

GOOGLE_DECISION_SOURCE_ARMS = {
    ExperimentArm.API_GEMINI_DECISION: ExperimentArm.API_TYPESAFE,
    ExperimentArm.API_LLM_GEMINI_DECISION: ExperimentArm.API_LLM_TYPESAFE,
}


def derive_google_decision_factory(
    source: CorpusRunFactory,
    arm: ExperimentArm,
    *,
    binding: Mapping[str, str] | None = None,
) -> CorpusRunFactory:
    """Derive a live Google factory with the source's tasks and trial controls.

    Args:
        source: Corresponding Jev factory from a pinned profile.
        arm: Google decision arm with the same architecture as the source.
        binding: Explicit service binding, or the public model binding when omitted.

    Returns:
        An isolated live factory with provider-neutral decision routing.

    Raises:
        WorkflowError: If the source, target, placement, routing, or binding is invalid.
    """
    if not isinstance(source, CorpusRunFactory):
        raise WorkflowError("source must be a CorpusRunFactory value")
    if not isinstance(arm, ExperimentArm) or arm not in GOOGLE_DECISION_SOURCE_ARMS:
        raise WorkflowError("target must be a Google Decision arm")
    configuration = source.configuration
    source_arm = GOOGLE_DECISION_SOURCE_ARMS[arm]
    if configuration.arm is not source_arm:
        raise WorkflowError("Google Decision arm requires its corresponding Jev factory")
    if configuration.typesafe_placements != (TypeSafePlacement.ROUTING,):
        raise WorkflowError("Google Decision derivation requires routing placement")
    settings = deepcopy(dict(configuration.settings))
    plan = settings.get("decision_routing")
    if not isinstance(plan, Mapping) or not isinstance(plan.get("routes"), list):
        raise WorkflowError("Google Decision derivation requires a decision_routing plan")
    routes = []
    for route in plan["routes"]:
        if (
            not isinstance(route, Mapping)
            or "primary_executor" not in route
            or not isinstance(route.get("comparison_executors"), list)
        ):
            raise WorkflowError("decision_routing contains an invalid route")
        remapped = dict(route)
        if remapped["primary_executor"] == "typesafe":
            remapped["primary_executor"] = "decision_model"
        remapped["comparison_executors"] = [
            "decision_model" if executor == "typesafe" else executor
            for executor in route["comparison_executors"]
        ]
        routes.append(remapped)
    settings["decision_routing"] = {**plan, "routes": routes}
    settings["decision_model"] = google_decision_binding(binding)
    settings["decision_placements"] = ["routing"]
    configuration_id = configuration.configuration_id.removesuffix(f"-{source_arm.value}")
    return replace(
        source,
        configuration=replace(
            configuration,
            configuration_id=f"{configuration_id}-{arm.value}",
            arm=arm,
            mode=RunMode.LIVE,
            typesafe_model=None,
            typesafe_placements=(),
            settings=settings,
        ),
    )


def google_decision_binding(binding: Mapping[str, str] | None = None) -> dict[str, str]:
    """Validate a Google service binding or return the public model binding."""
    if binding is None:
        return {
            "provider": "google",
            "service": "google_decisions",
            "model": "gemini-decision-1",
            "api_revision": "v1beta",
        }
    if not isinstance(binding, Mapping) or set(binding) != {
        "provider",
        "service",
        "model",
        "api_revision",
    }:
        raise WorkflowError(
            "decision_model binding must define provider, service, model, api_revision"
        )
    if binding["provider"] != "google" or binding["service"] != "google_decisions":
        raise WorkflowError("decision_model binding requires the Google Decisions service")
    if any(
        not isinstance(value, str) or not value or any(char.isspace() for char in value)
        for value in binding.values()
    ):
        raise WorkflowError("decision_model binding values must be non-empty identifiers")
    if binding["api_revision"] != "v1beta":
        raise WorkflowError("Google Decisions requires API revision v1beta")
    return dict(binding)
