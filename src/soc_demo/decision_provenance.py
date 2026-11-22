"""Identify typed decision outputs for shared evidence attribution."""

from .decision_models import DecisionService

_DECISION_COMPONENTS = frozenset({"typesafe", *(service.value for service in DecisionService)})


def is_decision_model_component(component: str) -> bool:
    """Recognize typed decision services, including the legacy Jev component name."""
    return component.partition(":")[0] in _DECISION_COMPONENTS
