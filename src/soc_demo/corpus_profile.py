"""Run a scenario family through shared SOC architecture arms."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

from .arm_capabilities import GOOGLE_DECISION_ARMS, LEGACY_ARMS, LLM_ARMS, TYPESAFE_ARMS
from .corpus_configuration import CorpusRunFactory
from .decision_bindings import (
    GOOGLE_DECISION_SOURCE_ARMS,
    derive_google_decision_factory,
    google_decision_binding,
)
from .domain import ExperimentArm, ModelReference, RunMode, ScenarioFamily
from .errors import WorkflowError
from .live_providers import LiveProviderClients
from .scenario_corpus import ScenarioCorpusEntry
from .scenario_execution import CorpusRun


class CorpusAssembly(Protocol):
    """Execute shared run factories using family-specific decision behavior."""

    live_provider_clients: LiveProviderClients | None
    max_mcp_tool_calls: int

    def with_live_provider_clients(
        self, clients: LiveProviderClients,
    ) -> CorpusAssembly:
        """Return an assembly configured with the supplied live clients."""

    def run(
        self,
        entries: Iterable[ScenarioCorpusEntry],
        factories: Mapping[ExperimentArm, CorpusRunFactory],
    ) -> tuple[CorpusRun, ...]:
        """Return runs for the selected entries and architecture arms."""


@dataclass(frozen=True, slots=True)
class CorpusExperimentProfile:
    """Contain a scenario family, its run controls, and its assembly."""

    profile_id: str
    version: str
    entries: tuple[ScenarioCorpusEntry, ...]
    factories: Mapping[ExperimentArm, CorpusRunFactory]
    assembly: CorpusAssembly

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise WorkflowError("profile_id must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise WorkflowError("version must be a non-empty string")
        entries = tuple(self.entries)
        if not entries or any(not isinstance(item, ScenarioCorpusEntry) for item in entries):
            raise WorkflowError("entries must contain ScenarioCorpusEntry values")
        if len({item.scenario.family for item in entries}) != 1:
            raise WorkflowError("a corpus profile must contain one scenario family")
        if not isinstance(self.factories, Mapping) or set(self.factories) != set(LEGACY_ARMS):
            raise WorkflowError("factories must define every legacy experiment arm")
        if (
            not callable(getattr(self.assembly, "run", None))
            or not callable(getattr(self.assembly, "with_live_provider_clients", None))
            or type(getattr(self.assembly, "max_mcp_tool_calls", None)) is not int
            or self.assembly.max_mcp_tool_calls < 1
        ):
            raise WorkflowError("assembly must implement the corpus assembly interface")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "factories", dict(self.factories))

    @property
    def family(self) -> ScenarioFamily:
        """Return the scenario family assigned to this profile."""
        return self.entries[0].scenario.family

    def run(
        self,
        *,
        scenario_ids: Iterable[str] | None = None,
        arms: Iterable[ExperimentArm] | None = None,
        mode: RunMode = RunMode.MOCK,
        run_group: str | None = None,
    ) -> tuple[CorpusRun, ...]:
        """Run selected cases through the selected experiment arms."""
        if not isinstance(mode, RunMode) or mode not in {RunMode.MOCK, RunMode.LIVE}:
            raise WorkflowError("corpus profiles support MOCK and LIVE modes")
        if arms is None:
            selected_arms = LEGACY_ARMS
        else:
            try:
                requested_arms = tuple(arms)
            except TypeError as error:
                raise WorkflowError("arms must be iterable") from error
            if not requested_arms or any(
                not isinstance(item, ExperimentArm) for item in requested_arms
            ):
                raise WorkflowError("arms must contain ExperimentArm values")
            if len(set(requested_arms)) != len(requested_arms):
                raise WorkflowError("arms must not contain duplicates")
            selected_arm_set = set(requested_arms)
            selected_arms = tuple(
                arm for arm in ExperimentArm if arm in selected_arm_set
            )
        if mode is not RunMode.LIVE and GOOGLE_DECISION_ARMS.intersection(selected_arms):
            raise WorkflowError("Google Decision arms require live mode")
        if scenario_ids is None:
            selected = self.entries
        else:
            try:
                requested = tuple(scenario_ids)
            except TypeError as error:
                raise WorkflowError("scenario_ids must be iterable") from error
            if not requested:
                raise WorkflowError("scenario_ids must not be empty")
            if any(not isinstance(item, str) or not item.strip() for item in requested):
                raise WorkflowError("scenario_ids must contain non-empty strings")
            if len(set(requested)) != len(requested):
                raise WorkflowError("scenario_ids must not contain duplicates")
            by_id = {entry.scenario.scenario_id: entry for entry in self.entries}
            unknown = set(requested) - set(by_id)
            if unknown:
                raise WorkflowError("unknown scenario ID: " + ", ".join(sorted(unknown)))
            selected_ids = set(requested)
            selected = tuple(
                entry for entry in self.entries if entry.scenario.scenario_id in selected_ids
            )
        if run_group is not None:
            _identifier(run_group, "run_group")
        if mode is RunMode.LIVE and run_group is None:
            raise WorkflowError("live profiles require an explicit run_group")

        live_clients = self.assembly.live_provider_clients
        google_binding = None
        if mode is RunMode.LIVE:
            if live_clients is not None and not live_clients.supports(selected_arms):
                raise WorkflowError("live provider clients do not support the selected arms")
            if any(arm in LLM_ARMS for arm in selected_arms) and (
                live_clients is None or live_clients.llm_model_reference is None
            ):
                raise WorkflowError("Gemini is required for the selected live arms")
            if any(arm in TYPESAFE_ARMS for arm in selected_arms) and (
                live_clients is None or live_clients.typesafe_model_reference is None
            ):
                raise WorkflowError("TypeSafe is required for the selected live arms")
            if GOOGLE_DECISION_ARMS.intersection(selected_arms):
                reference = getattr(live_clients, "gemini_decision_model_reference", None)
                binding = getattr(live_clients, "decision_model_binding", None)
                if not isinstance(reference, ModelReference) or binding is None:
                    raise WorkflowError("Google Decision model and binding are required for live arms")
                google_binding = google_decision_binding(binding)
                if (
                    reference.provider != google_binding["provider"]
                    or reference.model != google_binding["model"]
                ):
                    raise WorkflowError("Google Decision model reference must match its binding")

        profile_run_group = run_group or self.factories[selected_arms[0]].run_group
        factories = {}
        for arm in selected_arms:
            if arm in GOOGLE_DECISION_ARMS:
                factory = derive_google_decision_factory(
                    self.factories[GOOGLE_DECISION_SOURCE_ARMS[arm]], arm,
                    binding=google_binding,
                )
            else:
                factory = self.factories[arm]
            configuration = factory.configuration
            if mode is RunMode.LIVE:
                live_settings = (
                    live_clients.settings if live_clients is not None else {
                        "provider_call_budget": 0,
                        "llm_rate_card_usd_per_1k": {"input": None, "output": None},
                        "typesafe_rate_card_usd_per_1k": {"input": None, "output": None},
                    }
                )
                configuration = replace(
                    configuration,
                    mode=mode,
                    llm_model=(
                        live_clients.llm_model_reference
                        if arm in LLM_ARMS and live_clients is not None else None
                    ),
                    typesafe_model=(
                        live_clients.typesafe_model_reference
                        if arm in TYPESAFE_ARMS and live_clients is not None else None
                    ),
                    settings={**configuration.settings, "live_provider": live_settings},
                )
            factories[arm] = replace(
                factory,
                run_group=profile_run_group,
                configuration=configuration,
            )
        return self.assembly.run(selected, factories)

    def with_live_provider_clients(
        self, clients: LiveProviderClients,
    ) -> CorpusExperimentProfile:
        """Return a profile using budgeted clients for one live invocation."""
        if not isinstance(clients, LiveProviderClients):
            raise WorkflowError("clients must be a LiveProviderClients value")
        assembly = self.assembly.with_live_provider_clients(clients)
        return replace(self, assembly=assembly)


def _identifier(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty identifier without whitespace")
