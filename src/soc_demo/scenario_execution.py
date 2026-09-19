"""Run selected scenario entries through the shared experiment runner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TypeAlias

from .actions import ActionExecutionResult
from .errors import WorkflowError
from .experiment import (
    DecisionComponent,
    ExperimentInput,
    ExperimentRunner,
    ReviewResolver,
    TriageResult,
)
from .investigation import InvestigationConfig, ResumableDecisionComponent
from .scenario_corpus import ScenarioCorpusEntry
from .sops import SopBundleCatalog, SopLoadError


InputFactory: TypeAlias = Callable[[ScenarioCorpusEntry], ExperimentInput]
ComponentFactory: TypeAlias = Callable[
    [ExperimentInput], DecisionComponent | ResumableDecisionComponent
]
AnalystFactory: TypeAlias = Callable[[ExperimentInput], ReviewResolver]
InvestigationFactory: TypeAlias = Callable[[ExperimentInput], InvestigationConfig | None]


@dataclass(frozen=True, slots=True)
class CorpusRun:
    """Associate one selected scenario with its input and triage result."""

    entry: ScenarioCorpusEntry
    experiment_input: ExperimentInput
    triage_result: TriageResult
    investigation_config: InvestigationConfig | None = None
    action_result: ActionExecutionResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.entry, ScenarioCorpusEntry):
            raise WorkflowError("entry must be a ScenarioCorpusEntry value")
        if not isinstance(self.experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        if not isinstance(self.triage_result, TriageResult):
            raise WorkflowError("triage_result must be a TriageResult value")
        if self.action_result is not None and not isinstance(
            self.action_result, ActionExecutionResult
        ):
            raise WorkflowError("action_result must be an ActionExecutionResult value")
        if self.experiment_input.spec.scenario_ref != self.entry.scenario_ref:
            raise WorkflowError("experiment_input does not match the corpus entry")
        if self.triage_result.experiment_run.run_id != self.experiment_input.spec.run_id:
            raise WorkflowError("triage_result does not match experiment_input")
        if self.action_result is not None and (
            self.action_result.experiment_run.run_id != self.experiment_input.spec.run_id
        ):
            raise WorkflowError("action_result does not match experiment_input")
        if self.triage_result.investigation is not None and self.investigation_config is None:
            raise WorkflowError("investigation_config is required for investigation traces")
        if self.investigation_config is not None:
            if not isinstance(self.investigation_config, InvestigationConfig):
                raise WorkflowError("investigation_config must be an InvestigationConfig value")
            if (
                self.triage_result.investigation is None
                or self.investigation_config.reference
                != self.triage_result.investigation.configuration_ref
            ):
                raise WorkflowError("investigation_config does not match triage_result")


@dataclass(slots=True)
class CorpusExperimentRunner:
    """Run selected entries with caller-provided experiment components."""

    experiment_runner: ExperimentRunner = field(default_factory=ExperimentRunner)
    sop_catalog: SopBundleCatalog | None = None

    def __post_init__(self) -> None:
        if self.sop_catalog is not None and not isinstance(
            self.sop_catalog, SopBundleCatalog
        ):
            raise WorkflowError("sop_catalog must be a SopBundleCatalog value")

    def run(
        self,
        entries: Iterable[ScenarioCorpusEntry],
        input_factory: InputFactory,
        component_factory: ComponentFactory,
        analyst_factory: AnalystFactory,
        *,
        investigation_factory: InvestigationFactory | None = None,
    ) -> tuple[CorpusRun, ...]:
        """Run entries in their supplied order through the shared runner."""
        if not callable(input_factory):
            raise WorkflowError("input_factory must be callable")
        if not callable(component_factory):
            raise WorkflowError("component_factory must be callable")
        if not callable(analyst_factory):
            raise WorkflowError("analyst_factory must be callable")
        if investigation_factory is not None and not callable(investigation_factory):
            raise WorkflowError("investigation_factory must be callable")
        try:
            selected = tuple(entries)
        except TypeError as error:
            raise WorkflowError("entries must be iterable") from error
        if not selected:
            raise WorkflowError("entries must not be empty")
        if any(not isinstance(entry, ScenarioCorpusEntry) for entry in selected):
            raise WorkflowError("entries must contain ScenarioCorpusEntry values")

        prepared: list[tuple[ScenarioCorpusEntry, ExperimentInput, InvestigationConfig | None]] = []
        run_ids: set[str] = set()
        for entry in selected:
            experiment_input = input_factory(entry)
            if not isinstance(experiment_input, ExperimentInput):
                raise WorkflowError("input_factory must return ExperimentInput values")
            if experiment_input.spec.scenario_ref != entry.scenario_ref:
                raise WorkflowError("input_factory returned an input for the wrong scenario")
            experiment_input = self._attach_sop_bundle(entry, experiment_input)
            investigation = (investigation_factory(experiment_input)
                             if investigation_factory is not None else None)
            if investigation is not None and not isinstance(investigation, InvestigationConfig):
                raise WorkflowError("investigation_factory must return InvestigationConfig or None")
            run_id = experiment_input.spec.run_id
            if run_id in run_ids:
                raise WorkflowError(f"entries must produce unique run IDs: {run_id}")
            run_ids.add(run_id)
            prepared.append((entry, experiment_input, deepcopy(investigation)))

        runs: list[CorpusRun] = []
        for entry, experiment_input, investigation in prepared:
            component = component_factory(experiment_input)
            analyst = analyst_factory(experiment_input)
            result = self.experiment_runner.run(
                experiment_input, component, analyst, investigation=investigation,
            )
            runs.append(CorpusRun(entry, experiment_input, result, investigation))
        return tuple(runs)

    def _attach_sop_bundle(
        self,
        entry: ScenarioCorpusEntry,
        experiment_input: ExperimentInput,
    ) -> ExperimentInput:
        if self.sop_catalog is None:
            return experiment_input
        try:
            resolved_sop = self.sop_catalog.resolve(entry.scenario.sop_bundle_ref)
        except SopLoadError as error:
            raise WorkflowError(f"{entry.path}: {error}") from error
        if experiment_input.sop_bundle is None:
            return replace(experiment_input, sop_bundle=resolved_sop)
        if experiment_input.sop_bundle != resolved_sop:
            raise WorkflowError(
                "input_factory returned an SOP bundle that does not match the catalog"
            )
        return experiment_input
