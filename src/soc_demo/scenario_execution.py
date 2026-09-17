"""Run selected scenario entries through the shared experiment runner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import TypeAlias

from .errors import WorkflowError
from .experiment import (
    DecisionComponent,
    ExperimentInput,
    ExperimentRunner,
    ReviewResolver,
    TriageResult,
)
from .scenario_corpus import ScenarioCorpusEntry
from .sops import SopBundleCatalog, SopLoadError


InputFactory: TypeAlias = Callable[[ScenarioCorpusEntry], ExperimentInput]
ComponentFactory: TypeAlias = Callable[[ExperimentInput], DecisionComponent]
AnalystFactory: TypeAlias = Callable[[ExperimentInput], ReviewResolver]


@dataclass(frozen=True, slots=True)
class CorpusRun:
    """Associate one selected scenario with its input and triage result."""

    entry: ScenarioCorpusEntry
    experiment_input: ExperimentInput
    triage_result: TriageResult

    def __post_init__(self) -> None:
        if not isinstance(self.entry, ScenarioCorpusEntry):
            raise WorkflowError("entry must be a ScenarioCorpusEntry value")
        if not isinstance(self.experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        if not isinstance(self.triage_result, TriageResult):
            raise WorkflowError("triage_result must be a TriageResult value")
        if self.experiment_input.spec.scenario_ref != self.entry.scenario_ref:
            raise WorkflowError("experiment_input does not match the corpus entry")
        if self.triage_result.experiment_run.run_id != self.experiment_input.spec.run_id:
            raise WorkflowError("triage_result does not match experiment_input")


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
    ) -> tuple[CorpusRun, ...]:
        """Run entries in their supplied order through the shared runner."""
        if not callable(input_factory):
            raise WorkflowError("input_factory must be callable")
        if not callable(component_factory):
            raise WorkflowError("component_factory must be callable")
        if not callable(analyst_factory):
            raise WorkflowError("analyst_factory must be callable")
        try:
            selected = tuple(entries)
        except TypeError as error:
            raise WorkflowError("entries must be iterable") from error
        if not selected:
            raise WorkflowError("entries must not be empty")
        if any(not isinstance(entry, ScenarioCorpusEntry) for entry in selected):
            raise WorkflowError("entries must contain ScenarioCorpusEntry values")

        prepared: list[tuple[ScenarioCorpusEntry, ExperimentInput]] = []
        run_ids: set[str] = set()
        for entry in selected:
            experiment_input = input_factory(entry)
            if not isinstance(experiment_input, ExperimentInput):
                raise WorkflowError("input_factory must return ExperimentInput values")
            if experiment_input.spec.scenario_ref != entry.scenario_ref:
                raise WorkflowError("input_factory returned an input for the wrong scenario")
            experiment_input = self._attach_sop_bundle(entry, experiment_input)
            run_id = experiment_input.spec.run_id
            if run_id in run_ids:
                raise WorkflowError(f"entries must produce unique run IDs: {run_id}")
            run_ids.add(run_id)
            prepared.append((entry, experiment_input))

        runs: list[CorpusRun] = []
        for entry, experiment_input in prepared:
            component = component_factory(experiment_input)
            analyst = analyst_factory(experiment_input)
            result = self.experiment_runner.run(experiment_input, component, analyst)
            runs.append(CorpusRun(entry, experiment_input, result))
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
