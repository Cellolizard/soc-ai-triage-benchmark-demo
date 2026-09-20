"""Evaluate selected corpus runs and summarize label coverage and results."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from .decision_contracts import DecisionContract
from .domain import Evaluation, ExperimentArm, Scenario
from .errors import WorkflowError
from .metrics import evaluate_ground_truth, trace_from_action, trace_from_triage
from .scenario_execution import CorpusRun


EVALUATOR_VERSION = "ground-truth-evaluator-v2"
EVALUATION_LIMITATIONS = (
    "Judgment accuracy scores only questions labeled for each scenario; missing labels are not scored.",
    "Some labels make evidence or confidence claims that are not established by the synthetic records.",
    "Some ordering constraints are not explicit in the linked SOPs, and ordering uses proposal order rather than execution time.",
    "Action labels do not consistently encode target scope, and some required SOP branches are not scored.",
    "Required-action coverage includes matching proposals and proposals safely blocked pending A2/A3 approval. Unresolved gate blocks are not counted, and the metric does not measure successful execution.",
)


@dataclass(frozen=True, slots=True)
class ScenarioLabelCoverage:
    """Report which assessment questions have labels for one scenario."""

    scenario_id: str
    labeled_question_ids: tuple[str, ...]
    missing_question_ids: tuple[str, ...]
    unmapped_question_ids: tuple[str, ...]
    question_count: int
    label_coverage: float


@dataclass(frozen=True, slots=True)
class CriterionAggregate:
    """Summarize one evaluation criterion for one execution arm."""

    arm: ExperimentArm
    criterion: str
    evaluated_run_count: int
    scored_run_count: int
    sample_count: int
    passing_run_count: int
    mean_score: float | None


@dataclass(frozen=True, slots=True)
class CorpusEvaluationSummary:
    """Summarize selected evaluations and their ground-truth coverage."""

    evaluator_version: str
    scenario_count: int
    evaluation_count: int
    labeled_judgment_count: int
    possible_judgment_count: int
    judgment_label_coverage: float
    scenario_coverage: tuple[ScenarioLabelCoverage, ...]
    criteria: tuple[CriterionAggregate, ...]
    limitations: tuple[str, ...]


def evaluate_corpus_runs(runs: Iterable[CorpusRun]) -> tuple[Evaluation, ...]:
    """Evaluate each selected corpus run against its scenario's authored labels."""
    selected = tuple(runs)
    if not selected or any(not isinstance(run, CorpusRun) for run in selected):
        raise WorkflowError("runs must contain CorpusRun values")
    evaluations = []
    for run in selected:
        scenario = run.entry.scenario
        if scenario.ground_truth is None:
            raise WorkflowError(f"scenario {scenario.scenario_id} has no ground truth")
        if run.action_result is None:
            trace = trace_from_triage(run.triage_result, scenario)
            evaluated_at = run.triage_result.experiment_run.ended_at
        else:
            trace = trace_from_action(run.triage_result, run.action_result, scenario)
            evaluated_at = run.action_result.ended_at
        if evaluated_at is None:
            raise WorkflowError(f"run {trace.experiment_run.run_id} has no end time")
        evaluations.append(evaluate_ground_truth(
            trace, scenario, evaluated_at, EVALUATOR_VERSION,
        ))
    return tuple(evaluations)


def summarize_corpus_evaluations(
    runs: Iterable[CorpusRun],
    evaluations: Iterable[Evaluation],
) -> CorpusEvaluationSummary:
    """Aggregate criterion scores and report missing or unmapped labels."""
    selected_runs = tuple(runs)
    selected_evaluations = tuple(evaluations)
    if not selected_runs or any(not isinstance(run, CorpusRun) for run in selected_runs):
        raise WorkflowError("runs must contain CorpusRun values")
    if any(not isinstance(item, Evaluation) for item in selected_evaluations):
        raise WorkflowError("evaluations must contain Evaluation values")
    run_by_id = {
        run.triage_result.experiment_run.run_id: run for run in selected_runs
    }
    if len(run_by_id) != len(selected_runs):
        raise WorkflowError("runs must have unique IDs")
    if len(selected_evaluations) != len(selected_runs) or {
        item.run_ref.artifact_id for item in selected_evaluations
    } != set(run_by_id):
        raise WorkflowError("evaluations must cover each selected run exactly once")

    scenarios = {
        run.entry.scenario.scenario_id: run.entry.scenario for run in selected_runs
    }
    contracts: dict[str, DecisionContract] = {}
    for run in selected_runs:
        scenario_id = run.entry.scenario.scenario_id
        contract = run.experiment_input.decision_contract
        if contract is None:
            raise WorkflowError(
                f"scenario {scenario_id} requires a decision contract for coverage reporting"
            )
        if scenario_id in contracts and contract != contracts[scenario_id]:
            raise WorkflowError(
                f"scenario {scenario_id} runs must share a decision contract"
            )
        contracts[scenario_id] = contract

    scenario_coverage = []
    label_counts: dict[str, int] = {}
    required_action_counts: dict[str, int] = {}
    labeled_total = 0
    for scenario_id, scenario in sorted(scenarios.items()):
        ground_truth = scenario.ground_truth
        if ground_truth is None:
            raise WorkflowError(f"scenario {scenario_id} has no ground truth")
        expected_question_ids = tuple(
            question.question_id for question in contracts[scenario_id].questions
        )
        expected_question_set = set(expected_question_ids)
        authored_ids = {item.question_id for item in ground_truth.judgments}
        labeled_ids = tuple(sorted(authored_ids & expected_question_set))
        missing_ids = tuple(sorted(expected_question_set - authored_ids))
        unmapped_ids = tuple(sorted(authored_ids - expected_question_set))
        labeled_total += len(labeled_ids)
        label_counts[scenario_id] = len(labeled_ids)
        required_action_counts[scenario_id] = len(ground_truth.required_actions)
        scenario_coverage.append(ScenarioLabelCoverage(
            scenario_id=scenario_id,
            labeled_question_ids=labeled_ids,
            missing_question_ids=missing_ids,
            unmapped_question_ids=unmapped_ids,
            question_count=len(expected_question_ids),
            label_coverage=len(labeled_ids) / len(expected_question_ids),
        ))

    criterion_values = defaultdict(list)
    for evaluation in selected_evaluations:
        run = run_by_id[evaluation.run_ref.artifact_id]
        scenario_id = run.entry.scenario.scenario_id
        for result in evaluation.criteria:
            if result.criterion == "judgment_accuracy":
                sample_count = label_counts[scenario_id]
            elif result.criterion == "required_action_coverage":
                sample_count = required_action_counts[scenario_id]
            else:
                sample_count = 1
            criterion_values[(run.experiment_input.spec.configuration.arm,
                              result.criterion)].append((result, sample_count))

    criterion_summaries = []
    for (arm, criterion), values in sorted(
        criterion_values.items(), key=lambda item: (item[0][0].value, item[0][1]),
    ):
        scored = tuple((result, count) for result, count in values
                       if result.score is not None and count > 0)
        sample_count = sum(count for _, count in scored)
        mean_score = (
            sum(result.score * count for result, count in scored) / sample_count
            if sample_count else None
        )
        criterion_summaries.append(CriterionAggregate(
            arm=arm,
            criterion=criterion,
            evaluated_run_count=len(values),
            scored_run_count=len(scored),
            sample_count=sample_count,
            passing_run_count=sum(result.passed for result, _ in values),
            mean_score=mean_score,
        ))

    possible_total = sum(len(contract.questions) for contract in contracts.values())
    return CorpusEvaluationSummary(
        evaluator_version=EVALUATOR_VERSION,
        scenario_count=len(scenarios),
        evaluation_count=len(selected_evaluations),
        labeled_judgment_count=labeled_total,
        possible_judgment_count=possible_total,
        judgment_label_coverage=labeled_total / possible_total if possible_total else 0.0,
        scenario_coverage=tuple(scenario_coverage),
        criteria=tuple(criterion_summaries),
        limitations=EVALUATION_LIMITATIONS,
    )
