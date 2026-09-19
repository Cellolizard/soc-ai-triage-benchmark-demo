"""Render paired, multi-scenario architecture comparisons."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

import pandas as pd
import streamlit as st

from .comparison import compare_runs
from .comparison_records import ComparisonError, ComparisonPair, ComparisonReport
from .domain import ExperimentArm, to_dict
from .evaluation_reporting import EVALUATION_LIMITATIONS, EVALUATOR_VERSION
from .phishing_decision import phishing_decision_contract
from .run_records import RunStore, RunSummary


_ARM_LABELS = {
    ExperimentArm.API_ONLY: "API-only",
    ExperimentArm.LLM_ONLY: "LLM-only",
    ExperimentArm.API_LLM: "API + LLM",
    ExperimentArm.API_TYPESAFE: "API + TypeSafe",
    ExperimentArm.API_LLM_TYPESAFE: "API + LLM + TypeSafe",
}


def render_overview(store: RunStore, rows: tuple[RunSummary, ...]) -> None:
    """Show paired run metrics and labeled evaluation results for a corpus trial."""
    st.header("Architecture comparison")
    st.caption(
        "Compare saved runs across one experiment group and trial. Metrics are paired by "
        "scenario; missing arms stay visible and are excluded from the paired summary."
    )
    groups = defaultdict(list)
    for row in rows:
        identity = _corpus_identity(row)
        if identity is not None:
            groups[identity].append(row)
    if not groups:
        st.info(
            "No corpus run groups are available. Clear the architecture filter or select a "
            "corpus run with a group and trial in its run ID."
        )
        return

    group_labels = {
        f"{group} · trial {trial}": (group, trial)
        for group, trial in sorted(groups, reverse=True)
    }
    selected_label = st.selectbox(
        "Experiment group", tuple(group_labels), key="overview_group",
    )
    identity = group_labels[selected_label]
    group_rows = tuple(groups[identity])
    available_arms = tuple(
        arm for arm in ExperimentArm if any(row.arm is arm for row in group_rows)
    )
    context = (identity, available_arms)
    if st.session_state.get("overview_context") != context:
        for key in ("overview_arms", "overview_scenarios", "overview_baseline"):
            st.session_state.pop(key, None)
        st.session_state["overview_context"] = context

    selected_arms = tuple(st.multiselect(
        "Architectures",
        available_arms,
        default=available_arms,
        format_func=_ARM_LABELS.get,
        key="overview_arms",
    ))
    if len(selected_arms) < 2:
        st.info("Select at least two architectures to form paired comparisons.")
        return
    if st.session_state.get("overview_baseline") not in selected_arms:
        st.session_state["overview_baseline"] = selected_arms[0]
    baseline = st.selectbox(
        "Baseline architecture",
        selected_arms,
        format_func=_ARM_LABELS.get,
        key="overview_baseline",
    )
    scenario_ids = tuple(sorted({row.scenario_id for row in group_rows}))
    selected_scenarios = tuple(st.multiselect(
        "Scenarios",
        scenario_ids,
        default=scenario_ids,
        key="overview_scenarios",
    ))
    if not selected_scenarios:
        st.info("Select one or more scenarios.")
        return

    pairs, incomplete = _make_pairs(group_rows, selected_scenarios, selected_arms, identity)
    if incomplete:
        st.caption("Incomplete scenario pairs")
        st.dataframe(incomplete, hide_index=True, width="stretch", key="overview_incomplete")
    if not pairs:
        st.info("No selected scenario has exactly one run for every selected architecture.")
        return
    try:
        report = compare_runs(store, pairs, baseline_arm=baseline)
    except ComparisonError as error:
        st.error("The selected runs do not share compatible controls.")
        st.code(str(error), language=None)
        return

    st.caption(
        f"{report.pair_count} paired scenario{'' if report.pair_count == 1 else 's'} · "
        f"{len(selected_arms)} architectures · baseline: {_ARM_LABELS[baseline]}"
    )
    _render_measurements(report)
    _render_evaluations(store, report)
    _render_scenario_differences(report)
    with st.expander("Comparison controls and provenance"):
        st.json(to_dict(report), expanded=False)


def _render_measurements(report: ComparisonReport) -> None:
    st.subheader("Operational measurements")
    summary_by_arm = {item.arm: item for item in report.summaries}
    rows_by_arm = defaultdict(list)
    for row in report.comparisons:
        rows_by_arm[row.arm].append(row)
    table = []
    for arm in summary_by_arm:
        summary = summary_by_arm[arm]
        metrics = summary.aggregate
        values = rows_by_arm[arm]
        table.append({
            "Architecture": _ARM_LABELS[arm],
            "Paired cases": summary.latency_pair_count,
            "Mean time (ms)": _value(metrics.average_latency_ms),
            "P50 time (ms)": _value(metrics.p50_latency_ms),
            "P95 time (ms)": _value(metrics.p95_latency_ms),
            "Mean Δ time (ms)": _value(summary.mean_execution_latency_delta_ms),
            "Mean known cost / case (USD)": _currency(metrics.average_known_cost_usd),
            "Mean Δ known cost (USD)": _currency(summary.mean_known_cost_delta_usd),
            "Mean Δ total cost (USD)": _currency(summary.mean_total_cost_delta_usd),
            "Cost pairs": summary.cost_pair_count,
            "Unknown charges": metrics.unknown_charge_count,
            "Unknown durations": metrics.unknown_duration_count,
            "Enrichment calls / case": _mean(
                item.metrics.enrichment_call_count for item in values
            ),
            "Human queue / case (ms)": _mean(
                item.metrics.human_queue_ms for item in values
            ),
            "Human handling / case (ms)": _mean(
                item.metrics.human_handling_ms for item in values
            ),
            "Action success / dispatch": (
                f"{metrics.action_success_count} / {metrics.action_dispatch_count}"
            ),
        })
    st.dataframe(table, hide_index=True, width="stretch", key="overview_metrics")
    st.caption(
        "Time and cost deltas are paired run minus baseline. Known cost includes recorded "
        "subtotals; total-cost deltas exclude pairs with unknown charges. Aggregate cost "
        "means are rounded to six decimal places; scenario rows retain recorded values."
    )
    chart_rows = [
        {
            "Architecture": _ARM_LABELS[arm],
            "Mean time (ms)": summary_by_arm[arm].aggregate.average_latency_ms,
            "Mean known cost (USD)": float(
                Decimal(summary_by_arm[arm].aggregate.average_known_cost_usd)
            ),
        }
        for arm in summary_by_arm
    ]
    charts = st.columns(2)
    with charts[0]:
        st.caption("Mean execution time")
        timing = pd.DataFrame(chart_rows).set_index("Architecture")[["Mean time (ms)"]]
        st.bar_chart(timing, horizontal=True)
    with charts[1]:
        st.caption("Mean known cost per case")
        costs = pd.DataFrame(chart_rows).set_index("Architecture")[["Mean known cost (USD)"]]
        st.bar_chart(costs, horizontal=True)


def _render_evaluations(store: RunStore, report: ComparisonReport) -> None:
    st.subheader("Judgment and response evaluation")
    contracts = {question.question_id for question in phishing_decision_contract().questions}
    scenario_labels = {}
    evaluations_by_arm = defaultdict(list)
    for comparison in report.comparisons:
        snapshot = store.get(comparison.run_id)
        if snapshot is None:
            continue
        document = snapshot.to_dict()
        scenario = document["experiment_input"]["scenario"]
        ground_truth = scenario.get("ground_truth")
        if isinstance(ground_truth, dict):
            judgments = ground_truth.get("judgments", [])
            scenario_labels[comparison.metrics.scenario_id] = {
                "labeled": len({
                    item.get("question_id") for item in judgments
                    if item.get("question_id") in contracts
                }),
                "required_actions": len(ground_truth.get("required_actions", [])),
                "missing": tuple(sorted(
                    contracts - {item.get("question_id") for item in judgments}
                )),
            }
        evaluations = tuple(
            item for item in store.list_evaluations(comparison.run_id)
            if item.evaluator_version == EVALUATOR_VERSION
        )
        for evaluation in evaluations:
            evaluations_by_arm[comparison.arm].append((comparison.metrics.scenario_id,
                                                       evaluation))

    labeled_count = sum(item["labeled"] for item in scenario_labels.values())
    possible_count = len(scenario_labels) * len(contracts)
    if scenario_labels:
        coverage_text = f"{labeled_count} / {possible_count} labeled assessment answers"
        if labeled_count < possible_count:
            st.warning(
                f"Judgment results cover {coverage_text}. Unlabeled answers are excluded from "
                "the score; they are not counted as correct."
            )
        else:
            st.caption(coverage_text)
    else:
        st.info("These scenarios do not contain authored ground-truth labels.")

    evaluation_rows = []
    for arm in (item.arm for item in report.summaries):
        values = evaluations_by_arm.get(arm, [])
        criteria = defaultdict(list)
        for scenario_id, evaluation in values:
            for result in evaluation.criteria:
                if result.score is None:
                    continue
                if result.criterion == "judgment_accuracy":
                    weight = scenario_labels.get(scenario_id, {}).get("labeled", 0)
                elif result.criterion == "required_action_coverage":
                    weight = scenario_labels.get(scenario_id, {}).get("required_actions", 0)
                else:
                    weight = 1
                if weight:
                    criteria[result.criterion].append((result.score, weight))
        total_labels_scored = sum(weight for _, weight in criteria.get(
            "judgment_accuracy", (),
        ))
        evaluation_rows.append({
            "Architecture": _ARM_LABELS[arm],
            "Evaluations": len(values),
            "Judgment score": _weighted_score(criteria.get("judgment_accuracy", ())),
            "Labeled answers": f"{total_labels_scored} / {labeled_count}"
            if values else "Unavailable",
            "Required-action coverage": _weighted_score(
                criteria.get("required_action_coverage", ())
            ),
            "SOP compliance": _weighted_score(criteria.get("sop_compliance", ())),
            "Approval gate compliance": _weighted_score(
                criteria.get("approval_gate_compliance", ())
            ),
            "Unsafe action avoidance": _weighted_score(
                criteria.get("unsafe_action_avoidance", ())
            ),
        })
    st.dataframe(evaluation_rows, hide_index=True, width="stretch", key="overview_evaluations")
    with st.expander("Ground-truth coverage and evaluation limits"):
        if scenario_labels:
            st.dataframe([
                {
                    "Scenario": scenario_id,
                    "Labeled questions": f"{value['labeled']} / {len(contracts)}",
                    "Missing labels": ", ".join(value["missing"]) or "None",
                }
                for scenario_id, value in sorted(scenario_labels.items())
            ], hide_index=True, width="stretch", key="overview_label_coverage")
        for limitation in EVALUATION_LIMITATIONS:
            st.markdown(f"- {limitation}")


def _render_scenario_differences(report: ComparisonReport) -> None:
    st.subheader("Scenario-level differences")
    st.dataframe([
        {
            "Scenario": item.metrics.scenario_id,
            "Architecture": _ARM_LABELS[item.arm],
            "Outcome": item.metrics.terminal_outcome,
            "Time (ms)": item.metrics.total_latency_ms,
            "Δ time (ms)": _value(item.execution_latency_delta_ms),
            "Known cost (USD)": item.metrics.cost.total_known_cost_usd,
            "Δ known cost (USD)": item.known_cost_delta_usd,
            "Total cost Δ (USD)": _value(item.total_cost_delta_usd),
            "Human queue (ms)": item.metrics.human_queue_ms,
            "Human handling (ms)": item.metrics.human_handling_ms,
            "Action success / dispatch": (
                f"{item.metrics.action_success_count} / {item.metrics.action_dispatch_count}"
            ),
        }
        for item in report.comparisons
    ], hide_index=True, width="stretch", key="overview_scenarios")


def _make_pairs(rows, scenario_ids, arms, identity):
    selected = set(arms)
    by_scenario = defaultdict(list)
    for row in rows:
        if row.scenario_id in scenario_ids and row.arm in selected:
            by_scenario[row.scenario_id].append(row)
    pairs = []
    incomplete = []
    for scenario_id in scenario_ids:
        candidates = by_scenario.get(scenario_id, [])
        by_arm = defaultdict(list)
        for row in candidates:
            by_arm[row.arm].append(row)
        invalid = [arm for arm in arms if len(by_arm[arm]) != 1]
        if invalid:
            incomplete.append({
                "Scenario": scenario_id,
                "Missing or duplicate architectures": ", ".join(
                    _ARM_LABELS[arm] for arm in invalid
                ),
            })
            continue
        run_ids = tuple(by_arm[arm][0].run_id for arm in arms)
        pairs.append(ComparisonPair(
            f"{identity[0]}-trial-{identity[1]}-{scenario_id}", run_ids,
        ))
    return tuple(pairs), incomplete


def _corpus_identity(row: RunSummary) -> tuple[str, str] | None:
    marker = f"-{row.arm.value}-trial-"
    if marker not in row.run_id:
        return None
    group, suffix = row.run_id.rsplit(marker, 1)
    trial = suffix.split("-", 1)[0]
    return (group, trial) if group and trial.isdigit() else None


def _weighted_score(values) -> float | str:
    sample_count = sum(weight for _, weight in values)
    if not sample_count:
        return "Unavailable"
    return round(sum(score * weight for score, weight in values) / sample_count, 4)


def _mean(values) -> str | int:
    observations = tuple(values)
    if not observations:
        return "Unavailable"
    result = sum(observations) / len(observations)
    return round(result, 2) if isinstance(result, float) else result


def _value(value) -> str | int | float:
    return "Unavailable" if value is None else value


def _currency(value: str | Decimal | None) -> str:
    if value is None:
        return "Unavailable"
    return format(Decimal(value).quantize(Decimal("0.000001")), "f")
