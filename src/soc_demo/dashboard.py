"""Inspect saved SOC runs and compare their recorded measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import streamlit as st

from soc_demo.comparison import compare_runs
from soc_demo.comparison_records import ComparisonError, ComparisonPair
from soc_demo.dashboard_investigation import render_investigation
from soc_demo.dashboard_overview import render_overview
from soc_demo.domain import Evaluation, ExperimentArm, RunMode, to_dict
from soc_demo.failure_messages import failure_message
from soc_demo.run_records import RunSnapshot, RunStoreError, RunSummary
from soc_demo.sqlite_runs import SqliteRunStore


_ARM_LABELS = {
    ExperimentArm.API_ONLY: "API-only",
    ExperimentArm.LLM_ONLY: "LLM-only",
    ExperimentArm.API_LLM: "API + LLM",
    ExperimentArm.API_TYPESAFE: "API + TypeSafe",
    ExperimentArm.API_LLM_TYPESAFE: "API + LLM + TypeSafe",
}
_PAGE_SIZE = 50


def main(database: str | Path = "data/soc_demo.sqlite3") -> None:
    """Render a read-only view of an explicitly selected SQLite database."""
    st.set_page_config(page_title="SOC experiment analysis", layout="wide")
    st.markdown(
        "<style>[data-testid='stMainBlockContainer'] {padding-block: 1.25rem 1rem;}</style>",
        unsafe_allow_html=True,
    )
    st.header("SOC experiment analysis")
    view = st.radio(
        "Analysis", ("Overview", "Inspect run", "Compare runs"),
        horizontal=True, label_visibility="collapsed",
    )
    with st.sidebar:
        st.header("Run source")
        path = st.text_input("SQLite database", value=str(database), key="database")
        st.button("Refresh saved runs")
        st.caption("No experiments or provider calls run from this interface.")
        if view == "Overview":
            mode = arm = scenario = None
        else:
            st.divider()
            mode = st.selectbox(
                "Execution mode", [None, *RunMode],
                format_func=lambda value: value.value if value else "All modes",
            )
            arm = st.selectbox(
                "Architecture", [None, *_ARM_LABELS],
                format_func=lambda value: _ARM_LABELS[value] if value else "All arms",
            )
            scenario = st.text_input(
                "Scenario ID", help="Exact match. Leave empty to show all scenarios.",
            )
    filters = (path, view, mode, arm, scenario)
    if st.session_state.get("filters") != filters:
        st.session_state["filters"] = filters
        st.session_state["page"] = 1
        _clear_selection()
    if not path.strip():
        st.info("Enter a database path to inspect saved runs.")
        return
    page = 1
    if view != "Overview":
        with st.sidebar:
            page = st.number_input("Page", min_value=1, step=1, key="page")
            st.caption("Up to 50 runs per page, newest recorded start first.")
    try:
        if not Path(path).is_file():
            st.info(
                "No database found. Select an existing run database or create the offline demo."
            )
            st.code("soc-demo demo", language="sh")
            return
        with SqliteRunStore(path, read_only=True) as store:
            if view == "Overview":
                render_overview(store, _all_runs(
                    store, mode=None, arm=None, scenario_id=None,
                ))
                return
            rows = store.list_runs(
                mode=mode, arm=arm, scenario_id=scenario or None,
                limit=_PAGE_SIZE + 1, offset=(page - 1) * _PAGE_SIZE,
            )
            visible = rows[:_PAGE_SIZE]
            selection_context = (filters, page, tuple(row.run_id for row in visible))
            if st.session_state.get("selection_context") != selection_context:
                _clear_selection()
                st.session_state["selection_context"] = selection_context
            if not visible:
                st.info(
                    "No runs on this page. Clear filters, return to page 1, "
                    "or select another database."
                )
                return
            else:
                _run_table(visible)
                st.caption(
                    f"Page {page} · {len(visible)} runs shown"
                    + (" · More runs are available on the next page."
                       if len(rows) > _PAGE_SIZE else "")
                )
            if view == "Inspect run" and visible:
                run_id = st.selectbox("Run ID", [row.run_id for row in visible], key="inspect_run")
                snapshot = store.get(run_id)
                if snapshot is None:
                    raise RunStoreError("Selected run is no longer available. Refresh saved runs.")
                _run_detail(snapshot, store.list_evaluations(run_id))
            elif view == "Compare runs" and visible:
                _comparison(store, visible)
    except (RunStoreError, OSError, ValueError) as error:
        st.error(
            "Could not read this run database. Check the path, permissions, and database version."
        )
        st.code(str(error), language=None)


def _clear_selection() -> None:
    for key in (
        "inspect_run", "compare_runs", "baseline", "selection_context", "overview_group",
        "overview_context", "overview_arms", "overview_families", "overview_scenarios",
        "overview_baseline",
        "overview_quality_measure",
    ):
        st.session_state.pop(key, None)


def _all_runs(store, *, mode, arm, scenario_id) -> tuple[RunSummary, ...]:
    rows = []
    offset = 0
    while True:
        batch = store.list_runs(
            mode=mode, arm=arm, scenario_id=scenario_id, limit=1000, offset=offset,
        )
        rows.extend(batch)
        if len(batch) < 1000:
            return tuple(rows)
        offset += len(batch)


def _run_table(rows: tuple[RunSummary, ...]) -> None:
    st.dataframe([
        {
            "Run ID": row.run_id,
            "Architecture": _ARM_LABELS[row.arm],
            "Mode": row.mode.value,
            "Outcome": row.terminal_outcome,
            "Recorded time (ms)": row.total_latency_ms,
            "Known cost (USD)": row.total_known_cost_usd,
            "Unknown charges": row.unknown_charge_count,
            "Unknown durations": row.unknown_duration_count,
            "Scenario": row.scenario_id,
            "Started (UTC)": row.started_at,
        } for row in rows
    ], hide_index=True, width="stretch", key="run_table")


def _measurement_note(mode: RunMode) -> None:
    if mode is RunMode.MOCK:
        st.info(
            "Mock measurements use scripted timing and cost assumptions, not provider performance."
        )
    elif mode is RunMode.REPLAY:
        st.info("Replay measurements use recorded responses, not new provider calls.")
    else:
        st.info("Live provider records with simulated workflow stages and modeled analyst delays.")
    st.caption(
        "Execution time includes failures and modeled analyst delays. It does not measure safe disposition. "
        "Known subtotals exclude unknown measurements. Accuracy is not inferred from run metrics."
    )


def _run_detail(snapshot: RunSnapshot, evaluations: tuple[Evaluation, ...] = ()) -> None:
    summary, metrics = snapshot.summary, snapshot.metrics
    document = snapshot.to_dict()
    st.header(_ARM_LABELS[summary.arm])
    _measurement_note(summary.mode)
    if summary.terminal_outcome == "failed":
        st.warning("This run failed. Recorded work and costs remain included.")
        failure = document["triage_result"]["failure"]
        st.error(failure_message(
            failure["code"], failure["stage_id"], failure["exception_type"],
        ))
    if metrics.unknown_duration_count or metrics.cost.unknown_charge_count:
        st.warning(
            "Measurement coverage is incomplete. Totals are unavailable where data is missing."
        )
    timing, cost = st.columns(2)
    with timing:
        st.subheader("Timing")
        st.dataframe([
            {"Measurement": "Execution total", "Milliseconds": _measurement(
                metrics.total_latency_ms if not metrics.unknown_duration_count else None
            )},
            {"Measurement": "Recorded execution subtotal",
             "Milliseconds": str(metrics.total_latency_ms)},
            {"Measurement": "Recorded triage subtotal",
             "Milliseconds": str(metrics.triage_latency_ms)},
            {"Measurement": "Modeled queue delay", "Milliseconds": str(metrics.human_queue_ms)},
            {"Measurement": "Modeled analyst handling", "Milliseconds": str(metrics.human_handling_ms)},
        ], hide_index=True, width="stretch", key="timing")
    with cost:
        st.subheader("Cost")
        categories = (
            ("Enrichment", metrics.cost.enrichment_cost_usd),
            ("Human labor", metrics.cost.analyst_cost_usd),
            ("LLM", metrics.cost.llm_cost_usd),
            ("TypeSafe", metrics.cost.typesafe_cost_usd),
            ("Other", metrics.cost.other_cost_usd),
            ("Known subtotal", metrics.cost.total_known_cost_usd),
            ("Total", metrics.cost.total_known_cost_usd
             if not metrics.cost.unknown_charge_count else "Unavailable"),
        )
        st.dataframe([{"Category": name, "USD": value} for name, value in categories],
                     hide_index=True, width="stretch", key="cost")
        st.caption("Category values include known charges only.")
    render_investigation(document, snapshot_hash=snapshot.content_hash)
    _evaluation_detail(evaluations)
    with st.expander("Stage timing"):
        st.caption("Recorded durations are subtotals when stage timing is incomplete.")
        st.dataframe([
            {"Stage": item.kind, "Count": item.count,
             "Recorded duration (ms)": item.total_duration_ms,
             "Unknown durations": item.unknown_duration_count}
            for item in metrics.stage_metrics
        ], hide_index=True, width="stretch")
        st.json(document["triage_result"]["stage_spans"], expanded=False)
    with st.expander("Decisions, evidence, and reviews"):
        st.json(document["triage_result"], expanded=False)
    if document["action_result"] is not None:
        with st.expander("Simulated action results"):
            st.json(document["action_result"], expanded=False)
    with st.expander("SOPs, configuration, and provenance"):
        st.caption("Snapshot SHA-256")
        st.code(snapshot.content_hash, language=None)
        st.json(document["experiment_input"], expanded=False)
    with st.expander("All recorded metrics"):
        st.json(document["metrics"], expanded=False)


def _evaluation_detail(evaluations: tuple[Evaluation, ...]) -> None:
    st.subheader("Saved evaluations")
    if not evaluations:
        st.caption("No expert-label evaluations are saved for this run.")
        return
    for evaluation in evaluations:
        label = evaluation.expert_label_ref
        st.caption(
            f"Label {label.artifact_id} v{label.version} · "
            f"{evaluation.evaluator_version} · {evaluation.evaluated_at}"
        )
        st.dataframe([
            {
                "Criterion": result.criterion,
                "Result": "Pass" if result.passed else "Fail",
                "Score": result.score if result.score is not None else "Not scored",
                "Details": result.details or "",
            }
            for result in evaluation.criteria
        ], hide_index=True, width="stretch", key=evaluation.evaluation_id)


def _comparison(store: SqliteRunStore, rows: tuple[RunSummary, ...]) -> None:
    st.header("Paired comparison")
    st.caption(
        "Select one run per architecture from this page. Shared scenario, SOP, mode, seed, "
        "and recorded controls must match. "
        "Changing the source, filters, or page clears the selection."
    )
    selected = st.multiselect("Run IDs", [row.run_id for row in rows], key="compare_runs")
    if len(selected) < 2:
        st.info("Select at least two runs to compare architectures.")
        return
    arms = [arm for arm in _ARM_LABELS if any(
        row.arm is arm and row.run_id in selected for row in rows
    )]
    if st.session_state.get("baseline") not in arms:
        st.session_state.pop("baseline", None)
    baseline = st.selectbox("Baseline", arms, format_func=_ARM_LABELS.get, key="baseline")
    try:
        report = compare_runs(
            store, (ComparisonPair("dashboard-pair", tuple(selected)),), baseline_arm=baseline,
        )
    except ComparisonError as error:
        st.error("These runs cannot form a paired comparison. Adjust the selection.")
        st.code(str(error), language=None)
        return
    _measurement_note(report.mode)
    st.caption(
        "One paired observation. Deltas are run minus baseline, not an architecture ranking."
    )
    st.dataframe([
        {
            "Architecture": _ARM_LABELS[item.arm],
            "Outcome": item.metrics.terminal_outcome,
            "Recorded time (ms)": item.metrics.total_latency_ms,
            "Time delta (ms)": _measurement(item.execution_latency_delta_ms),
            "Known cost (USD)": item.metrics.cost.total_known_cost_usd,
            "Known cost delta (USD)": item.known_cost_delta_usd,
            "Total cost delta (USD)": _measurement(item.total_cost_delta_usd),
            "Unknown charges": item.metrics.cost.unknown_charge_count,
            "Unknown durations": item.metrics.unknown_duration_count,
        } for item in report.comparisons
    ], hide_index=True, width="stretch", key="comparison_table")
    st.subheader("Enrichment and human effort")
    st.dataframe([
        {
            "Architecture": _ARM_LABELS[item.arm],
            "Enrichment calls": item.metrics.enrichment_call_count,
            "Cache hits": item.metrics.enrichment_cache_hit_count,
            "Enrichment failures": item.metrics.enrichment_failure_count,
            "Review requests": item.metrics.review_request_count,
            "Completed reviews": item.metrics.review_completed_count,
            "Modeled queue (ms)": item.metrics.human_queue_ms,
            "Modeled handling (ms)": item.metrics.human_handling_ms,
        } for item in report.comparisons
    ], hide_index=True, width="stretch")
    with st.expander("Comparison controls and provenance"):
        st.json(to_dict(report), expanded=False)


def _measurement(value: str | int | None) -> str:
    return "Unavailable" if value is None else str(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", default="data/soc_demo.sqlite3")
    main(parser.parse_args().database)
