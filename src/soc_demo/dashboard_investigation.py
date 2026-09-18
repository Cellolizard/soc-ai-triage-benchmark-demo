"""Display saved investigation findings, human work, and collected evidence."""

from typing import Any

import streamlit as st


def render_investigation(document: dict[str, Any], *, snapshot_hash: str) -> None:
    """Inspect recorded results without acquiring evidence or changing the snapshot."""
    triage = document["triage_result"]
    investigation = triage.get("investigation")
    if investigation is None:
        return
    st.header("Investigation")
    st.caption("Collection status is not an instruction finding or an action approval.")
    judgments = [item for decision in triage["experiment_run"]["decisions"]
                 for item in decision["judgments"]]
    if judgments:
        st.subheader("Case findings")
        st.dataframe([
            {"Question": item["question_id"], "Finding": item["value"]}
            for item in judgments
        ], hide_index=True, width="stretch", key="investigation_findings")
    else:
        st.info("No final findings were recorded.")

    findings = [
        {"Question": judgment["question_id"], "Source": item["source_namespace"],
         "Event": item["event_id"], "Finding": item["value"], "Reason": item["reason"]}
        for judgment in judgments for item in judgment.get("event_findings", [])
    ]
    if findings:
        st.subheader("Event findings")
        st.dataframe(findings, hide_index=True, width="stretch", key="instruction_findings")

    st.subheader("Human tasks")
    tasks = investigation["task_results"]
    if tasks:
        st.dataframe([
            {"Task": index + 1, "Collection status": task["status"],
             "Queue (ms)": _duration(task, "human_task_queue"),
             "Handling (ms)": task["handling_ms"],
             "External wait (ms)": _duration(task, "human_task_wait"),
             "Labor (USD)": (task["labor_cost_usd"]
                             if task["labor_cost_usd"] is not None else "Unavailable")}
            for index, task in enumerate(tasks)
        ], hide_index=True, width="stretch", key="investigation_tasks")
        st.caption(
            "Only active handling incurs labor cost. Task handling excludes analyst reviews; "
            "the run totals include both."
        )
        with st.expander("Task record"):
            selected = st.selectbox(
                "Human task", range(len(tasks)),
                format_func=lambda index: (
                    f"{index + 1}: {tasks[index]['request']['task_type']} "
                    f"({tasks[index]['status']})"
                ),
                key=f"investigation_task_{snapshot_hash}",
            )
            task = tasks[selected]
            if task["evidence_event"] is None:
                st.info("This task produced no collected evidence.")
            st.json(task, expanded=False)
    else:
        st.info("No human-task results were recorded.")
    with st.expander("Acquisition configuration"):
        st.caption("Private synthetic scripts are experiment inputs, not collected evidence.")
        st.json(document["investigation_config"], expanded=False)


def _duration(task: dict[str, Any], kind: str) -> int:
    return sum(span["duration_ms"] for span in task["stage_spans"] if span["kind"] == kind)
