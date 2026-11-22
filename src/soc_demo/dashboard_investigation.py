"""Display saved investigation findings, human work, and collected evidence."""

from typing import Any

import streamlit as st

from .decision_presentation import SERVICE_LABELS


def render_investigation(document: dict[str, Any], *, snapshot_hash: str) -> None:
    """Inspect recorded results without acquiring evidence or changing the snapshot."""
    triage = document["triage_result"]
    investigation = triage.get("investigation")
    _render_decision_activity(triage, snapshot_hash)
    if investigation is None:
        _render_typesafe_activity(triage, snapshot_hash)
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

    _render_model_activity(triage, investigation, snapshot_hash)
    _render_typesafe_activity(triage, snapshot_hash)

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


def _render_typesafe_activity(triage: dict[str, Any], snapshot_hash: str) -> None:
    """Display recorded TypeSafe calls and their typed answers by turn."""
    requests = triage.get("typesafe_requests", [])
    if not requests:
        return
    responses_by_call = {
        response["call_id"]: response for response in triage.get("typesafe_responses", [])
    }
    spans = tuple(
        span for span in triage.get("stage_spans", []) if span["kind"] == "typesafe_call"
    )
    failure = triage.get("failure")
    rows = []
    for index, request in enumerate(requests):
        call_id = request["call_id"]
        response = responses_by_call.get(call_id)
        stage = next(
            (span for span in spans if span["stage_id"].startswith(f"{call_id}-")),
            None,
        )
        failed_stage = failure is not None and stage is not None and (
            failure["stage_id"] == stage["stage_id"]
        )
        latency = (
            str(stage["duration_ms"])
            if stage is not None and not (failed_stage and not failure["duration_known"])
            else "Unavailable"
        )
        questions = request.get("questions", {})
        answers = response.get("answers", {}) if response is not None else {}
        usage = response.get("usage", {}) if response is not None else {}
        call_number = _typesafe_turn_number(call_id, index)
        rows.append({
            "Turn": call_number,
            "Model": request["model"],
            "Questions": len(questions),
            "Recorded answers": f"{len(answers)} / {len(questions)}",
            "Answer summary": _answer_summary(answers),
            "Tokens (input/output)": (
                f"{usage['input_tokens']} / {usage['output_tokens']}"
                if response is not None else "Unavailable"
            ),
            "Latency (ms)": latency,
            "Status": "Complete" if response is not None else "No valid response",
        })

    st.subheader("TypeSafe activity")
    st.caption(
        "Typed answers are assessment outputs, not action authority. Missing responses and "
        "unknown latency remain unavailable."
    )
    st.dataframe(rows, hide_index=True, width="stretch", key=f"typesafe_turns_{snapshot_hash}")
    with st.expander("TypeSafe turn details"):
        selected = st.selectbox(
            "TypeSafe turn",
            range(len(requests)),
            format_func=lambda index: (
                f"Turn {_typesafe_turn_number(requests[index]['call_id'], index)}: "
                f"{requests[index]['call_id']}"
            ),
            key=f"typesafe_turn_{snapshot_hash}",
        )
        request = requests[selected]
        call_id = request["call_id"]
        stage = next(
            (span for span in spans if span["stage_id"].startswith(f"{call_id}-")),
            None,
        )
        st.json({
            "request": request,
            "response": responses_by_call.get(call_id),
            "stage": stage,
        }, expanded=False)


def _render_decision_activity(triage: dict[str, Any], snapshot_hash: str) -> None:
    """Display each recorded decision service call and its available measurements."""
    calls = triage.get("decision_calls", [])
    if not calls:
        return
    rows = []
    for call in calls:
        request = call["request"]
        response = call["response"]
        failure = call["failure"]
        usage = response.get("usage") if response is not None else None
        answers = response.get("answers", {}) if response is not None else {}
        rows.append({
            "Call": request["call_id"],
            "Service": SERVICE_LABELS.get(request["service"], request["service"]),
            "Requested model": request["requested_model"],
            "Reported model": _available(response.get("reported_model") if response else None),
            "Provider response ID": _available(
                response.get("provider_response_id") if response else None
            ),
            "Recorded answers": f"{len(answers)} / {len(request['questions'])}",
            "Answer summary": _answer_summary(answers),
            "Tokens (input/output)": (
                f"{_available(usage.get('input_tokens'))} / {_available(usage.get('output_tokens'))}"
                if usage is not None else "Unavailable"
            ),
            "Latency (ms)": (
                "Unavailable" if failure and not failure["duration_known"]
                else str(call["stage_span"]["duration_ms"])
            ),
            "Known cost (USD)": call["cost_usd"],
            "Charge coverage": "Unknown charge" if call["unknown_charge"] else "Priced",
            "Status": (
                "No valid response" if response is None else "Failed" if failure else "Complete"
            ),
        })
    st.subheader("Decision model activity")
    st.dataframe(rows, hide_index=True, width="stretch", key=f"decision_calls_{snapshot_hash}")
    with st.expander("Decision call details"):
        selected = st.selectbox(
            "Decision call", range(len(calls)),
            format_func=lambda index: (
                f"{rows[index]['Service']} · {rows[index]['Call']}"
            ),
            key=f"decision_call_{snapshot_hash}",
        )
        st.json(calls[selected], expanded=False)


def _available(value):
    return "Unavailable" if value is None else str(value)


def _answer_summary(answers: dict[str, Any]) -> str:
    """Return compact primitive values for the TypeSafe activity table."""
    values = []
    for question_id, answer in answers.items():
        answer_value = next(
            (answer[key] for key in ("noul", "choice", "score") if key in answer),
            "Unavailable",
        )
        values.append(f"{question_id}={answer_value}")
    return "; ".join(values) if values else "Unavailable"


def _typesafe_turn_number(call_id: str, fallback_index: int) -> int:
    """Return the one-based investigation turn encoded by an assessment call ID."""
    suffix = call_id.rpartition("-")[2]
    return int(suffix) + 1 if suffix.isdigit() else fallback_index + 1


def _duration(task: dict[str, Any], kind: str) -> int:
    return sum(span["duration_ms"] for span in task["stage_spans"] if span["kind"] == kind)


def _render_model_activity(
    triage: dict[str, Any], investigation: dict[str, Any], snapshot_hash: str,
) -> None:
    turns = investigation.get("turns", [])
    executions = investigation.get("mcp_tool_executions", [])
    turns = [turn for turn in turns if turn["model_request_ids"]]
    if not turns and not executions:
        return

    requests = triage.get("model_requests", [])
    responses = triage.get("model_responses", [])
    requests_by_id = {request["call_id"]: request for request in requests}
    responses_by_id = {response["call_id"]: response for response in responses}
    executions_by_turn: dict[int, list[dict[str, Any]]] = {}
    for execution in executions:
        executions_by_turn.setdefault(execution["turn_index"], []).append(execution)

    st.subheader("Model and MCP activity")
    st.caption(
        "Each turn shows what the model requested, which mock tool calls completed, "
        "and whether their results were released to a later turn."
    )
    st.dataframe([
        _turn_row(turn, executions_by_turn, responses_by_id)
        for turn in turns
    ], hide_index=True, width="stretch", key=f"model_mcp_turns_{snapshot_hash}")

    with st.expander("Model and MCP turn details"):
        selected = st.selectbox(
            "Model turn",
            range(len(turns)),
            format_func=lambda index: f"Turn {turns[index]['turn_index'] + 1}",
            key=f"model_mcp_turn_{snapshot_hash}",
        )
        turn = turns[selected]
        request_ids = turn["model_request_ids"]
        st.json({
            "turn": turn,
            "model_requests": [requests_by_id[request_id] for request_id in request_ids
                               if request_id in requests_by_id],
            "model_responses": [responses_by_id[request_id] for request_id in request_ids
                                if request_id in responses_by_id],
            "mcp_tool_executions": executions_by_turn.get(turn["turn_index"], []),
        }, expanded=False)


def _turn_row(
    turn: dict[str, Any],
    executions_by_turn: dict[int, list[dict[str, Any]]],
    responses_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    request_ids = turn["model_request_ids"]
    calls = [
        call
        for request_id in request_ids
        for call in responses_by_id.get(request_id, {}).get("tool_calls", [])
    ]
    executions = executions_by_turn.get(turn["turn_index"], [])
    return {
        "Turn": turn["turn_index"] + 1,
        "Model requests": ", ".join(request_ids),
        "Requested tools": ", ".join(call["name"] for call in calls) or "—",
        "Completed calls": sum(item["status"] == "completed" for item in executions),
        "Failed calls": sum(item["status"] == "failed" for item in executions),
        "Released results": sum(item["released_to_model"] for item in executions),
        "Started (ms)": turn["start_offset_ms"],
        "Completed (ms)": turn["completion_offset_ms"],
    }
