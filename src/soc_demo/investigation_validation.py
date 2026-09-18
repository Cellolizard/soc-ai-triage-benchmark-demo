"""Reconcile saved human work and reconstruct delivered investigation evidence."""

from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from .domain import Case, ExperimentArm, ExperimentRun, SchemaError
from .experiment import AnalystCostModel
from .human_task_service import HumanTaskService
from .human_tasks import _duration, _identifier, _timestamp, subject_from_event
from .investigation import InvestigationConfig, InvestigationTrace, visible_investigation_case
from .metric_records import CostBreakdown
from .mcp import McpToolExecution, McpToolExecutionStatus, tool_output_for_attempt
from .models import ModelResponseStatus
from .trace import StageSpan


def restore_investigation_case(
    original: Case,
    run: ExperimentRun,
    investigation: InvestigationTrace,
    configuration: InvestigationConfig,
    spans: tuple[StageSpan, ...],
    cost: CostBreakdown,
    analyst_cost_model: AnalystCostModel,
    *,
    schema_version: int,
    model_requests: list[dict],
    model_responses: list[dict],
    failure: dict | None,
) -> Case:
    """Validate saved acquisition records without executing decision components."""
    if investigation.version != "investigation-runner-v1":
        raise SchemaError("saved investigation runner version is not supported")
    _identifier(investigation.component_version, "component_version")
    if investigation.configuration_ref != configuration.reference:
        raise SchemaError("saved investigation configuration does not match its reference")
    if schema_version == 3:
        if not configuration.mcp_tool_definitions:
            raise SchemaError("schema version 3 requires configured MCP tools")
        if run.arm is not ExperimentArm.LLM_ONLY:
            raise SchemaError("MCP investigations require the LLM_ONLY arm")
    elif configuration.mcp_tool_definitions or investigation.mcp_tool_executions:
        raise SchemaError("MCP investigation snapshots require schema version 3")
    if any(event.source_namespace == "human-task-simulator" for event in original.events):
        raise SchemaError("source scenarios cannot contain collected runtime evidence")

    tasks = investigation.task_results
    offsets = investigation.turn_offsets_ms
    if len(tasks) > configuration.max_human_tasks:
        raise SchemaError("saved investigation exceeds its task limit")
    if schema_version == 3:
        _validate_turns(investigation, offsets, model_requests, run)
    elif len(offsets) != len(tasks) + 1 or offsets[0] != 0:
        raise SchemaError("saved turns must start at zero and resume after each task")
    for offset in offsets:
        _duration(offset, "turn offset")
    end_offset = _offset(run.started_at, run.ended_at)
    if any(offset > end_offset for offset in offsets):
        raise SchemaError("saved turn extends beyond the recorded run")

    service = HumanTaskService(run.run_id, run.started_at, configuration.scripts)
    collected = ()
    request_ids = set()
    task_spans = []
    intervals = []
    for index, task in enumerate(tasks):
        request = task.request
        if request.request_id in request_ids:
            raise SchemaError("saved investigation repeats a task request")
        request_ids.add(request.request_id)
        if request.timeout_ms > configuration.max_task_timeout_ms:
            raise SchemaError("saved task exceeds the configured timeout limit")
        request_offset = _offset(run.started_at, request.requested_at)
        if schema_version == 3:
            matching_turns = tuple(
                turn for turn in investigation.turns
                if turn.task_request_id == request.request_id
            )
            if len(matching_turns) != 1:
                raise SchemaError("saved task must belong to exactly one investigation turn")
            turn_start = matching_turns[0].start_offset_ms
            turn_end = matching_turns[0].completion_offset_ms
        else:
            turn_start = offsets[index]
            turn_end = offsets[index + 1]
        if request_offset < turn_start or request_offset > turn_end:
            raise SchemaError("saved task request precedes its decision turn")
        case = visible_investigation_case(original, _at(run.started_at, turn_start), collected)
        if sum(subject_from_event(event) == request.subject for event in case.events) != 1:
            raise SchemaError("saved task subject was not available to the requesting turn")
        receipt = service.submit(request)
        expected = service.collect(receipt.task_id, service.scheduled_completion(receipt.task_id))
        _duration(task.handling_ms, "handling_ms")
        if task != expected:
            raise SchemaError("saved human work does not match its pinned script and request")
        completed_offset = _offset(run.started_at, task.completed_at)
        if completed_offset != turn_end:
            raise SchemaError("saved investigation must resume at task completion")
        intervals.append((request_offset, completed_offset))
        task_spans.extend(task.stage_spans)
        if task.evidence_event is not None:
            collected += (task.evidence_event,)

    recorded_task_spans = tuple(span for span in spans
                                if span.kind.startswith("human_task_")
                                or span.stage_id.startswith("human-task-"))
    if recorded_task_spans != tuple(task_spans):
        raise SchemaError("saved human-task stages do not match the shared run timeline")
    task_ids = {span.stage_id for span in task_spans}
    for span in spans:
        if span.stage_id not in task_ids and span.duration_ms and any(
            span.start_offset_ms < end and span.end_offset_ms > start for start, end in intervals
        ):
            raise SchemaError("saved serial investigation overlaps human work with other stages")

    _validate_labor(run, tasks, cost, analyst_cost_model)
    if schema_version == 3:
        _validate_mcp_executions(
            investigation.mcp_tool_executions, investigation.turns,
            configuration, run, spans, cost, model_requests, model_responses, failure,
        )
        enrichment_turns = tuple(
            (_at(run.started_at, turn.start_offset_ms),
             _at(run.started_at, turn.completion_offset_ms))
            for turn in investigation.turns
        )
        final_time = _at(run.started_at, investigation.turns[-1].start_offset_ms)
    else:
        enrichment_turns = None
        final_time = _at(run.started_at, offsets[-1])
    case = visible_investigation_case(original, final_time, collected)
    decision_end = min((request.requested_at for request in run.review_requests),
                       key=_timestamp, default=run.ended_at)
    records = (*run.decisions, *(judgment for decision in run.decisions
                                for judgment in decision.judgments), *run.action_proposals)
    if enrichment_turns is None:
        turn_ends = tuple(task.request.requested_at for task in tasks) + (decision_end,)
        enrichment_turns = tuple(
            (_at(run.started_at, offset), end) for offset, end in zip(offsets, turn_ends)
        )
    available_at = _validate_enrichment(run, enrichment_turns)
    for record in records:
        created_at = _timestamp(record.created_at)
        if not _timestamp(final_time) <= created_at <= _timestamp(decision_end):
            raise SchemaError("saved findings must belong to the final decision turn")
        for reference in record.evidence_refs:
            if reference.source_type == "enrichment" and reference.reference_id in available_at:
                if available_at[reference.reference_id] > created_at:
                    raise SchemaError("saved finding cites enrichment before collection")
    return case


def _validate_turns(investigation, offsets, model_requests, run):
    """Validate turn boundaries and their request and task links.

    Args:
        investigation: Reconstructed investigation trace.
        offsets: Recorded start offset for each decision turn.
        model_requests: Serialized model requests from the snapshot.
        run: Reconstructed experiment run.

    Raises:
        SchemaError: If turn boundaries or record ownership are inconsistent.
    """
    turns = investigation.turns
    if not turns or len(turns) != len(offsets) or offsets[0] != 0:
        raise SchemaError("saved turns must start at zero and match their offsets")
    if tuple(turn.turn_index for turn in turns) != tuple(range(len(turns))):
        raise SchemaError("saved turn indices must be contiguous")
    if tuple(turn.start_offset_ms for turn in turns) != offsets:
        raise SchemaError("saved turn starts do not match the recorded offsets")
    end_offset = _offset(run.started_at, run.ended_at)
    for index, turn in enumerate(turns):
        _duration(turn.start_offset_ms, "turn start offset")
        _duration(turn.completion_offset_ms, "turn completion offset")
        if turn.completion_offset_ms > end_offset:
            raise SchemaError("saved turn extends beyond the recorded run")
        if index and turn.start_offset_ms != turns[index - 1].completion_offset_ms:
            raise SchemaError("saved turns must resume at the prior turn completion")

    request_ids = tuple(request["call_id"] for request in model_requests)
    if len(request_ids) != len(set(request_ids)):
        raise SchemaError("saved model requests must have unique call IDs")
    recorded_ids = tuple(
        request_id for turn in turns for request_id in turn.model_request_ids
    )
    if len(recorded_ids) != len(set(recorded_ids)) or set(recorded_ids) != set(request_ids):
        raise SchemaError("saved model requests must belong to exactly one investigation turn")
    requests = {request["call_id"]: request for request in model_requests}
    for turn in turns:
        for request_id in turn.model_request_ids:
            request = requests[request_id]
            if request["run_id"] != run.run_id:
                raise SchemaError("saved model request belongs to a different run")
            request_offset = _offset(run.started_at, request["requested_at"])
            if not turn.start_offset_ms <= request_offset <= turn.completion_offset_ms:
                raise SchemaError("saved model request is outside its decision turn")

    task_ids = tuple(
        turn.task_request_id for turn in turns if turn.task_request_id is not None
    )
    saved_task_ids = tuple(task.request.request_id for task in investigation.task_results)
    if len(task_ids) != len(set(task_ids)) or set(task_ids) != set(saved_task_ids):
        raise SchemaError("saved human tasks must belong to exactly one investigation turn")
    task_turn_indices = tuple(
        next(turn.turn_index for turn in turns if turn.task_request_id == task_id)
        for task_id in saved_task_ids
    )
    if task_turn_indices != tuple(sorted(task_turn_indices)):
        raise SchemaError("saved human tasks must follow investigation turn order")


def _validate_mcp_executions(
    executions: tuple[McpToolExecution, ...],
    turns,
    configuration,
    run,
    spans,
    cost,
    model_requests,
    model_responses,
    failure,
) -> None:
    """Validate MCP calls against model responses, attempts, and stage spans.

    Args:
        executions: Saved MCP tool executions.
        turns: Validated investigation turns.
        configuration: Pinned investigation and tool configuration.
        run: Reconstructed experiment run.
        spans: Recorded timeline stages.
        cost: Recorded run cost breakdown.
        model_requests: Serialized model requests from the snapshot.
        model_responses: Serialized model responses from the snapshot.
        failure: Serialized terminal failure, if the run failed.

    Raises:
        SchemaError: If a call, result, attempt, cost, or timeline link is invalid.
    """
    if len(executions) > configuration.max_mcp_tool_calls:
        raise SchemaError("saved MCP executions exceed the configured call limit")
    requests = {request["call_id"]: request for request in model_requests}
    responses_by_id = {response["response_id"]: response for response in model_responses}
    if len(responses_by_id) != len(model_responses):
        raise SchemaError("saved model responses must have unique response IDs")
    response_call_ids = tuple(response["call_id"] for response in model_responses)
    if len(set(response_call_ids)) != len(model_responses):
        raise SchemaError("saved model responses must have unique request IDs")
    for response in model_responses:
        request = requests.get(response["call_id"])
        matching_turns = tuple(
            turn for turn in turns if response["call_id"] in turn.model_request_ids
        )
        if request is None or len(matching_turns) != 1:
            raise SchemaError("saved model response must match one investigation request")
        if request["provider"] != response["provider"] or request["model"] != response["model"]:
            raise SchemaError("saved model response changed its request provider or model")
        request_offset = _offset(run.started_at, request["requested_at"])
        response_offset = _offset(run.started_at, response["received_at"])
        turn = matching_turns[0]
        if not (
            turn.start_offset_ms <= request_offset <= response_offset
            <= turn.completion_offset_ms
        ):
            raise SchemaError("saved model response is outside its decision turn")
    definitions = {definition.name: definition for definition in configuration.mcp_tool_definitions}
    attempts = {attempt.attempt_id: attempt for attempt in run.enrichment_attempts}
    spans_by_id = {span.stage_id: span for span in spans}
    if len(spans_by_id) != len(spans):
        raise SchemaError("saved stage IDs must be unique")
    if tuple((item.turn_index, item.call_ordinal) for item in executions) != tuple(sorted(
        (item.turn_index, item.call_ordinal) for item in executions
    )):
        raise SchemaError("saved MCP executions must follow serial turn and call order")
    if any(
        previous.turn_index == current.turn_index
        and previous.end_offset_ms > current.start_offset_ms
        for previous, current in zip(executions, executions[1:])
    ):
        raise SchemaError("saved MCP executions must not overlap")

    execution_ids = tuple(item.tool_call.call_id for item in executions)
    if len(execution_ids) != len(set(execution_ids)):
        raise SchemaError("saved MCP call IDs must be unique")
    linked_attempt_ids = tuple(
        item.attempt_id for item in executions if item.attempt_id is not None
    )
    if len(linked_attempt_ids) != len(set(linked_attempt_ids)):
        raise SchemaError("saved MCP executions must not reuse enrichment attempts")
    execution_by_response: dict[str, list[McpToolExecution]] = {}
    attempt_cost = Decimal(0)

    for execution in executions:
        if execution.turn_index >= len(turns):
            raise SchemaError("saved MCP execution references an unknown turn")
        response = responses_by_id.get(execution.response_id)
        if response is None or response["status"] != ModelResponseStatus.REQUIRES_ACTION.value:
            raise SchemaError("saved MCP execution requires its issuing model response")
        request = requests.get(response["call_id"])
        if (
            request is None
            or response["call_id"] not in turns[execution.turn_index].model_request_ids
        ):
            raise SchemaError("saved MCP execution does not belong to its model turn")
        request_offset = _offset(run.started_at, request["requested_at"])
        response_offset = _offset(run.started_at, response["received_at"])
        if not (
            turns[execution.turn_index].start_offset_ms <= request_offset
            <= response_offset <= execution.start_offset_ms
            <= execution.end_offset_ms
            <= turns[execution.turn_index].completion_offset_ms
        ):
            raise SchemaError("saved MCP execution is outside its decision turn")
        tool_calls = response["tool_calls"]
        if execution.call_ordinal >= len(tool_calls):
            raise SchemaError("saved MCP execution references an unknown tool call")
        expected_call = tool_calls[execution.call_ordinal]
        actual_call = {
            "call_id": execution.tool_call.call_id,
            "name": execution.tool_call.name,
            "arguments": dict(execution.tool_call.arguments),
        }
        if actual_call != expected_call:
            raise SchemaError("saved MCP execution changed the model-requested call")
        definition = definitions.get(execution.tool_call.name)
        if definition is None:
            raise SchemaError("saved MCP execution references an unconfigured tool")
        target = execution.tool_call.arguments.get(definition.target_argument)
        if not isinstance(target, str) or not target.strip():
            raise SchemaError("saved MCP execution has no valid lookup target")

        stage = spans_by_id.get(f"mcp-{execution.tool_call.call_id}")
        if stage is None or stage.kind != "mcp_tool":
            raise SchemaError("saved MCP execution is missing its timeline stage")
        if (
            stage.start_offset_ms != execution.start_offset_ms
            or stage.duration_ms != execution.end_offset_ms - execution.start_offset_ms
        ):
            raise SchemaError("saved MCP execution timing differs from its timeline stage")
        if execution.status is McpToolExecutionStatus.FAILED:
            if (
                stage.record_ids != (execution.tool_call.call_id,)
                or execution.call_ordinal != len(execution_by_response.get(
                    execution.response_id, (),
                ))
            ):
                raise SchemaError("failed MCP execution does not match its stage record")
            if failure is None or failure["code"] != "mcp_tool_error":
                raise SchemaError("failed MCP execution requires a matching run failure")
        else:
            attempt = attempts.get(execution.attempt_id)
            if attempt is None:
                raise SchemaError("saved MCP execution references a missing enrichment attempt")
            if (
                stage.record_ids != (attempt.attempt_id,)
                or execution.output != tool_output_for_attempt(attempt)
                or attempt.provider != definition.provider
                or attempt.operation != definition.operation
                or attempt.target != target
                or _offset(run.started_at, attempt.attempted_at) != execution.start_offset_ms
                or attempt.simulated_latency_ms
                != execution.end_offset_ms - execution.start_offset_ms
            ):
                raise SchemaError("saved MCP result differs from its enrichment attempt")
            attempt_cost += Decimal(str(attempt.cost_usd or 0))
        execution_by_response.setdefault(execution.response_id, []).append(execution)

    mcp_stage_ids = {span.stage_id for span in spans if span.kind == "mcp_tool"}
    if mcp_stage_ids != {f"mcp-{call_id}" for call_id in execution_ids}:
        raise SchemaError("saved MCP timeline stages do not match the executed calls")
    if set(linked_attempt_ids) != set(attempts):
        raise SchemaError("saved enrichment attempts do not match MCP executions")
    if attempt_cost != Decimal(cost.enrichment_cost_usd):
        raise SchemaError("saved enrichment cost does not match MCP execution charges")
    if cost.unknown_charge_count < sum(
        attempt.cost_usd is None for attempt in run.enrichment_attempts
    ):
        raise SchemaError("saved cost omits unpriced MCP attempts")

    final_turn_index = len(turns) - 1
    allowed_terminal_codes = {
        "invalid_decision", "invalid_investigation_turn", "mcp_tool_error",
        "mcp_tool_limit", "mcp_tool_call_reused", "mcp_future_observation",
    }
    for response in model_responses:
        if response["status"] != ModelResponseStatus.REQUIRES_ACTION.value:
            continue
        response_id = response["response_id"]
        requested_calls = response["tool_calls"]
        completed = execution_by_response.get(response_id, [])
        if tuple(item.call_ordinal for item in completed) != tuple(range(len(completed))):
            raise SchemaError("saved MCP executions must be a prefix of the requested calls")
        for ordinal, execution in enumerate(completed):
            if execution.call_ordinal != ordinal:
                raise SchemaError("saved MCP executions changed call order")
        if len(completed) < len(requested_calls):
            if (
                failure is None or failure["code"] not in allowed_terminal_codes
                or not completed
                and response["call_id"] not in turns[final_turn_index].model_request_ids
                or completed and completed[0].turn_index != final_turn_index
            ):
                raise SchemaError("saved MCP execution omits a requested call")
        if completed:
            turn_index = completed[0].turn_index
            if any(item.turn_index != turn_index for item in completed):
                raise SchemaError("one model response cannot span multiple investigation turns")
            has_next_turn = turn_index + 1 < len(turns)
            if has_next_turn != all(item.released_to_model for item in completed):
                raise SchemaError("MCP release status does not match investigation resumption")
            if any(item.status is McpToolExecutionStatus.FAILED for item in completed):
                if completed[-1].status is not McpToolExecutionStatus.FAILED or has_next_turn:
                    raise SchemaError("failed MCP calls must terminate the investigation turn")
        elif (
            requested_calls
            and response["call_id"] not in turns[final_turn_index].model_request_ids
        ):
            raise SchemaError("unexecuted MCP calls must be in the final failed turn")

    expected_tools = tuple({
        "name": definition.name,
        "description": definition.description,
        "parameters": dict(definition.parameters),
    } for definition in configuration.mcp_tool_definitions)
    execution_history = tuple(
        item for item in executions if item.status is McpToolExecutionStatus.COMPLETED
    )
    for turn in turns:
        prior = tuple(item for item in execution_history if item.turn_index < turn.turn_index
                      and item.released_to_model)
        expected_results = tuple({
            "tool_call_id": item.tool_call.call_id,
            "tool_name": item.tool_call.name,
            "output": dict(item.output),
        } for item in prior)
        for request_id in turn.model_request_ids:
            request = requests[request_id]
            if tuple(request["tools"]) != expected_tools:
                raise SchemaError("saved model request changed its configured MCP tools")
            model_input = request["input"]
            if tuple(model_input.get("tool_results", ())) != expected_results:
                raise SchemaError("saved MCP results differ from resumed model context")
            expected_response_id = prior[-1].response_id if prior else None
            if model_input.get("previous_response_id") != expected_response_id:
                raise SchemaError("saved model continuation changed its prior response")

    for execution in executions:
        if execution.released_to_model and execution.turn_index == final_turn_index:
            raise SchemaError("released MCP results require a subsequent decision turn")


def _validate_enrichment(run, turns):
    intervals = tuple((_timestamp(start), _timestamp(end)) for start, end in turns)
    available_at = {}
    for attempt in run.enrichment_attempts:
        attempted = _timestamp(attempt.attempted_at)
        completed = attempted + timedelta(milliseconds=attempt.simulated_latency_ms)
        matching = tuple(index for index, (start, end) in enumerate(intervals)
                         if start <= attempted <= completed <= end)
        if not matching:
            raise SchemaError("saved enrichment must fit within a decision turn")
        if _timestamp(attempt.observed_at) > completed and not (
            run.terminal_outcome == "failed" and len(intervals) - 1 in matching
        ):
            raise SchemaError("saved enrichment exposes a future observation in a successful turn")
        available_at[attempt.attempt_id] = completed
    return available_at


def _validate_labor(run, tasks, cost, analyst_cost_model) -> None:
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        minimum = sum((Decimal(task.labor_cost_usd or "0") for task in tasks), Decimal(0))
        minimum += sum((analyst_cost_model.cost_for(
            request.analyst_tier, request.active_handling_time_ms,
        ) for request in run.review_requests), Decimal(0))
        if Decimal(cost.analyst_cost_usd) < minimum:
            raise SchemaError("saved labor total omits incurred human-task or review work")
    if cost.unknown_charge_count < sum(task.unknown_charge_count for task in tasks):
        raise SchemaError("saved costs omit unpriced human work")


def _offset(started_at: str, timestamp: str) -> int:
    delta = _timestamp(timestamp) - _timestamp(started_at)
    microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if microseconds < 0 or microseconds % 1000:
        raise SchemaError("saved investigation times require non-negative millisecond offsets")
    return microseconds // 1000


def _at(started_at: str, offset_ms: int) -> str:
    return (_timestamp(started_at) + timedelta(milliseconds=offset_ms)).isoformat()
