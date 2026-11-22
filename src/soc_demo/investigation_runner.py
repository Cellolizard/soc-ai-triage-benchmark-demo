"""Resume decisions after bounded human work releases new evidence."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from datetime import datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from .decision_contracts import DecisionContractError, validate_evidence_references
from .domain import Case, EnrichmentAccess, ExperimentArm, SchemaError
from .errors import WorkflowError
from .experiment import DecisionResult, ExperimentCost, ExperimentInput, _timestamp_at
from .failures import RunFailure
from .human_task_service import HumanTaskService
from .human_tasks import HumanTaskError, HumanTaskRequest, _timestamp, subject_from_event
from .investigation import (
    HumanTaskUpdate,
    InvestigationConfig,
    InvestigationContext,
    InvestigationTrace,
    InvestigationTurn,
    ResumableDecisionComponent,
    visible_investigation_case,
)
from .mcp import (
    McpToolExecution,
    McpToolExecutionStatus,
    McpToolResult,
    MockMcpServer,
)
from .trace import StageSpan


_WORK_FIELDS = (
    "enrichment_attempts", "stage_spans", "model_requests", "model_responses",
    "typesafe_requests", "typesafe_responses", "decision_calls",
)


def run_investigation(
    experiment_input: ExperimentInput,
    component: ResumableDecisionComponent,
    configuration: InvestigationConfig,
) -> tuple[DecisionResult, Case, InvestigationTrace]:
    """Execute serial acquisition turns while retaining all completed work."""
    if not isinstance(configuration, InvestigationConfig):
        raise WorkflowError("investigation must be an InvestigationConfig value")
    spec = experiment_input.spec
    if configuration.mcp_tool_definitions:
        if spec.configuration.arm is not ExperimentArm.LLM_ONLY:
            raise WorkflowError("MCP tools require the LLM_ONLY arm")
        access = spec.configuration.decision_access
        if (
            access.enrichment_access is not EnrichmentAccess.MCP_TOOLS
            or not access.mcp_tools_enabled
        ):
            raise WorkflowError("MCP tools are not enabled by decision access policy")
    if not callable(getattr(component, "advance", None)):
        raise WorkflowError("resumable components must implement advance")
    configuration = deepcopy(configuration)
    if any(event.source_namespace == "human-task-simulator"
           for event in experiment_input.scenario.case.events):
        raise WorkflowError("human-task-simulator is reserved for collected runtime evidence")
    service = HumanTaskService(spec.run_id, spec.started_at, configuration.scripts)
    mcp_server = None
    if configuration.mcp_tool_definitions:
        mcp_server = MockMcpServer(
            definitions=configuration.mcp_tool_definitions,
            enrichment_fixtures=experiment_input.scenario.enrichment_fixtures,
            fault_schedule=experiment_input.scenario.fault_schedule,
            cache_mode=spec.configuration.cache_mode,
            cache_seed=spec.cache_seed,
            cache_latency_ms=spec.cache_latency_ms,
            scenario_fingerprint=spec.scenario_ref.content_hash,
        )
    work = {name: () for name in _WORK_FIELDS}
    cost = ExperimentCost()
    task_results = []
    mcp_tool_results: list[McpToolResult] = []
    mcp_tool_executions: list[McpToolExecution] = []
    turns: list[InvestigationTurn] = []
    mcp_call_ids: set[str] = set()
    previous_model_response_id = None
    previous_model_call_id = None
    offsets = []
    elapsed_ms = 0
    version = "unversioned-component"
    active_turn_index = None
    active_turn_start = 0
    active_model_request_ids = ()
    active_task_request_id = None

    def close_turn():
        nonlocal active_turn_index
        if active_turn_index is None:
            return
        turns.append(InvestigationTurn(
            active_turn_index, active_turn_start, elapsed_ms,
            active_model_request_ids, active_task_request_id,
        ))
        active_turn_index = None

    def finish(result, case):
        close_turn()
        return result, case, InvestigationTrace(
            configuration.reference, tuple(task_results), tuple(offsets),
            component_version=result.component_version,
            turns=tuple(turns), mcp_tool_executions=tuple(mcp_tool_executions),
        )

    def fail(code, error, case, *, duration_known=True):
        span = StageSpan(
            f"investigation-stop-{len(offsets)}", "investigation_failure", elapsed_ms, 0,
        )
        result = DecisionResult(
            decision=None, **{**work, "stage_spans": work["stage_spans"] + (span,)},
            cost=cost if duration_known else replace(
                cost, unknown_charge_count=cost.unknown_charge_count + 1,
            ),
            completion_offset_ms=elapsed_ms, component_version=version,
            failure=RunFailure(span.stage_id, code, type(error).__name__, duration_known),
        )
        return finish(result, case)

    while True:
        active_turn_index = len(offsets)
        active_turn_start = elapsed_ms
        active_model_request_ids = ()
        active_task_request_id = None
        logical_time = _timestamp_at(spec.started_at, elapsed_ms)
        case = visible_investigation_case(
            experiment_input.scenario.case, logical_time,
            tuple(task.evidence_event for task in task_results if task.evidence_event is not None),
        )
        context = InvestigationContext(
            spec.run_id, spec.started_at, logical_time, elapsed_ms, len(offsets), case,
            tuple(HumanTaskUpdate(
                task.task_id, task.request.request_id, task.status,
                task.completed_at, task.error_code,
            ) for task in task_results),
            work["enrichment_attempts"], experiment_input.sop_bundle,
            experiment_input.decision_contract,
            mcp_tool_definitions=configuration.mcp_tool_definitions,
            mcp_tool_results=tuple(mcp_tool_results),
            previous_model_response_id=previous_model_response_id,
            previous_model_call_id=previous_model_call_id,
        )
        offsets.append(elapsed_ms)
        try:
            step = deepcopy(component.advance(deepcopy(context)))
        except Exception as error:
            return fail("investigation_component_error", error, case, duration_known=False)
        if isinstance(step, DecisionResult):
            active_model_request_ids = tuple(
                request.call_id for request in step.model_requests
            )
        try:
            _validate_turn(step, elapsed_ms, spec.started_at, spec.run_id, work)
            if len(offsets) > 1 and step.component_version != version:
                raise WorkflowError("component version changed during investigation")
        except WorkflowError as error:
            return fail("invalid_investigation_turn", error, case, duration_known=False)
        version = step.component_version
        elapsed_ms = step.completion_offset_ms
        work = {name: work[name] + tuple(getattr(step, name)) for name in _WORK_FIELDS}
        cost = _add_costs(cost, step.cost)
        if step.mcp_tool_calls:
            if mcp_server is None:
                return fail("mcp_tools_disabled", WorkflowError(), case)
            call_ids = tuple(call.call_id for call in step.mcp_tool_calls)
            if len(mcp_tool_results) + len(call_ids) > configuration.max_mcp_tool_calls:
                return fail("mcp_tool_limit", WorkflowError(), case)
            if len(set(call_ids)) != len(call_ids) or mcp_call_ids.intersection(call_ids):
                return fail("mcp_tool_call_reused", WorkflowError(), case)
            issuing_response = step.model_responses[-1]
            previous_model_response_id = issuing_response.response_id
            previous_model_call_id = issuing_response.call_id
            execution_start = len(mcp_tool_executions)
            for call_ordinal, tool_call in enumerate(step.mcp_tool_calls):
                call_start = elapsed_ms
                try:
                    result = mcp_server.call(
                        spec.run_id,
                        tool_call,
                        _timestamp_at(spec.started_at, elapsed_ms),
                    )
                except SchemaError as error:
                    span = StageSpan(
                        f"mcp-{tool_call.call_id}", "mcp_tool", call_start, 0,
                        (tool_call.call_id,),
                    )
                    work["stage_spans"] += (span,)
                    mcp_tool_executions.append(McpToolExecution(
                        previous_model_response_id, active_turn_index, call_ordinal,
                        call_start, call_start, tool_call, McpToolExecutionStatus.FAILED,
                        error_code="tool_execution_failed",
                        model_call_id=previous_model_call_id,
                    ))
                    return fail("mcp_tool_error", error, case)
                mcp_call_ids.add(tool_call.call_id)
                attempt = result.enrichment_attempt
                work["enrichment_attempts"] += (attempt,)
                work["stage_spans"] += (StageSpan(
                    f"mcp-{tool_call.call_id}", "mcp_tool", call_start,
                    attempt.simulated_latency_ms, (attempt.attempt_id,),
                ),)
                amount = "0" if attempt.cost_usd is None else _decimal_string(
                    Decimal(str(attempt.cost_usd))
                )
                cost = _add_costs(cost, ExperimentCost(
                    enrichment_cost_usd=amount,
                    unknown_charge_count=int(attempt.cost_usd is None),
                ))
                elapsed_ms += attempt.simulated_latency_ms
                mcp_tool_executions.append(McpToolExecution(
                    previous_model_response_id, active_turn_index, call_ordinal,
                    call_start, elapsed_ms, tool_call, McpToolExecutionStatus.COMPLETED,
                    output=result.output, attempt_id=attempt.attempt_id,
                    model_call_id=previous_model_call_id,
                ))
                if _source_time(attempt.observed_at) > _source_time(
                    _timestamp_at(spec.started_at, elapsed_ms)
                ):
                    return fail("mcp_future_observation", WorkflowError(), case)
                mcp_tool_results.append(result)
            for index in range(execution_start, len(mcp_tool_executions)):
                mcp_tool_executions[index] = replace(
                    mcp_tool_executions[index], released_to_model=True,
                )
            close_turn()
            continue
        if step.human_task is None:
            result = replace(step, **work, cost=cost)
            if result.failure is None:
                try:
                    validate_evidence_references(
                        result.decision, case, result.enrichment_attempts, result.action_proposals,
                    )
                    _validate_citation_times(result)
                except DecisionContractError as error:
                    return fail("invalid_decision", error, case)
            return finish(result, case)

        intent = step.human_task
        if len(task_results) >= configuration.max_human_tasks:
            return fail("human_task_limit", WorkflowError(), case)
        if intent.timeout_ms > configuration.max_task_timeout_ms:
            return fail("human_task_timeout_limit", WorkflowError(), case)
        if intent.request_id in {task.request.request_id for task in task_results}:
            return fail("human_task_request_reused", WorkflowError(), case)
        if sum(subject_from_event(event) == intent.subject for event in case.events) != 1:
            return fail("human_task_subject_unavailable", WorkflowError(), case)
        request = HumanTaskRequest(
            intent.request_id, spec.run_id, intent.task_type, intent.subject, intent.requester_id,
            _timestamp_at(spec.started_at, elapsed_ms), intent.timeout_ms, intent.reason,
        )
        try:
            receipt = service.submit(request)
            wake_at = service.scheduled_completion(receipt.task_id)
            task = service.collect(receipt.task_id, wake_at)
        except HumanTaskError as error:
            return fail("human_task_configuration_error", error, case)
        task_results.append(task)
        active_task_request_id = task.request.request_id
        elapsed_ms = _offset(spec.started_at, task.completed_at)
        work["stage_spans"] += task.stage_spans
        cost = _add_costs(cost, ExperimentCost(
            analyst_cost_usd=task.labor_cost_usd or "0",
            unknown_charge_count=task.unknown_charge_count,
        ))
        close_turn()


def _validate_turn(step, offset_ms, started_at, run_id, work) -> None:
    if not isinstance(step, DecisionResult):
        raise WorkflowError("advance must return a DecisionResult value")
    if step.completion_offset_ms < offset_ms:
        raise WorkflowError("decision turns must not move time backwards")
    try:
        start_time = _source_time(_timestamp_at(started_at, offset_ms))
        end_time = _source_time(_timestamp_at(started_at, step.completion_offset_ms))
    except OverflowError as error:
        raise WorkflowError("turn completion exceeds the supported timestamp range") from error
    if any(span.start_offset_ms < offset_ms for span in step.stage_spans):
        raise WorkflowError("decision stages must start within their turn")
    for name, attribute in (
        ("stage_spans", "stage_id"), ("enrichment_attempts", "attempt_id"),
        ("model_requests", "call_id"), ("typesafe_requests", "call_id"),
        ("model_responses", "call_id"), ("typesafe_responses", "call_id"),
    ):
        records = work[name] + tuple(getattr(step, name))
        ids = [getattr(record, attribute) for record in records]
        if len(set(ids)) != len(ids):
            raise WorkflowError("turns must report new work with unique record IDs")
    if any(span.stage_id.startswith(("investigation-", "human-task-"))
           or span.stage_id == "decision-contract-validation"
           for span in step.stage_spans):
        raise WorkflowError("component stage ID is reserved for the runner")
    records = (*step.action_proposals,
               *((step.decision, *step.decision.judgments) if step.decision else ()))
    for record in records:
        if not start_time <= _source_time(record.created_at) <= end_time:
            raise WorkflowError("decision, judgment, and proposal timestamps must match their turn")
    for attempt in step.enrichment_attempts:
        attempted = _source_time(attempt.attempted_at)
        try:
            completed = attempted + timedelta(milliseconds=attempt.simulated_latency_ms)
        except OverflowError as error:
            raise WorkflowError("enrichment completion exceeds the timestamp range") from error
        if not start_time <= attempted <= completed <= end_time:
            raise WorkflowError("enrichment work must fall within its turn")
        if _source_time(attempt.observed_at) > completed and step.failure is None:
            raise WorkflowError("enrichment must not expose future observations")
    for prefix in ("model", "typesafe"):
        requests = {request.call_id: request for request in getattr(step, f"{prefix}_requests")}
        for request in requests.values():
            if request.run_id != run_id or not (
                start_time <= _source_time(request.requested_at) <= end_time
            ):
                raise WorkflowError("provider requests must belong to the current run and turn")
        for response in getattr(step, f"{prefix}_responses"):
            request = requests.get(response.call_id)
            if request is None or not (
                _source_time(request.requested_at) <= _source_time(response.received_at) <= end_time
            ):
                raise WorkflowError("provider responses must follow a request within their turn")


def _validate_citation_times(result: DecisionResult) -> None:
    available_at = {attempt.attempt_id: _source_time(attempt.attempted_at)
                    + timedelta(milliseconds=attempt.simulated_latency_ms)
                    for attempt in result.enrichment_attempts}
    for record in (result.decision, *result.decision.judgments, *result.action_proposals):
        for ref in record.evidence_refs:
            if ref.source_type == "enrichment" and (
                available_at[ref.reference_id] > _source_time(record.created_at)
            ):
                raise DecisionContractError("cited enrichment must be available before the finding")


def _source_time(timestamp: str) -> datetime:
    return datetime.fromisoformat(timestamp.replace("Z", "+00:00"))


def _offset(started_at: str, timestamp: str) -> int:
    delta = _timestamp(timestamp) - _timestamp(started_at)
    return (delta.days * 86_400 + delta.seconds) * 1000 + delta.microseconds // 1000


def _add_costs(left: ExperimentCost, right: ExperimentCost) -> ExperimentCost:
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        values = {item.name: format(Decimal(getattr(left, item.name))
                                   + Decimal(getattr(right, item.name)), "f")
                  for item in fields(ExperimentCost)
                  if item.name not in {"unknown_charge_count", "decision_model_costs"}}
        decision_costs = {
            service: format(Decimal(left.decision_model_costs.get(service, "0"))
                            + Decimal(right.decision_model_costs.get(service, "0")), "f")
            for service in left.decision_model_costs.keys() | right.decision_model_costs.keys()
        }
    return ExperimentCost(
        **values, decision_model_costs=decision_costs,
        unknown_charge_count=left.unknown_charge_count + right.unknown_charge_count,
    )


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"
