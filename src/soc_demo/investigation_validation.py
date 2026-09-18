"""Reconcile saved human work and reconstruct delivered investigation evidence."""

from datetime import timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from .domain import Case, ExperimentRun, SchemaError
from .experiment import AnalystCostModel
from .human_task_service import HumanTaskService
from .human_tasks import _duration, _identifier, _timestamp, subject_from_event
from .investigation import InvestigationConfig, InvestigationTrace, visible_investigation_case
from .metric_records import CostBreakdown
from .trace import StageSpan


def restore_investigation_case(
    original: Case,
    run: ExperimentRun,
    investigation: InvestigationTrace,
    configuration: InvestigationConfig,
    spans: tuple[StageSpan, ...],
    cost: CostBreakdown,
    analyst_cost_model: AnalystCostModel,
) -> Case:
    """Validate saved acquisition records without executing decision components."""
    if investigation.version != "investigation-runner-v1":
        raise SchemaError("saved investigation runner version is not supported")
    _identifier(investigation.component_version, "component_version")
    if investigation.configuration_ref != configuration.reference:
        raise SchemaError("saved investigation configuration does not match its reference")
    if configuration.mcp_tool_definitions:
        raise SchemaError("MCP investigation snapshots are not supported by this schema")
    if any(event.source_namespace == "human-task-simulator" for event in original.events):
        raise SchemaError("source scenarios cannot contain collected runtime evidence")

    tasks = investigation.task_results
    offsets = investigation.turn_offsets_ms
    if len(tasks) > configuration.max_human_tasks:
        raise SchemaError("saved investigation exceeds its task limit")
    if len(offsets) != len(tasks) + 1 or offsets[0] != 0:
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
        if request_offset < offsets[index]:
            raise SchemaError("saved task request precedes its decision turn")
        case = visible_investigation_case(original, _at(run.started_at, offsets[index]), collected)
        if sum(subject_from_event(event) == request.subject for event in case.events) != 1:
            raise SchemaError("saved task subject was not available to the requesting turn")
        receipt = service.submit(request)
        expected = service.collect(receipt.task_id, service.scheduled_completion(receipt.task_id))
        _duration(task.handling_ms, "handling_ms")
        if task != expected:
            raise SchemaError("saved human work does not match its pinned script and request")
        completed_offset = _offset(run.started_at, task.completed_at)
        if completed_offset != offsets[index + 1]:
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
    final_time = _at(run.started_at, offsets[-1])
    case = visible_investigation_case(original, final_time, collected)
    decision_end = min((request.requested_at for request in run.review_requests),
                       key=_timestamp, default=run.ended_at)
    records = (*run.decisions, *(judgment for decision in run.decisions
                                for judgment in decision.judgments), *run.action_proposals)
    turn_ends = tuple(task.request.requested_at for task in tasks) + (decision_end,)
    turns = tuple((_at(run.started_at, offset), end) for offset, end in zip(offsets, turn_ends))
    available_at = _validate_enrichment(run, turns)
    for record in records:
        created_at = _timestamp(record.created_at)
        if not _timestamp(final_time) <= created_at <= _timestamp(decision_end):
            raise SchemaError("saved findings must belong to the final decision turn")
        for reference in record.evidence_refs:
            if reference.source_type == "enrichment" and reference.reference_id in available_at:
                if available_at[reference.reference_id] > created_at:
                    raise SchemaError("saved finding cites enrichment before collection")
    return case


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
