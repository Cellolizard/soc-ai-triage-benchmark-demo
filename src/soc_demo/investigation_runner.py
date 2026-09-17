"""Resume decisions after bounded human work releases new evidence."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields, replace
from datetime import datetime, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from .decision_contracts import DecisionContractError, validate_evidence_references
from .domain import Case, Event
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
    ResumableDecisionComponent,
)
from .trace import StageSpan


_WORK_FIELDS = (
    "enrichment_attempts", "stage_spans", "model_requests", "model_responses",
    "typesafe_requests", "typesafe_responses",
)


def run_investigation(
    experiment_input: ExperimentInput,
    component: ResumableDecisionComponent,
    configuration: InvestigationConfig,
) -> tuple[DecisionResult, Case, InvestigationTrace]:
    """Execute serial acquisition turns while retaining all completed work."""
    if not isinstance(configuration, InvestigationConfig):
        raise WorkflowError("investigation must be an InvestigationConfig value")
    if not callable(getattr(component, "advance", None)):
        raise WorkflowError("resumable components must implement advance")
    configuration = deepcopy(configuration)
    spec = experiment_input.spec
    if any(event.source_namespace == "human-task-simulator"
           for event in experiment_input.scenario.case.events):
        raise WorkflowError("human-task-simulator is reserved for collected runtime evidence")
    service = HumanTaskService(spec.run_id, spec.started_at, configuration.scripts)
    work = {name: () for name in _WORK_FIELDS}
    cost = ExperimentCost()
    task_results = []
    offsets = []
    elapsed_ms = 0
    version = "unversioned-component"

    def finish(result, case):
        return result, case, InvestigationTrace(
            configuration.reference, tuple(task_results), tuple(offsets),
            component_version=result.component_version,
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
        logical_time = _timestamp_at(spec.started_at, elapsed_ms)
        case = _visible_case(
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
        )
        offsets.append(elapsed_ms)
        try:
            step = deepcopy(component.advance(deepcopy(context)))
        except Exception as error:
            return fail("investigation_component_error", error, case, duration_known=False)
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
        elapsed_ms = _offset(spec.started_at, task.completed_at)
        work["stage_spans"] += task.stage_spans
        cost = _add_costs(cost, ExperimentCost(
            analyst_cost_usd=task.labor_cost_usd or "0",
            unknown_charge_count=task.unknown_charge_count,
        ))


def _visible_case(original: Case, as_of: str, collected: tuple[Event, ...]) -> Case:
    cutoff = _source_time(as_of)
    if _source_time(original.opened_at) > cutoff:
        raise WorkflowError("investigation cannot begin before the case opens")
    events = tuple(event for event in original.events if _source_time(event.occurred_at) <= cutoff)
    event_keys = {(event.source_namespace, event.event_id) for event in events}
    alerts = tuple(replace(
        alert, event_ids=tuple(event_id for event_id in alert.event_ids
                               if (alert.source_namespace, event_id) in event_keys),
    ) for alert in original.alerts if _source_time(alert.created_at) <= cutoff)
    if not alerts:
        raise WorkflowError("investigation requires an alert available at its start")
    if any((event.source_namespace, event.event_id) in event_keys for event in collected):
        raise WorkflowError("collected evidence conflicts with an existing event")
    visible_entity_keys = {(alert.source_namespace, entity_id)
                           for alert in alerts for entity_id in alert.entity_ids}
    all_alert_entity_keys = {(alert.source_namespace, entity_id)
                            for alert in original.alerts for entity_id in alert.entity_ids}
    entities = tuple(entity for entity in original.entities
                     if (entity.source_namespace, entity.entity_id) in visible_entity_keys
                     or (entity.source_namespace, entity.entity_id) not in all_alert_entity_keys)
    return deepcopy(replace(original, alerts=alerts, events=events + collected, entities=entities))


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
                  for item in fields(ExperimentCost) if item.name != "unknown_charge_count"}
    return ExperimentCost(
        **values, unknown_charge_count=left.unknown_charge_count + right.unknown_charge_count,
    )
