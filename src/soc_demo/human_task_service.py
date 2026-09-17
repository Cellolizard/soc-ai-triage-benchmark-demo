"""Schedule synthetic human work and release evidence on a logical clock."""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta, timezone

from .domain import ArtifactRef, Event, to_dict
from .human_tasks import (
    HumanTaskError,
    HumanTaskPhaseKind,
    HumanTaskReceipt,
    HumanTaskRequest,
    HumanTaskResult,
    HumanTaskScript,
    HumanTaskStatus,
    HumanTaskSubject,
    _fingerprint,
    _identifier,
    _timestamp,
)
from .trace import StageSpan


class HumanTaskService:
    """Simulate one run's human evidence tasks without contacting external systems.

    The orchestrator owns the clock and scripts. Decision components receive
    receipts and released observations, never the service or its private scripts.
    """

    version = "human-task-service-v1"

    def __init__(self, run_id: str, started_at: str, scripts: tuple[HumanTaskScript, ...]) -> None:
        _identifier(run_id, "run_id")
        self._run_id = run_id
        self._started_at = _timestamp(started_at)
        self._scripts: dict[tuple[str, HumanTaskSubject], HumanTaskScript] = {}
        self._tasks: dict[str, HumanTaskResult] = {}
        self._requests: dict[str, tuple[str, HumanTaskReceipt]] = {}
        try:
            scripts = tuple(scripts)
        except TypeError as error:
            raise HumanTaskError("scripts must be iterable") from error
        for script in scripts:
            if not isinstance(script, HumanTaskScript):
                raise HumanTaskError("scripts must contain HumanTaskScript values")
            key = (script.task_type, script.subject)
            if key in self._scripts:
                raise HumanTaskError("scripts must not repeat a task type and subject")
            self._scripts[key] = deepcopy(script)

    def submit(self, request: HumanTaskRequest) -> HumanTaskReceipt:
        """Acknowledge exact retries without scheduling duplicate work."""
        if not isinstance(request, HumanTaskRequest):
            raise HumanTaskError("request must be a HumanTaskRequest value")
        if request.run_id != self._run_id:
            raise HumanTaskError("request belongs to a different run")
        offset_ms = self._offset(request.requested_at)
        fingerprint = _fingerprint(request)
        previous = self._requests.get(request.request_id)
        if previous is not None:
            if previous[0] != fingerprint:
                raise HumanTaskError("request ID was reused with different inputs")
            return deepcopy(previous[1])
        script = self._scripts.get((request.task_type, request.subject))
        if script is None:
            raise HumanTaskError("no script matches the task type and bound subject")
        task_id = f"human-task-{fingerprint}"
        receipt = HumanTaskReceipt(
            task_id, request, self._at(offset_ms + request.timeout_ms),
        )
        result = self._complete(task_id, request, script, offset_ms)
        self._tasks[task_id] = result
        self._requests[request.request_id] = (fingerprint, receipt)
        return deepcopy(receipt)

    def collect(self, task_id: str, as_of: str) -> HumanTaskResult | None:
        """Return terminal work only at or after its completion; earlier polls return None."""
        result = self._tasks.get(task_id)
        if result is None:
            raise HumanTaskError("task ID is unknown to this run")
        cutoff = _timestamp(as_of)
        if cutoff < _timestamp(result.request.requested_at):
            raise HumanTaskError("collection cannot precede the request")
        if cutoff < _timestamp(result.completed_at):
            return None
        return deepcopy(result)

    def scheduled_completion(self, task_id: str) -> str:
        """Return the next wake time to the trusted scheduler, never a decision component."""
        result = self._tasks.get(task_id)
        if result is None:
            raise HumanTaskError("task ID is unknown to this run")
        return result.completed_at

    def _complete(
        self, task_id: str, request: HumanTaskRequest, script: HumanTaskScript, offset_ms: int,
    ) -> HumanTaskResult:
        planned_ms = sum(phase.duration_ms for phase in script.phases)
        duration_ms = min(planned_ms, request.timeout_ms)
        timed_out = planned_ms > request.timeout_ms
        status = HumanTaskStatus.TIMED_OUT if timed_out else script.outcome
        error_code = "timeout" if timed_out else script.error_code
        spans = []
        consumed_ms = 0
        handling_ms = 0
        for index, phase in enumerate(script.phases):
            if consumed_ms >= duration_ms:
                break
            elapsed_ms = min(phase.duration_ms, duration_ms - consumed_ms)
            spans.append(StageSpan(
                f"{task_id}-phase-{index}", phase.kind.value, offset_ms + consumed_ms,
                elapsed_ms, (task_id,),
            ))
            if phase.kind is HumanTaskPhaseKind.HANDLING:
                handling_ms += elapsed_ms
            consumed_ms += elapsed_ms
        completed_at = self._at(offset_ms + duration_ms)
        evidence = None
        if status is HumanTaskStatus.COMPLETED:
            evidence = Event(
                f"{task_id}-evidence", "human-task-simulator", "human_evidence_collected",
                completed_at, {
                    "task_id": task_id,
                    "task_type": request.task_type,
                    "subject": to_dict(request.subject),
                    "worker_id": script.worker_id,
                    "observation": deepcopy(script.observation),
                },
            )
        return HumanTaskResult(
            task_id, self.version, request,
            ArtifactRef(script.script_id, script.version, _fingerprint(script)),
            script.worker_id, script.labor_rate, status, completed_at, tuple(spans), handling_ms,
            script.labor_rate.cost_for(handling_ms), evidence, error_code,
        )

    def _offset(self, timestamp: str) -> int:
        delta = _timestamp(timestamp) - self._started_at
        microseconds = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
        if microseconds < 0 or microseconds % 1000:
            raise HumanTaskError("request time must be a non-negative millisecond offset")
        return microseconds // 1000

    def _at(self, offset_ms: int) -> str:
        try:
            return (self._started_at.astimezone(timezone.utc)
                    + timedelta(milliseconds=offset_ms)).isoformat()
        except OverflowError as error:
            raise HumanTaskError("task time exceeds the supported timestamp range") from error
