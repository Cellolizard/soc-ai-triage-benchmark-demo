"""Execute authorized actions through deterministic simulators."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

from .actions import (
    ActionExecutionError,
    ActionExecutionInput,
    ActionExecutionResult,
    ActionExecutionSpec,
    ActionInvocation,
    AuditEvent,
    AuthorizationContext,
    AuthorizationDecision,
    EffectState,
    ExecutionStatus,
    SimulatedActionResult,
    _copy_json_mapping,
    _require_identifier,
    _require_nonnegative_integer,
    _require_positive_integer,
    _require_text,
    _require_timestamp,
)
from .approvals import ApprovalRecord, check_role_approvals
from .domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionProposal,
    ArtifactRef,
    ExperimentRun,
    ReviewOutcome,
    ReviewRequest,
    to_dict,
    to_json,
)
from .reviews import ReviewBinding, ReviewChain
from .trace import StageSpan
from .experiment import TriageResult


def execution_input_from_triage(
    result: TriageResult,
    *,
    approval_records: tuple[ApprovalRecord, ...] = (),
) -> ActionExecutionInput:
    """Attach trusted approval fixtures without inferring authority from triage."""
    if not isinstance(result, TriageResult):
        raise ActionExecutionError("result must be a TriageResult value")
    grouped: dict[str, list[tuple[int, ReviewBinding]]] = {}
    for binding in result.review_bindings:
        if binding.chain_id is None or binding.sequence_index is None:
            raise ActionExecutionError("workflow review bindings require explicit chain metadata")
        grouped.setdefault(binding.chain_id, []).append((binding.sequence_index, binding))

    chains: list[ReviewChain] = []
    for chain_id, entries in grouped.items():
        entries.sort(key=lambda item: item[0])
        indexes = tuple(index for index, _ in entries)
        if indexes != tuple(range(len(entries))):
            raise ActionExecutionError(f"review chain {chain_id} has noncontiguous indexes")
        chains.append(ReviewChain(chain_id, tuple(binding.request_id for _, binding in entries)))
    triage_offset = max(
        (span.end_offset_ms for span in result.stage_spans),
        default=0,
    )
    return ActionExecutionInput(
        experiment_run=deepcopy(result.experiment_run),
        review_bindings=deepcopy(result.review_bindings),
        review_chains=tuple(chains),
        triage_completion_offset_ms=triage_offset,
        approval_records=approval_records,
    )


def execution_input_from_workflow(result: TriageResult) -> ActionExecutionInput:
    """Create an action input from a triage result through the legacy name."""
    return execution_input_from_triage(result)


@dataclass(slots=True)
class ActionExecutionService:
    """Executes authorized actions through a deterministic simulator."""

    _executions: dict[str, tuple[str, ActionExecutionResult]] = field(default_factory=dict)

    def execute(
        self,
        spec: ActionExecutionSpec,
        inputs: ActionExecutionInput,
    ) -> ActionExecutionResult:
        """Execute each proposal in the supplied order."""
        _validate_execution_inputs(spec, inputs)
        fingerprint = _execution_fingerprint(spec, inputs)
        previous = self._executions.get(spec.execution_id)
        if previous is not None:
            if previous[0] != fingerprint:
                raise ActionExecutionError("execution ID was reused with different inputs")
            return deepcopy(previous[1])

        result = _execute_once(spec, inputs)
        self._executions[spec.execution_id] = (fingerprint, deepcopy(result))
        return deepcopy(result)


def _execute_once(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
) -> ActionExecutionResult:
    proposals = {
        proposal.proposal_id: proposal
        for proposal in inputs.experiment_run.action_proposals
    }
    review_by_id = {
        request.request_id: request for request in inputs.experiment_run.review_requests
    }
    binding_by_id = {binding.request_id: binding for binding in inputs.review_bindings}
    chain_by_request = {
        request_id: chain
        for chain in inputs.review_chains
        for request_id in chain.request_ids
    }
    action_attempts: list[ActionAttempt] = []
    authorization_decisions: list[AuthorizationDecision] = []
    stage_spans: list[StageSpan] = []
    audit_events: list[AuditEvent] = []
    proposal_statuses: list[tuple[str, ActionAttemptStatus]] = []
    elapsed_ms = inputs.triage_completion_offset_ms
    stopped = False

    for proposal_id in spec.proposal_ids:
        proposal = proposals[proposal_id]
        if stopped:
            skipped, event, span = _skipped_action(
                spec,
                inputs,
                proposal,
                elapsed_ms,
                "previous action failure stopped execution",
            )
            action_attempts.append(skipped)
            audit_events.append(event)
            stage_spans.append(span)
            proposal_statuses.append((proposal_id, ActionAttemptStatus.SKIPPED))
            continue

        proposal_attempts, proposal_auth, proposal_spans, proposal_events, elapsed_ms, status = (
            _execute_proposal(
                spec,
                inputs,
                proposal,
                review_by_id,
                binding_by_id,
                chain_by_request,
                elapsed_ms,
            )
        )
        action_attempts.extend(proposal_attempts)
        authorization_decisions.extend(proposal_auth)
        stage_spans.extend(proposal_spans)
        audit_events.extend(proposal_events)
        proposal_statuses.append((proposal_id, status))
        if status in {ActionAttemptStatus.FAILED, ActionAttemptStatus.BLOCKED}:
            stopped = not spec.continue_after_failure

    status = _aggregate_status(proposal_statuses)
    ended_at = _timestamp_at(inputs.experiment_run.started_at, elapsed_ms)
    audit_events.append(
        _audit_event(
            spec,
            inputs.experiment_run.run_id,
            None,
            ended_at,
            "execution_completed",
            f"action execution completed with status {status.value}",
            tuple(attempt.attempt_id for attempt in action_attempts),
            {"status": status.value},
            "execution-completed",
        )
    )
    updated_run = replace(
        inputs.experiment_run,
        action_attempts=tuple(action_attempts),
        ended_at=ended_at,
        terminal_outcome=status.value,
    )
    return ActionExecutionResult(
        execution_id=spec.execution_id,
        experiment_run=updated_run,
        action_attempts=tuple(action_attempts),
        authorization_decisions=tuple(authorization_decisions),
        stage_spans=tuple(stage_spans),
        audit_events=tuple(audit_events),
        proposal_statuses=tuple(proposal_statuses),
        status=status,
        ended_at=ended_at,
        role_approval_policy=spec.role_approval_policy,
        approval_records=inputs.approval_records,
    )


def _execute_proposal(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
    proposal: ActionProposal,
    review_by_id: Mapping[str, ReviewRequest],
    binding_by_id: Mapping[str, ReviewBinding],
    chain_by_request: Mapping[str, ReviewChain],
    elapsed_ms: int,
) -> tuple[
    list[ActionAttempt],
    list[AuthorizationDecision],
    list[StageSpan],
    list[AuditEvent],
    int,
    ActionAttemptStatus,
]:
    action_attempts: list[ActionAttempt] = []
    authorization_decisions: list[AuthorizationDecision] = []
    stage_spans: list[StageSpan] = []
    audit_events: list[AuditEvent] = []
    last_failure: ActionAttempt | None = None
    operation_key = _stable_id(spec.execution_id, proposal.proposal_id, "operation")

    for invocation_number in range(1, spec.max_attempts + 1):
        logical_time = _timestamp_at(inputs.experiment_run.started_at, elapsed_ms)
        context = AuthorizationContext(
            execution_id=spec.execution_id,
            experiment_run=deepcopy(inputs.experiment_run),
            proposal=deepcopy(proposal),
            review_bindings=deepcopy(inputs.review_bindings),
            review_chains=deepcopy(inputs.review_chains),
            logical_time=logical_time,
            invocation_number=invocation_number,
        )
        policy_decision = spec.action_policy.authorize(context)
        if not isinstance(policy_decision, AuthorizationDecision):
            raise ActionExecutionError("action_policy.authorize must return AuthorizationDecision")
        decision = _enforce_authorization(
            spec,
            inputs,
            proposal,
            policy_decision,
            review_by_id,
            binding_by_id,
            chain_by_request,
            logical_time,
            invocation_number,
        )
        decision = replace(
            decision,
            authorization_id=_stable_id(
                spec.execution_id,
                proposal.proposal_id,
                "authorization",
                str(invocation_number),
            ),
        )
        authorization_decisions.append(decision)
        stage_spans.append(
            StageSpan(
                stage_id=f"{decision.authorization_id}-stage",
                kind="authorization",
                start_offset_ms=elapsed_ms,
                duration_ms=0,
                record_ids=(decision.authorization_id,),
            )
        )
        audit_events.append(
            _audit_event(
                spec,
                inputs.experiment_run.run_id,
                proposal.proposal_id,
                logical_time,
                "authorization_decided",
                decision.reason_code,
                (decision.authorization_id, *decision.approval_record_ids),
                {
                    "allowed": decision.allowed,
                    "effective_risk": decision.effective_risk.value,
                    "role_approval_policy_version": (
                        spec.role_approval_policy.version if spec.role_approval_policy else None
                    ),
                },
                f"authorization-{proposal.proposal_id}-{invocation_number}",
            )
        )
        if not decision.allowed:
            blocked = _blocked_action(
                spec,
                inputs.experiment_run.run_id,
                proposal,
                decision,
                logical_time,
                invocation_number,
            )
            action_attempts.append(blocked)
            audit_events.append(
                _audit_event(
                    spec,
                    inputs.experiment_run.run_id,
                    proposal.proposal_id,
                    logical_time,
                    "action_blocked",
                    decision.reason_code,
                    (blocked.attempt_id, decision.authorization_id),
                    {"status": ActionAttemptStatus.BLOCKED.value},
                    f"blocked-{proposal.proposal_id}-{invocation_number}",
                )
            )
            return (
                action_attempts,
                authorization_decisions,
                stage_spans,
                audit_events,
                elapsed_ms,
                ActionAttemptStatus.BLOCKED,
            )

        remaining_ms = _remaining_budget(spec.total_budget_ms, elapsed_ms)
        if remaining_ms is not None and remaining_ms <= 0:
            skipped, event, span = _skipped_action(
                spec,
                inputs,
                proposal,
                elapsed_ms,
                "action duration budget was exhausted",
                invocation_number,
            )
            action_attempts.append(skipped)
            audit_events.append(event)
            stage_spans.append(span)
            return (
                action_attempts,
                authorization_decisions,
                stage_spans,
                audit_events,
                elapsed_ms,
                ActionAttemptStatus.SKIPPED,
            )

        timeout_ms = spec.timeout_ms
        if remaining_ms is not None:
            timeout_ms = min(timeout_ms, remaining_ms)
        invocation = ActionInvocation(
            execution_id=spec.execution_id,
            proposal=deepcopy(proposal),
            invocation_number=invocation_number,
            operation_key=operation_key,
            attempted_at=logical_time,
            timeout_ms=timeout_ms,
        )
        audit_events.append(
            _audit_event(
                spec,
                inputs.experiment_run.run_id,
                proposal.proposal_id,
                logical_time,
                "action_invocation_started",
                "simulated action dispatch started",
                (decision.authorization_id,),
                {
                    "invocation_number": invocation_number,
                    "operation_key": operation_key,
                    "timeout_ms": timeout_ms,
                },
                f"invocation-started-{proposal.proposal_id}-{invocation_number}",
            )
        )
        result = spec.simulator.simulate(invocation)
        if not isinstance(result, SimulatedActionResult):
            raise ActionExecutionError("simulator.simulate must return SimulatedActionResult")
        timed_out = result.modeled_latency_ms > timeout_ms
        elapsed_duration = min(result.modeled_latency_ms, timeout_ms)
        if timed_out:
            attempt_status = ActionAttemptStatus.FAILED
            error_code = "timeout"
        elif result.status is ActionAttemptStatus.FAILED:
            attempt_status = ActionAttemptStatus.FAILED
            error_code = result.error_code or "action_failed"
        else:
            attempt_status = ActionAttemptStatus.EXECUTED
            error_code = None
        attempt_id = _stable_id(
            spec.execution_id,
            proposal.proposal_id,
            "attempt",
            str(invocation_number),
        )
        attempt = ActionAttempt(
            attempt_id=attempt_id,
            proposal_id=proposal.proposal_id,
            status=attempt_status,
            attempted_at=logical_time,
            simulated=True,
            simulated_latency_ms=elapsed_duration,
            actual_latency_ms=None,
            result=_action_result_envelope(
                spec,
                result,
                invocation,
                decision,
                timed_out,
            ),
            error_code=error_code,
        )
        action_attempts.append(attempt)
        stage_spans.append(
            StageSpan(
                stage_id=f"{attempt_id}-stage",
                kind="action_invocation",
                start_offset_ms=elapsed_ms,
                duration_ms=elapsed_duration,
                record_ids=(attempt_id,),
            )
        )
        audit_events.append(
            _audit_event(
                spec,
                inputs.experiment_run.run_id,
                proposal.proposal_id,
                logical_time,
                "action_invocation_completed",
                error_code or "action completed",
                (attempt_id, decision.authorization_id),
                {
                    "status": attempt_status.value,
                    "effect_state": result.effect_state.value,
                    "timed_out": timed_out,
                },
                f"invocation-{proposal.proposal_id}-{invocation_number}",
            )
        )
        elapsed_ms += elapsed_duration
        if attempt_status is ActionAttemptStatus.EXECUTED:
            return (
                action_attempts,
                authorization_decisions,
                stage_spans,
                audit_events,
                elapsed_ms,
                attempt_status,
            )
        last_failure = attempt
        if invocation_number >= spec.max_attempts:
            break
        if error_code not in spec.retryable_error_codes:
            break
        if result.effect_state is not EffectState.NOT_APPLIED:
            audit_events.append(
                _audit_event(
                    spec,
                    inputs.experiment_run.run_id,
                    proposal.proposal_id,
                    _timestamp_at(inputs.experiment_run.started_at, elapsed_ms),
                    "retry_not_scheduled",
                    "action effect is applied or unknown",
                    (last_failure.attempt_id,),
                    {"effect_state": result.effect_state.value},
                    f"retry-not-scheduled-{proposal.proposal_id}-{invocation_number}",
                )
            )
            break
        backoff_ms = spec.retry_backoff_ms[invocation_number - 1]
        remaining_after_backoff = _remaining_budget(spec.total_budget_ms, elapsed_ms)
        if remaining_after_backoff is not None and remaining_after_backoff <= backoff_ms:
            audit_events.append(
                _audit_event(
                    spec,
                    inputs.experiment_run.run_id,
                    proposal.proposal_id,
                    _timestamp_at(inputs.experiment_run.started_at, elapsed_ms),
                    "retry_not_scheduled",
                    "action duration budget could not accommodate the retry",
                    (last_failure.attempt_id,),
                    {"backoff_ms": backoff_ms},
                    f"retry-not-scheduled-{proposal.proposal_id}-{invocation_number}",
                )
            )
            break
        stage_spans.append(
            StageSpan(
                stage_id=_stable_id(
                    spec.execution_id,
                    proposal.proposal_id,
                    "backoff",
                    str(invocation_number),
                ),
                kind="retry_backoff",
                start_offset_ms=elapsed_ms,
                duration_ms=backoff_ms,
                record_ids=(last_failure.attempt_id,),
            )
        )
        audit_events.append(
            _audit_event(
                spec,
                inputs.experiment_run.run_id,
                proposal.proposal_id,
                _timestamp_at(inputs.experiment_run.started_at, elapsed_ms),
                "retry_scheduled",
                "retryable action failure",
                (last_failure.attempt_id,),
                {"backoff_ms": backoff_ms, "next_invocation_number": invocation_number + 1},
                f"retry-scheduled-{proposal.proposal_id}-{invocation_number}",
            )
        )
        elapsed_ms += backoff_ms

    if last_failure is None:
        raise ActionExecutionError("action execution ended without a result")
    return (
        action_attempts,
        authorization_decisions,
        stage_spans,
        audit_events,
        elapsed_ms,
        ActionAttemptStatus.FAILED,
    )


def _enforce_authorization(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
    proposal: ActionProposal,
    decision: AuthorizationDecision,
    review_by_id: Mapping[str, ReviewRequest],
    binding_by_id: Mapping[str, ReviewBinding],
    chain_by_request: Mapping[str, ReviewChain],
    logical_time: str,
    invocation_number: int,
) -> AuthorizationDecision:
    decision = replace(decision, approval_record_ids=())
    if not decision.allowed:
        return decision
    for requirement_ref in decision.required_requirement_refs:
        if not any(
            requirement_ref in binding_by_id[review_id].requirement_refs
            and proposal.proposal_id in binding_by_id[review_id].proposal_ids
            for review_id in decision.qualifying_review_ids
            if review_id in binding_by_id
        ):
            return replace(decision, allowed=False, reason_code="required_approval_missing")
    for review_id in decision.qualifying_review_ids:
        request = review_by_id.get(review_id)
        if request is None:
            return replace(decision, allowed=False, reason_code="approval_not_found")
        if not _is_terminal_approval(request, chain_by_request, review_by_id):
            return replace(decision, allowed=False, reason_code="approval_not_terminal")
        if _timestamp_at(request.resolution.resolved_at, 0) > _timestamp_at(logical_time, 0):
            return replace(decision, allowed=False, reason_code="approval_is_future_dated")
        binding = binding_by_id.get(review_id)
        if binding is None or proposal.proposal_id not in binding.proposal_ids:
            return replace(decision, allowed=False, reason_code="approval_not_bound_to_proposal")
    if spec.role_approval_policy is not None:
        check = check_role_approvals(
            spec.role_approval_policy, inputs.experiment_run.run_id, proposal,
            inputs.approval_records, logical_time,
        )
        decision = replace(
            decision,
            allowed=check.allowed,
            reason_code=decision.reason_code if check.allowed else check.reason_code,
            approval_record_ids=check.approval_ids,
        )
    return decision


def _is_terminal_approval(
    request: ReviewRequest,
    chain_by_request: Mapping[str, ReviewChain],
    review_by_id: Mapping[str, ReviewRequest],
) -> bool:
    chain = chain_by_request.get(request.request_id)
    if chain is None:
        return False
    terminal: ReviewRequest | None = None
    for request_id in chain.request_ids:
        candidate = review_by_id[request_id]
        if candidate.resolution is None:
            return False
        if candidate.resolution.outcome is ReviewOutcome.ESCALATED:
            continue
        terminal = candidate
        break
    return (
        terminal is not None
        and terminal.request_id == request.request_id
        and terminal.resolution.outcome is ReviewOutcome.APPROVED
    )


def _blocked_action(
    spec: ActionExecutionSpec,
    run_id: str,
    proposal: ActionProposal,
    decision: AuthorizationDecision,
    logical_time: str,
    invocation_number: int,
) -> ActionAttempt:
    return ActionAttempt(
        attempt_id=_stable_id(
            spec.execution_id,
            proposal.proposal_id,
            "blocked",
            str(invocation_number),
        ),
        proposal_id=proposal.proposal_id,
        status=ActionAttemptStatus.BLOCKED,
        attempted_at=logical_time,
        simulated=True,
        simulated_latency_ms=0,
        result={
            "execution_id": spec.execution_id,
            "authorization_id": decision.authorization_id,
            "invocation_number": invocation_number,
            "operation_key": _stable_id(spec.execution_id, proposal.proposal_id, "operation"),
            "reason_code": decision.reason_code,
        },
        error_code=decision.reason_code,
    )


def _skipped_action(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
    proposal: ActionProposal,
    elapsed_ms: int,
    reason: str,
    invocation_number: int = 0,
) -> tuple[ActionAttempt, AuditEvent, StageSpan]:
    attempted_at = _timestamp_at(inputs.experiment_run.started_at, elapsed_ms)
    attempt_id = _stable_id(
        spec.execution_id,
        proposal.proposal_id,
        "skipped",
        str(invocation_number),
    )
    attempt = ActionAttempt(
        attempt_id=attempt_id,
        proposal_id=proposal.proposal_id,
        status=ActionAttemptStatus.SKIPPED,
        attempted_at=attempted_at,
        simulated=True,
        simulated_latency_ms=0,
        result={
            "execution_id": spec.execution_id,
            "invocation_number": invocation_number,
            "operation_key": _stable_id(spec.execution_id, proposal.proposal_id, "operation"),
            "reason": reason,
        },
    )
    event = _audit_event(
        spec,
        inputs.experiment_run.run_id,
        proposal.proposal_id,
        attempted_at,
        "action_skipped",
        reason,
        (attempt_id,),
        {"status": ActionAttemptStatus.SKIPPED.value},
        f"skipped-{proposal.proposal_id}-{invocation_number}",
    )
    span = StageSpan(
        stage_id=f"{attempt_id}-stage",
        kind="action_skipped",
        start_offset_ms=elapsed_ms,
        duration_ms=0,
        record_ids=(attempt_id,),
    )
    return attempt, event, span


def _action_result_envelope(
    spec: ActionExecutionSpec,
    result: SimulatedActionResult,
    invocation: ActionInvocation,
    decision: AuthorizationDecision,
    timed_out: bool,
) -> dict[str, Any]:
    envelope = _copy_json_mapping(result.result, "result")
    envelope.update(
        {
            "execution_id": spec.execution_id,
            "authorization_id": decision.authorization_id,
            "invocation_number": invocation.invocation_number,
            "operation_key": invocation.operation_key,
            "effect_state": result.effect_state.value,
            "simulator_status": result.status.value,
            "timed_out": timed_out,
            "timeout_ms": invocation.timeout_ms,
        }
    )
    return envelope


def _audit_event(
    spec: ActionExecutionSpec,
    run_id: str,
    proposal_id: str | None,
    occurred_at: str,
    event_type: str,
    reason: str,
    related_record_ids: tuple[str, ...],
    details: Mapping[str, Any],
    semantic_key: str,
) -> AuditEvent:
    return AuditEvent(
        event_id=_stable_id(spec.execution_id, "audit", semantic_key),
        event_type=event_type,
        execution_id=spec.execution_id,
        run_id=run_id,
        proposal_id=proposal_id,
        occurred_at=occurred_at,
        reason=reason,
        policy_version=spec.policy_version,
        related_record_ids=related_record_ids,
        details=details,
    )


def _aggregate_status(
    proposal_statuses: list[tuple[str, ActionAttemptStatus]],
) -> ExecutionStatus:
    if not proposal_statuses:
        return ExecutionStatus.COMPLETED
    statuses = {status for _, status in proposal_statuses}
    if statuses == {ActionAttemptStatus.EXECUTED}:
        return ExecutionStatus.COMPLETED
    if statuses == {ActionAttemptStatus.BLOCKED}:
        return ExecutionStatus.BLOCKED
    if statuses == {ActionAttemptStatus.FAILED}:
        return ExecutionStatus.FAILED
    if statuses == {ActionAttemptStatus.SKIPPED}:
        return ExecutionStatus.SKIPPED
    return ExecutionStatus.PARTIAL


def _validate_execution_inputs(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
) -> None:
    if not isinstance(spec, ActionExecutionSpec):
        raise ActionExecutionError("spec must be an ActionExecutionSpec value")
    if not isinstance(inputs, ActionExecutionInput):
        raise ActionExecutionError("inputs must be an ActionExecutionInput value")
    if inputs.approval_records and spec.role_approval_policy is None:
        raise ActionExecutionError("approval records require a role approval policy")
    proposal_ids = tuple(
        proposal.proposal_id for proposal in inputs.experiment_run.action_proposals
    )
    if set(spec.proposal_ids) != set(proposal_ids):
        raise ActionExecutionError("spec proposal_ids must match the experiment proposals")


def _execution_fingerprint(
    spec: ActionExecutionSpec,
    inputs: ActionExecutionInput,
) -> str:
    value = {
        "version": "action-execution-fingerprint-v1",
        "run": json.loads(to_json(inputs.experiment_run)),
        "bindings": [
            {
                "request_id": binding.request_id,
                "proposal_ids": list(binding.proposal_ids),
                "requirement_refs": [
                    {
                        "artifact_id": reference.artifact_id,
                        "version": reference.version,
                        "content_hash": reference.content_hash,
                    }
                    for reference in binding.requirement_refs
                ],
                "chain_id": binding.chain_id,
                "sequence_index": binding.sequence_index,
            }
            for binding in inputs.review_bindings
        ],
        "chains": [
            {"chain_id": chain.chain_id, "request_ids": list(chain.request_ids)}
            for chain in inputs.review_chains
        ],
        "triage_completion_offset_ms": inputs.triage_completion_offset_ms,
        "spec": {
            "policy_version": spec.policy_version,
            "simulator_version": spec.simulator_version,
            "proposal_ids": list(spec.proposal_ids),
            "timeout_ms": spec.timeout_ms,
            "max_attempts": spec.max_attempts,
            "retryable_error_codes": list(spec.retryable_error_codes),
            "retry_backoff_ms": list(spec.retry_backoff_ms),
            "total_budget_ms": spec.total_budget_ms,
            "continue_after_failure": spec.continue_after_failure,
        },
    }
    if spec.role_approval_policy is not None:
        value["role_approval_policy"] = to_dict(spec.role_approval_policy)
        value["approval_records"] = [to_dict(record) for record in inputs.approval_records]
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _stable_id(*parts: str) -> str:
    value = json.dumps(["action-id-v1", *parts], separators=(",", ":"), ensure_ascii=True)
    return f"action-{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _remaining_budget(total_budget_ms: int | None, elapsed_ms: int) -> int | None:
    if total_budget_ms is None:
        return None
    return total_budget_ms - elapsed_ms


def _timestamp_at(value: str, offset_ms: int) -> str:
    _require_timestamp(value, "timestamp")
    _require_nonnegative_integer(offset_ms, "offset_ms")
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()
