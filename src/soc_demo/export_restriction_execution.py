"""Record approval work, fresh scope lookups, and simulated export containment."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from .action_gates.export_restriction import _time
from .action_gates.export_restriction_release import (
    EXPORT_RESTRICTION_RELEASE_POLICY_VERSION, ExportRestrictionReleaseActionPolicy,
    evaluate_export_restriction_release,
)
from .actions import ActionExecutionService, ActionExecutionSpec, execution_input_from_triage
from .approval_simulation import ApprovalSimulationPlan, record_pending_approval_simulation
from .approvals import check_role_approvals
from .domain import ActionGateOutcome, CacheMode
from .enrichment import EnrichmentRequest, EnrichmentProviderResult
from .enrichment_mock import MockEnrichmentProvider
from .enrichment_service import EnrichmentService
from .enrichment_plan import PrecomputedEnrichmentResult, _decimal_string, _timestamp_at
from .experiment import ExperimentCost, ExperimentInput
from .scenario_execution import CorpusRun
from .trace import StageSpan


class _RequestTimeObservedProvider:
    """Observe the modeled registry response when the release lookup starts."""

    def __init__(self, provider: MockEnrichmentProvider) -> None:
        self._provider = provider

    def lookup(self, request: EnrichmentRequest) -> EnrichmentProviderResult:
        """Preserve the fixture response and faults with a fresh observation time."""
        return replace(self._provider.lookup(request), observed_at=request.requested_at)


def _run_release_check(
    experiment_input: ExperimentInput, target: str, requested_at: str, start_offset_ms: int,
) -> PrecomputedEnrichmentResult:
    scenario = experiment_input.scenario
    fixtures = tuple(f for f in scenario.enrichment_fixtures
                     if (f.provider, f.operation, f.target) ==
                     ("Frontier Data Access Registry", "export_scope_release_check", target))
    if len(fixtures) != 1:
        return PrecomputedEnrichmentResult((), {}, (), ExperimentCost(), start_offset_ms)
    service = EnrichmentService(
        _RequestTimeObservedProvider(MockEnrichmentProvider(
            scenario.enrichment_fixtures, fault_schedule=scenario.fault_schedule)),
        cache_mode=CacheMode.COLD,
        scenario_fingerprint=experiment_input.spec.scenario_ref.content_hash,
        provider_version="export-release-check-v1",
    )
    stage_id = "export-scope-release-check"
    attempt = service.lookup(EnrichmentRequest(
        experiment_input.spec.run_id, stage_id, fixtures[0].provider, fixtures[0].operation,
        target, requested_at, fixture_id=fixtures[0].fixture_id,
    ))
    span = StageSpan(stage_id, "enrichment", start_offset_ms, attempt.simulated_latency_ms,
                     (attempt.attempt_id,))
    cost = ExperimentCost(enrichment_cost_usd=_decimal_string(Decimal(str(attempt.cost_usd or 0))),
                          unknown_charge_count=int(attempt.cost_usd is None))
    return PrecomputedEnrichmentResult((attempt,), {stage_id: attempt}, (span,), cost, span.end_offset_ms)


def record_export_release(run: CorpusRun, plan: ApprovalSimulationPlan) -> CorpusRun:
    """Record approval labor, current scope checks, and an authorized simulated restriction."""
    triage = run.triage_result
    if triage.failure is not None:
        return run
    pending = tuple(g for g in triage.experiment_run.action_gate_decisions
                    if g.approval_request is not None)
    if len(pending) != 1 or pending[0].proposal.action_name != "restrict_data_export":
        return run
    gate = pending[0]
    triage = record_pending_approval_simulation(triage, plan)
    simulation = triage.approval_simulation
    if not simulation.result.readiness.can_request:
        return replace(run, triage_result=triage)
    approvals = simulation.result.approval_records
    approved = check_role_approvals(plan.policy, triage.experiment_run.run_id,
                                   gate.proposal, approvals, simulation.as_of).allowed
    evaluated_at = simulation.as_of
    if approved:
        start = max((span.end_offset_ms for span in triage.stage_spans), default=0)
        start = max(start, int((_time(triage.experiment_run.ended_at)
                               - _time(run.experiment_input.spec.started_at)).total_seconds() * 1000))
        requested_at = _timestamp_at(run.experiment_input.spec.started_at, start)
        result = _run_release_check(run.experiment_input, gate.proposal.target, requested_at, start)
        evaluated_at = _timestamp_at(run.experiment_input.spec.started_at, result.completion_offset_ms)
        triage = replace(triage,
            experiment_run=replace(triage.experiment_run,
                enrichment_attempts=triage.experiment_run.enrichment_attempts + result.attempts,
                ended_at=evaluated_at),
            stage_spans=triage.stage_spans + result.stage_spans,
            cost=replace(triage.cost,
                enrichment_cost_usd=_decimal_string(Decimal(triage.cost.enrichment_cost_usd)
                                                    + Decimal(result.cost.enrichment_cost_usd)),
                unknown_charge_count=triage.cost.unknown_charge_count + result.cost.unknown_charge_count))
    decision, = triage.experiment_run.decisions
    release = evaluate_export_restriction_release(
        triage.experiment_run.run_id, gate, plan.policy, plan.owner_bindings, approvals,
        evaluated_at, plan.action_script, run.entry.scenario.case, decision,
        triage.experiment_run.enrichment_attempts, run.experiment_input.sop_bundle,
        approval_completed_at=simulation.as_of if approved else None,
    )
    triage = replace(triage, approval_simulation=replace(simulation, release_decision=release))
    if release.outcome is not ActionGateOutcome.ALLOWED:
        return replace(run, triage_result=triage)
    action_run = replace(triage.experiment_run,
                         action_proposals=triage.experiment_run.action_proposals + (gate.proposal,),
                         action_release_decisions=(release,))
    action_input = replace(execution_input_from_triage(triage, approval_records=approvals),
                           experiment_run=action_run)
    action_result = ActionExecutionService().execute(ActionExecutionSpec(
        execution_id=f"{action_run.run_id}-export-restriction",
        policy_version=EXPORT_RESTRICTION_RELEASE_POLICY_VERSION,
        simulator_version=plan.action_script.version,
        action_policy=ExportRestrictionReleaseActionPolicy(), simulator=plan.action_script,
        proposal_ids=(gate.proposal.proposal_id,), timeout_ms=plan.action_script.timeout_ms,
        role_approval_policy=plan.policy,
    ), action_input)
    return replace(run, triage_result=triage, action_result=action_result)
