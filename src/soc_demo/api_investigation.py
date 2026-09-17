"""Connect deterministic enrichment and policy assessment to resumable investigations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from .api_contracts import (
    HumanEvidencePlanner, PolicyContext, WorkflowSpec, validate_policy_evidence,
)
from .api_only import ApiOnlyPolicy, _validate_policy
from .enrichment_execution import EnrichmentPlanExecution
from .enrichment_plan import (
    InvestigationLayer,
    create_mock_enrichment_service,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import DecisionResult, ExperimentCost, ExperimentInput, _timestamp_at
from .failures import RunFailure
from .human_tasks import _identifier
from .investigation import HumanTaskIntent, InvestigationContext
from .trace import StageSpan


API_INVESTIGATION_VERSION = "api-investigation-v1"


class ApiOnlyInvestigationComponent:
    """Enrich once and reassess released evidence using the shared continuation runner.

    Construct one instance per run. Policies and planners receive isolated case
    views and collected evidence, not the original scenario or provider fixtures.
    """

    def __init__(
        self, experiment_input: ExperimentInput, policy: ApiOnlyPolicy,
        human_planner: HumanEvidencePlanner, *,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
    ) -> None:
        if not isinstance(experiment_input, ExperimentInput) or not isinstance(
            experiment_input.spec, WorkflowSpec
        ):
            raise WorkflowError("API investigation requires an ExperimentInput with WorkflowSpec")
        _validate_policy(policy)
        if not callable(getattr(human_planner, "plan", None)):
            raise WorkflowError("human_planner must implement plan")
        _identifier(getattr(human_planner, "version", None), "human planner version")
        _identifier(getattr(policy, "version", None), "policy version")
        if policy.version != experiment_input.spec.policy_version:
            raise WorkflowError("policy version must match the experiment specification")
        self._spec = deepcopy(experiment_input.spec)
        self._case_id = experiment_input.scenario.case.case_id
        self._sop_bundle = deepcopy(experiment_input.sop_bundle)
        self._decision_contract = deepcopy(experiment_input.decision_contract)
        self._policy = policy
        self._human_planner = human_planner
        self._layers = validate_investigation_layers(investigation_layers)
        self._service = create_mock_enrichment_service(experiment_input)
        self._version = f"{API_INVESTIGATION_VERSION}:{policy.version}:{human_planner.version}"
        self._evidence_by_step = {}
        self._attempts = ()
        self._issued = []
        self._updates = ()
        self._next_turn = 0
        self._last_completion_ms = 0
        self._finished = False

    def advance(self, context: InvestigationContext) -> DecisionResult:
        """Return this turn's new work and either a human request or final assessment."""
        self._validate_context(context)
        prefix = f"api-turn-{context.turn_index}-"
        attempts = ()
        spans = ()
        cost = ExperimentCost()
        elapsed_ms = context.offset_ms
        if context.turn_index == 0:
            execution = EnrichmentPlanExecution(
                self._service, run_id=context.run_id, started_at=context.started_at,
                case=context.case, start_offset_ms=context.offset_ms, stage_prefix=prefix,
                enforce_observation_time=True,
            )
            try:
                enrichment = execution.run(self._policy.plan(deepcopy(context.case)), self._layers)
            except Exception as error:
                progress = execution.snapshot
                return self._failed(
                    prefix + "failure-enrichment", "api_enrichment_error", error,
                    progress.attempts, progress.stage_spans, progress.cost,
                    progress.completion_offset_ms,
                )
            self._evidence_by_step = deepcopy(enrichment.evidence_by_step)
            self._attempts = deepcopy(enrichment.attempts)
            attempts, spans, cost = enrichment.attempts, enrichment.stage_spans, enrichment.cost
            elapsed_ms = enrichment.completion_offset_ms

        policy_context = PolicyContext(
            context.case, self._evidence_by_step,
            logical_time=_timestamp_at(context.started_at, elapsed_ms),
        )
        stage_id = prefix + "policy"
        try:
            assessment = self._policy.evaluate(deepcopy(policy_context))
            validate_policy_evidence(assessment, context.case, self._attempts)
            intent = self._human_planner.plan(
                deepcopy(policy_context), deepcopy(assessment), deepcopy(context.task_updates),
            )
            if intent is not None and not isinstance(intent, HumanTaskIntent):
                raise WorkflowError("human planner must return a HumanTaskIntent or None")
            if intent is not None and assessment.action_proposals:
                raise WorkflowError("serial acquisition cannot defer proposed response actions")
            completion = elapsed_ms + self._spec.policy_latency_ms
            _timestamp_at(context.started_at, completion)
            record_ids = () if intent is not None else (
                assessment.decision.decision_id,
                *(proposal.proposal_id for proposal in assessment.action_proposals),
            )
            result = DecisionResult(
                decision=assessment.decision if intent is None else None,
                action_proposals=assessment.action_proposals if intent is None else (),
                review_specs=assessment.review_specs if intent is None else (),
                human_task=intent, enrichment_attempts=attempts,
                stage_spans=spans + (StageSpan(
                    stage_id, "policy_evaluation", elapsed_ms, self._spec.policy_latency_ms,
                    record_ids,
                ),), cost=cost, completion_offset_ms=completion, component_version=self._version,
            )
        except Exception as error:
            return self._failed(stage_id, "api_assessment_error", error,
                                attempts, spans, cost, elapsed_ms)
        self._next_turn += 1
        self._last_completion_ms = completion
        self._updates = deepcopy(context.task_updates)
        if intent is None:
            self._finished = True
        else:
            self._issued.append(deepcopy(intent))
        return result

    def _validate_context(self, context: InvestigationContext) -> None:
        if not isinstance(context, InvestigationContext):
            raise WorkflowError("context must be an InvestigationContext value")
        if self._finished or context.turn_index != self._next_turn:
            raise WorkflowError("API investigation requires the next unused turn")
        if (
            context.run_id != self._spec.run_id or context.started_at != self._spec.started_at
            or context.case.case_id != self._case_id or context.sop_bundle != self._sop_bundle
            or context.decision_contract != self._decision_contract
        ):
            raise WorkflowError("investigation context does not match the bound experiment")
        if context.enrichment_attempts != self._attempts:
            raise WorkflowError("resumed evidence differs from the completed enrichment history")
        if (
            tuple(task.request_id for task in context.task_updates)
            != tuple(intent.request_id for intent in self._issued)
            or context.task_updates[:len(self._updates)] != self._updates
        ):
            raise WorkflowError("resumed tasks do not match the issued requests")
        if (context.offset_ms < self._last_completion_ms or context.logical_time
                != _timestamp_at(context.started_at, context.offset_ms)):
            raise WorkflowError("resumed clock does not match the run timeline")

    def _failed(self, stage_id, code, error, attempts, spans, cost, elapsed_ms) -> DecisionResult:
        self._finished = True
        return DecisionResult(
            decision=None, enrichment_attempts=attempts,
            stage_spans=spans + (StageSpan(stage_id, "api_failure", elapsed_ms, 0),),
            cost=replace(cost, unknown_charge_count=cost.unknown_charge_count + 1),
            completion_offset_ms=elapsed_ms, component_version=self._version,
            failure=RunFailure(stage_id, code, type(error).__name__, duration_known=False),
        )
