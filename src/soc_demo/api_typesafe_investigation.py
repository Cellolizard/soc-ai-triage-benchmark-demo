"""Run API enrichment and TypeSafe assessment across evidence turns."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime

from .api_contracts import HumanEvidencePlanner, PolicyContext, validate_policy_evidence
from .api_typesafe import (
    TypeSafeDecisionError,
    TypeSafeDecisionPolicy,
    TypeSafePolicyContext,
)
from .domain import ExperimentArm, TypeSafePlacement
from .enrichment_execution import EnrichmentPlanExecution
from .enrichment_plan import (
    EnrichmentPlanner,
    InvestigationLayer,
    create_mock_enrichment_service,
    validate_investigation_layers,
)
from .errors import WorkflowError
from .experiment import (
    DecisionResult,
    ExperimentCost,
    ExperimentInput,
    ExperimentRunner,
    ReviewResolver,
    TriageResult,
    _timestamp_at,
)
from .failures import RunFailure
from .human_tasks import _identifier
from .investigation import (
    HumanTaskIntent,
    InvestigationConfig,
    InvestigationContext,
)
from .trace import StageSpan
from .typesafe import TypeSafeClient
from .typesafe_decision import (
    TypeSafeCostModel,
    TypeSafeDecisionStage,
    TypeSafeQuestionPlanner,
    build_typesafe_state,
)


API_TYPESAFE_INVESTIGATION_VERSION = "api-typesafe-investigation-v1"


class ApiTypeSafeInvestigationComponent:
    """Combine API enrichment, TypeSafe assessment, and bounded evidence collection."""

    def __init__(
        self,
        experiment_input: ExperimentInput,
        client: TypeSafeClient,
        enrichment_planner: EnrichmentPlanner,
        question_planner: TypeSafeQuestionPlanner,
        policy: TypeSafeDecisionPolicy,
        human_planner: HumanEvidencePlanner,
        cost_model: TypeSafeCostModel | None = None,
        *,
        investigation_layers: tuple[InvestigationLayer, ...] = (),
    ) -> None:
        _validate_input(experiment_input)
        if not callable(getattr(enrichment_planner, "plan", None)):
            raise TypeSafeDecisionError("enrichment_planner must implement plan")
        if not callable(getattr(policy, "evaluate", None)):
            raise TypeSafeDecisionError("policy must implement evaluate")
        if not callable(getattr(human_planner, "plan", None)):
            raise WorkflowError("human_planner must implement plan")
        component_versions = (
            self._version_of(enrichment_planner, "enrichment planner"),
            self._version_of(question_planner, "question planner"),
            self._version_of(policy, "TypeSafe policy"),
            self._version_of(human_planner, "human planner"),
        )
        self._spec = deepcopy(experiment_input.spec)
        self._experiment_input = deepcopy(experiment_input)
        self._case_id = experiment_input.scenario.case.case_id
        self._sop_bundle = deepcopy(experiment_input.sop_bundle)
        self._decision_contract = deepcopy(experiment_input.decision_contract)
        self._enrichment_planner = enrichment_planner
        self._human_planner = human_planner
        self._policy = policy
        self._stage = TypeSafeDecisionStage(client, question_planner, cost_model)
        self._layers = validate_investigation_layers(investigation_layers)
        self._service = create_mock_enrichment_service(experiment_input)
        self.version = ":".join((
            API_TYPESAFE_INVESTIGATION_VERSION,
            self._stage.version,
            *component_versions,
        ))
        self._evidence_by_step = {}
        self._attempts = ()
        self._issued: list[HumanTaskIntent] = []
        self._updates = ()
        self._next_turn = 0
        self._last_completion_ms = 0
        self._finished = False

    def advance(self, context: InvestigationContext) -> DecisionResult:
        """Evaluate current evidence and request bounded human work if needed."""
        self._validate_context(context)
        prefix = f"typesafe-turn-{context.turn_index}-"
        attempts = ()
        spans = ()
        enrichment_cost = ExperimentCost()
        elapsed_ms = context.offset_ms
        if context.turn_index == 0:
            execution = EnrichmentPlanExecution(
                self._service,
                run_id=context.run_id,
                started_at=context.started_at,
                case=context.case,
                start_offset_ms=context.offset_ms,
                stage_prefix=prefix,
                enforce_observation_time=True,
            )
            try:
                plan = self._enrichment_planner.plan(deepcopy(context.case))
                enrichment = execution.run(plan, self._layers)
            except Exception as error:
                progress = execution.snapshot
                return self._failed(
                    prefix + "enrichment-failure",
                    "api_enrichment_error",
                    error,
                    progress.attempts,
                    progress.stage_spans,
                    progress.cost,
                    progress.completion_offset_ms,
                )
            self._evidence_by_step = deepcopy(enrichment.evidence_by_step)
            self._attempts = deepcopy(enrichment.attempts)
            attempts = enrichment.attempts
            spans = enrichment.stage_spans
            enrichment_cost = enrichment.cost
            elapsed_ms = enrichment.completion_offset_ms

        state = build_typesafe_state(
            context.case,
            self._evidence_by_step,
            sop_bundle=context.sop_bundle,
            decision_contract=context.decision_contract,
        )
        call_id = f"typesafe-assessment-turn-{context.turn_index}"
        try:
            evaluation = self._stage.evaluate(
                self._experiment_input,
                state,
                call_id=call_id,
                start_offset_ms=elapsed_ms,
            )
        except Exception as error:
            return self._failed(
                prefix + "question-failure",
                "typesafe_question_error",
                error,
                attempts,
                spans,
                enrichment_cost,
                elapsed_ms,
            )

        if evaluation.response is not None and not _response_time_is_valid(
            evaluation.request,
            evaluation.response,
            context.started_at,
            evaluation.completion_offset_ms,
        ):
            evaluation = replace(
                evaluation,
                response=None,
                failure=RunFailure(
                    evaluation.stage_span.stage_id,
                    "invalid_response",
                    "TypeSafeResponseTimeError",
                    duration_known=True,
                ),
            )

        typesafe_requests = (evaluation.request,)
        typesafe_responses = (evaluation.response,) if evaluation.response is not None else ()
        stage_spans = spans + (evaluation.stage_span,)
        cost = ExperimentCost(
            enrichment_cost_usd=enrichment_cost.enrichment_cost_usd,
            typesafe_cost_usd=evaluation.cost_usd,
            unknown_charge_count=(
                enrichment_cost.unknown_charge_count + int(evaluation.unknown_charge)
            ),
        )
        completion = evaluation.completion_offset_ms
        if evaluation.failure is not None:
            self._finished = True
            return DecisionResult(
                decision=None,
                enrichment_attempts=attempts,
                stage_spans=stage_spans,
                typesafe_requests=typesafe_requests,
                typesafe_responses=typesafe_responses,
                cost=cost,
                completion_offset_ms=completion,
                component_version=self.version,
                failure=evaluation.failure,
            )

        stage_id = prefix + "policy"
        try:
            policy_context = TypeSafePolicyContext(
                case=context.case,
                evidence_by_step=self._evidence_by_step,
                response=evaluation.response,
            )
            assessment = self._policy.evaluate(deepcopy(policy_context))
            validate_policy_evidence(assessment, context.case, self._attempts)
            intent = self._human_planner.plan(
                PolicyContext(
                    context.case,
                    self._evidence_by_step,
                    logical_time=_timestamp_at(context.started_at, completion),
                ),
                deepcopy(assessment),
                deepcopy(context.task_updates),
            )
            if intent is not None and not isinstance(intent, HumanTaskIntent):
                raise WorkflowError("human_planner must return a HumanTaskIntent or None")
            if intent is not None and assessment.action_proposals:
                raise WorkflowError("serial acquisition cannot defer proposed response actions")
        except Exception as error:
            return self._failed(
                stage_id,
                "typesafe_policy_error",
                error,
                attempts,
                stage_spans,
                cost,
                completion,
                typesafe_requests=typesafe_requests,
                typesafe_responses=typesafe_responses,
            )

        record_ids = () if intent is not None else (
            assessment.decision.decision_id,
            *(proposal.proposal_id for proposal in assessment.action_proposals),
        )
        result = DecisionResult(
            decision=assessment.decision if intent is None else None,
            action_proposals=assessment.action_proposals if intent is None else (),
            review_specs=assessment.review_specs if intent is None else (),
            enrichment_attempts=attempts,
            stage_spans=stage_spans + (StageSpan(
                stage_id,
                "policy_evaluation",
                completion,
                0,
                record_ids,
            ),),
            typesafe_requests=typesafe_requests,
            typesafe_responses=typesafe_responses,
            cost=cost,
            completion_offset_ms=completion,
            component_version=self.version,
            human_task=intent,
        )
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
            raise WorkflowError("TypeSafe investigation requires the next unused turn")
        if (
            context.run_id != self._spec.run_id
            or context.started_at != self._spec.started_at
            or context.case.case_id != self._case_id
            or context.sop_bundle != self._sop_bundle
            or context.decision_contract != self._decision_contract
        ):
            raise WorkflowError("investigation context does not match the bound experiment")
        if context.enrichment_attempts != self._attempts:
            raise WorkflowError("resumed evidence differs from the completed enrichment history")
        if (
            tuple(task.request_id for task in context.task_updates)
            != tuple(intent.request_id for intent in self._issued)
            or context.task_updates[: len(self._updates)] != self._updates
        ):
            raise WorkflowError("resumed tasks do not match the issued requests")
        if (
            context.offset_ms < self._last_completion_ms
            or context.logical_time != _timestamp_at(context.started_at, context.offset_ms)
        ):
            raise WorkflowError("resumed clock does not match the run timeline")

    @staticmethod
    def _version_of(component, name: str) -> str:
        fallback = f"unversioned-{name.replace(' ', '-')}"
        version = getattr(component, "version", fallback)
        _identifier(version, f"{name} version")
        return version

    def _failed(
        self,
        stage_id: str,
        code: str,
        error: Exception,
        attempts,
        spans,
        cost: ExperimentCost,
        completion_offset_ms: int,
        *,
        typesafe_requests=(),
        typesafe_responses=(),
    ) -> DecisionResult:
        self._finished = True
        failure_span = StageSpan(
            stage_id,
            "typesafe_investigation_failure",
            completion_offset_ms,
            0,
        )
        return DecisionResult(
            decision=None,
            enrichment_attempts=attempts,
            stage_spans=tuple(spans) + (failure_span,),
            typesafe_requests=typesafe_requests,
            typesafe_responses=typesafe_responses,
            cost=cost,
            completion_offset_ms=completion_offset_ms,
            component_version=self.version,
            failure=RunFailure(stage_id, code, type(error).__name__),
        )


def run_api_typesafe_investigation(
    experiment_input: ExperimentInput,
    client: TypeSafeClient,
    enrichment_planner: EnrichmentPlanner,
    question_planner: TypeSafeQuestionPlanner,
    policy: TypeSafeDecisionPolicy,
    human_planner: HumanEvidencePlanner,
    analyst: ReviewResolver,
    investigation: InvestigationConfig,
    cost_model: TypeSafeCostModel | None = None,
    *,
    investigation_layers: tuple[InvestigationLayer, ...] = (),
) -> TriageResult:
    """Run API+TypeSafe triage with bounded human evidence collection."""
    if not isinstance(investigation, InvestigationConfig):
        raise WorkflowError("investigation must be an InvestigationConfig value")
    return ExperimentRunner().run(
        experiment_input,
        ApiTypeSafeInvestigationComponent(
            experiment_input,
            client,
            enrichment_planner,
            question_planner,
            policy,
            human_planner,
            cost_model,
            investigation_layers=investigation_layers,
        ),
        analyst,
        investigation=investigation,
    )


def _validate_input(experiment_input: ExperimentInput) -> None:
    if not isinstance(experiment_input, ExperimentInput):
        raise TypeSafeDecisionError("experiment_input must be an ExperimentInput value")
    configuration = experiment_input.spec.configuration
    if configuration.arm is not ExperimentArm.API_TYPESAFE:
        raise TypeSafeDecisionError(
            "API+TypeSafe investigation requires the API_TYPESAFE experiment arm"
        )
    if configuration.typesafe_placements != (TypeSafePlacement.PRIMARY_DECISION,):
        raise TypeSafeDecisionError(
            "API+TypeSafe investigation currently supports only the PRIMARY_DECISION placement"
        )
    if configuration.typesafe_model is None:
        raise TypeSafeDecisionError("API+TypeSafe configuration requires typesafe_model")


def _response_time_is_valid(request, response, started_at: str, completion_offset_ms: int):
    def parse(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    try:
        return parse(request.requested_at) <= parse(response.received_at) <= parse(
            _timestamp_at(started_at, completion_offset_ms)
        )
    except (AttributeError, TypeError, ValueError):
        return False
