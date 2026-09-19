"""Execute TypeSafe decision stages for experiment arms."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from .decision_contracts import DecisionContract
from .domain import Case, EnrichmentAttempt, Judgment, SchemaError, to_dict
from .errors import WorkflowError
from .experiment import ExperimentInput
from .failures import RunFailure
from .provider_calls import record_provider_call
from .sops import ResolvedSopBundle
from .trace import StageSpan
from .typesafe import (
    ChoiceAnswer,
    ChoiceQuestion,
    TypeSafeClient,
    TypeSafeError,
    TypeSafeQuestion,
    TypeSafeRequest,
    TypeSafeResponse,
    TypeSafeUsage,
    validate_typesafe_response,
)


class TypeSafeQuestionPlanner(Protocol):
    """Define the questions for one TypeSafe evaluation state."""

    def plan(self, state: Mapping[str, Any]) -> Mapping[str, TypeSafeQuestion]:
        """Return the typed questions to evaluate against the state."""


class ContractQuestionPlanner:
    """Ask the contract's assessment questions as TypeSafe choices."""

    def __init__(self, contract: DecisionContract) -> None:
        if not isinstance(contract, DecisionContract):
            raise WorkflowError("contract must be a DecisionContract value")
        self.contract = deepcopy(contract)

    def plan(self, state: Mapping[str, Any]) -> Mapping[str, TypeSafeQuestion]:
        """Assess the supplied evidence, not a candidate's compliance or authority."""
        if state.get("decision_contract") != self.contract.as_input():
            raise WorkflowError("question planner must match the input decision contract")
        return {
            question.question_id: ChoiceQuestion(
                instructions=f"{self.contract.instructions}\n\n{question.prompt}",
                criteria=question.choices,
            )
            for question in self.contract.questions
        }


def judgments_from_typesafe_response(
    contract: DecisionContract,
    response: TypeSafeResponse,
) -> tuple[Judgment, ...]:
    """Convert a complete TypeSafe Choice response into shared judgments.

    Args:
        contract: Assessment contract used to define the questions and choices.
        response: Validated TypeSafe response for those questions.

    Returns:
        The judgments in contract question order, with TypeSafe confidence and
        probability values preserved.

    Raises:
        WorkflowError: The response does not contain one valid Choice answer per
            contract question.
    """
    if not isinstance(contract, DecisionContract):
        raise WorkflowError("contract must be a DecisionContract value")
    if not isinstance(response, TypeSafeResponse):
        raise WorkflowError("response must be a TypeSafeResponse value")
    questions = {question.question_id: question for question in contract.questions}
    if set(response.answers) != set(questions):
        raise WorkflowError(
            "TypeSafe response must answer every contract question exactly once"
        )

    judgments = []
    for question in contract.questions:
        answer = response.answers[question.question_id]
        if not isinstance(answer, ChoiceAnswer):
            raise WorkflowError(
                f"TypeSafe answer for {question.question_id} must be a Choice answer"
            )
        if answer.choice not in question.choices:
            raise WorkflowError(
                f"TypeSafe answer for {question.question_id} is not a permitted contract answer"
            )
        if set(answer.probabilities) != set(question.choices):
            raise WorkflowError(
                f"TypeSafe probabilities for {question.question_id} must match contract choices"
            )
        judgments.append(Judgment(
            judgment_id=f"judgment-{response.call_id}-{question.question_id}",
            question_id=question.question_id,
            value=answer.choice,
            component=f"typesafe:{response.model}",
            created_at=response.received_at,
            confidence=answer.confidence,
            probabilities=answer.probabilities,
        ))
    return tuple(judgments)


def build_typesafe_state(
    case: Case,
    evidence_by_step: Mapping[str, EnrichmentAttempt],
    *,
    sop_bundle: ResolvedSopBundle | None = None,
    decision_contract: DecisionContract | None = None,
) -> dict[str, Any]:
    """Build the state shared by TypeSafe requests for a visible case."""
    if not isinstance(case, Case):
        raise WorkflowError("case must be a Case value")
    if not isinstance(evidence_by_step, Mapping):
        raise WorkflowError("evidence_by_step must be a mapping")
    if any(
        not isinstance(step_id, str) or not step_id.strip()
        or not isinstance(attempt, EnrichmentAttempt)
        for step_id, attempt in evidence_by_step.items()
    ):
        raise WorkflowError("evidence_by_step must map step IDs to enrichment attempts")
    if sop_bundle is not None and not isinstance(sop_bundle, ResolvedSopBundle):
        raise WorkflowError("sop_bundle must be a ResolvedSopBundle value")
    if decision_contract is not None and not isinstance(decision_contract, DecisionContract):
        raise WorkflowError("decision_contract must be a DecisionContract value")
    state: dict[str, Any] = {
        "case": to_dict(case),
        "enrichment": {
            step_id: to_dict(attempt)
            for step_id, attempt in evidence_by_step.items()
        },
    }
    if sop_bundle is not None:
        state["sop"] = typesafe_sop_context(sop_bundle)
    if decision_contract is not None:
        state["decision_contract"] = decision_contract.as_input()
    return state


def typesafe_sop_context(sop_bundle: ResolvedSopBundle) -> dict[str, Any]:
    """Return effective SOP requirements and references for a TypeSafe request.

    Args:
        sop_bundle: Resolved SOP bundle for the case.

    Returns:
        Bundle and document metadata with effective requirements.
    """
    bundle = sop_bundle.bundle
    return {
        "bundle": {
            "bundle_id": bundle.bundle_id,
            "version": bundle.version,
            "content_hash": bundle.content_hash,
            "root_document_id": bundle.root_document_id,
            "parent_bundle_ref": (
                to_dict(bundle.parent_bundle_ref)
                if bundle.parent_bundle_ref is not None else None
            ),
            "documents": [
                {
                    "document_id": document.document_id,
                    "title": document.title,
                    "version": document.version,
                    "content_hash": document.content_hash,
                    "parent_document_ref": (
                        to_dict(document.parent_document_ref)
                        if document.parent_document_ref is not None else None
                    ),
                    "links": [to_dict(link) for link in document.links],
                }
                for document in bundle.documents
            ],
        },
        "requirements": [to_dict(requirement) for requirement in sop_bundle.requirements],
        "inherited_bundle_refs": [
            to_dict(reference) for reference in sop_bundle.inherited_bundle_refs
        ],
        "overridden_requirement_refs": [
            to_dict(reference) for reference in sop_bundle.overridden_requirement_refs
        ],
    }


@dataclass(frozen=True, slots=True)
class TypeSafeCostModel:
    """Calculate TypeSafe cost from reported token usage."""

    input_cost_per_1k_usd: Decimal | int | float | str | None = None
    output_cost_per_1k_usd: Decimal | int | float | str | None = None

    def __post_init__(self) -> None:
        if (self.input_cost_per_1k_usd is None) != (self.output_cost_per_1k_usd is None):
            raise WorkflowError(
                "input and output prices must both be supplied or both be omitted"
            )
        if self.input_cost_per_1k_usd is not None:
            _decimal(self.input_cost_per_1k_usd, "input_cost_per_1k_usd")
            _decimal(self.output_cost_per_1k_usd, "output_cost_per_1k_usd")

    def cost_for(self, usage: TypeSafeUsage) -> tuple[Decimal, bool]:
        """Return the known cost and whether token usage was incomplete."""
        if not isinstance(usage, TypeSafeUsage):
            raise WorkflowError("usage must be a TypeSafeUsage value")
        if self.input_cost_per_1k_usd is None:
            return Decimal(0), True
        cost = (
            Decimal(usage.input_tokens)
            * _decimal(self.input_cost_per_1k_usd, "input_cost_per_1k_usd")
            / Decimal(1000)
        ) + (
            Decimal(usage.output_tokens)
            * _decimal(self.output_cost_per_1k_usd, "output_cost_per_1k_usd")
            / Decimal(1000)
        )
        return cost, False


@dataclass(frozen=True, slots=True)
class TypeSafeStageResult:
    """Contain the request, response, timing, and cost for one stage."""

    request: TypeSafeRequest
    response: TypeSafeResponse | None
    stage_span: StageSpan
    cost_usd: str
    unknown_charge: bool
    completion_offset_ms: int
    failure: RunFailure | None = None


class TypeSafeDecisionStage:
    """Run one TypeSafe question set against a structured state."""

    def __init__(
        self,
        client: TypeSafeClient,
        question_planner: TypeSafeQuestionPlanner,
        cost_model: TypeSafeCostModel | None = None,
        version: str | None = None,
    ) -> None:
        if not callable(getattr(client, "evaluate", None)):
            raise TypeSafeError("client must implement evaluate")
        if not callable(getattr(question_planner, "plan", None)):
            raise TypeSafeError("question_planner must implement plan")
        self.client = client
        self.question_planner = question_planner
        self.cost_model = cost_model or TypeSafeCostModel()
        self.version = _require_identifier(
            version or getattr(client, "version", "unversioned-typesafe-client"),
            "version",
        )

    def evaluate(
        self,
        experiment_input: ExperimentInput,
        state: Mapping[str, Any],
        call_id: str,
        start_offset_ms: int,
    ) -> TypeSafeStageResult:
        """Evaluate the planned questions and record their timing and cost."""
        if not isinstance(experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        _require_identifier(call_id, "call_id")
        _require_nonnegative_integer(start_offset_ms, "start_offset_ms")
        model_reference = experiment_input.spec.configuration.typesafe_model
        if model_reference is None:
            raise TypeSafeError("TypeSafe configuration requires typesafe_model")
        questions = self.question_planner.plan(deepcopy(state))
        request = TypeSafeRequest(
            run_id=experiment_input.spec.run_id,
            call_id=call_id,
            model=model_reference.model,
            state=state,
            questions=questions,
            requested_at=_timestamp_at(
                experiment_input.spec.started_at,
                start_offset_ms,
            ),
        )

        def invoke(provider_request: TypeSafeRequest) -> TypeSafeResponse:
            try:
                return self.client.evaluate(provider_request)
            except (SchemaError, OSError):
                raise
            except Exception as error:
                raise TypeSafeError("TypeSafe client evaluation failed") from error

        call = record_provider_call(
            request,
            invoke,
            lambda response: self.cost_model.cost_for(response.usage),
            lambda response: validate_typesafe_response(response, request),
            experiment_input.spec.configuration.mode,
            start_offset_ms,
        )
        return TypeSafeStageResult(
            request=request,
            response=call.response,
            stage_span=call.stage_span,
            cost_usd=call.cost_usd,
            unknown_charge=call.unknown_charge,
            completion_offset_ms=call.completion_offset_ms,
            failure=call.failure,
        )


def _timestamp_at(value: str, offset_ms: int) -> str:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise WorkflowError("started_at must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise WorkflowError("started_at must include a timezone")
    return (
        timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)
    ).isoformat()


def _decimal(value: Decimal | int | float | str, name: str) -> Decimal:
    if isinstance(value, bool):
        raise WorkflowError(f"{name} must be a finite non-negative decimal number")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as error:
        raise WorkflowError(
            f"{name} must be a finite non-negative decimal number"
        ) from error
    if not parsed.is_finite() or parsed < 0:
        raise WorkflowError(f"{name} must be a finite non-negative decimal number")
    return parsed


def _require_identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeSafeError(f"{name} must be a non-empty string")
    if any(character.isspace() for character in value):
        raise TypeSafeError(f"{name} must not contain whitespace")
    return value


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise TypeSafeError(f"{name} must be a non-negative integer")
