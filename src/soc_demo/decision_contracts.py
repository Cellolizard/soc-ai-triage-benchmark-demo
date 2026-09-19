"""Define shared judgment vocabularies and validate supplied evidence references."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .domain import (
    ActionProposal, Case, DecisionRecord, EnrichmentAttempt, EvidenceRef, _parse_timestamp, to_dict,
)
from .errors import WorkflowError
from .human_tasks import subject_from_event


class DecisionContractError(WorkflowError):
    """Raised when a decision does not satisfy its declared output contract."""


@dataclass(frozen=True, slots=True)
class DecisionQuestion:
    """Define one required judgment and the meaning of each permitted answer."""

    question_id: str
    prompt: str
    choices: Mapping[str, str]
    uncertain_value: str

    def __post_init__(self) -> None:
        _identifier(self.question_id, "question_id")
        _text(self.prompt, "prompt")
        if not isinstance(self.choices, Mapping) or len(self.choices) < 2:
            raise DecisionContractError("choices must define at least two answers")
        for value, description in self.choices.items():
            _identifier(value, "answer value")
            _text(description, "answer description")
        _identifier(self.uncertain_value, "uncertain_value")
        if self.uncertain_value not in self.choices:
            raise DecisionContractError("uncertain_value must identify a permitted answer")
        object.__setattr__(self, "choices", deepcopy(dict(self.choices)))


@dataclass(frozen=True, slots=True)
class DecisionContract:
    """Define an arm-independent output contract, not a decision or approval policy."""

    contract_id: str
    version: str
    instructions: str
    questions: tuple[DecisionQuestion, ...]

    def __post_init__(self) -> None:
        _identifier(self.contract_id, "contract_id")
        _identifier(self.version, "version")
        _text(self.instructions, "instructions")
        try:
            questions = tuple(self.questions)
        except TypeError as error:
            raise DecisionContractError("questions must be iterable") from error
        if not questions or any(not isinstance(item, DecisionQuestion) for item in questions):
            raise DecisionContractError("questions must contain DecisionQuestion values")
        ids = tuple(question.question_id for question in questions)
        if len(set(ids)) != len(ids):
            raise DecisionContractError("question IDs must be unique")
        object.__setattr__(self, "questions", deepcopy(questions))

    def as_input(self) -> dict[str, Any]:
        """Return an isolated description without scenario answers or evidence."""
        return to_dict(self)

    def select_questions(self, question_ids: tuple[str, ...]) -> DecisionContract:
        """Return a contract projection containing only the selected questions."""
        try:
            selected_ids = tuple(question_ids)
        except TypeError as error:
            raise DecisionContractError("question_ids must be iterable") from error
        available = {question.question_id for question in self.questions}
        if not selected_ids or any(
            not isinstance(question_id, str) or question_id not in available
            for question_id in selected_ids
        ):
            raise DecisionContractError("question_ids must select available contract questions")
        if len(selected_ids) != len(set(selected_ids)):
            raise DecisionContractError("question_ids must not contain duplicates")
        selected = set(selected_ids)
        return DecisionContract(
            self.contract_id,
            self.version,
            self.instructions,
            tuple(question for question in self.questions if question.question_id in selected),
        )

    def judgments_schema(self) -> dict[str, Any]:
        """Describe judgment output; runtime validation binds answers to questions."""
        return {
            "type": "array",
            "minItems": len(self.questions),
            "maxItems": len(self.questions),
            "items": {
                "type": "object",
                "properties": {
                    "question_id": {"type": "string", "enum": [
                        question.question_id for question in self.questions
                    ]},
                    "value": {"type": "string", "enum": sorted({
                        value for question in self.questions for value in question.choices
                    })},
                    "evidence_refs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "source_type": {"type": "string", "enum": [
                                    "case", "alert", "event", "entity", "enrichment"
                                ]},
                                "reference_id": {"type": "string"},
                            },
                            "required": ["source_type", "reference_id"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["question_id", "value"],
                "additionalProperties": False,
            },
        }

    def validate(
        self,
        decision: DecisionRecord,
        case: Case,
        attempts: tuple[EnrichmentAttempt, ...],
        proposals: tuple[ActionProposal, ...] = (),
    ) -> None:
        """Validate completeness, answer vocabulary, and evidence identity.

        Supplied evidence references must identify available records. They are
        optional and do not prove that the records support the conclusion. This
        check does not evaluate truth, SOP compliance, or action authority.
        """
        if not isinstance(decision, DecisionRecord) or not isinstance(case, Case):
            raise DecisionContractError("validation requires a decision and case")
        questions = {question.question_id: question for question in self.questions}
        ids = tuple(judgment.question_id for judgment in decision.judgments)
        if len(ids) != len(set(ids)) or set(ids) != set(questions):
            raise DecisionContractError("decision must answer each contract question exactly once")
        for judgment in decision.judgments:
            question = questions[judgment.question_id]
            if judgment.value not in question.choices:
                raise DecisionContractError("judgment value is not permitted for its question")
            if set(judgment.probabilities) - set(question.choices):
                raise DecisionContractError("probability labels must be permitted answers")
            for finding in judgment.event_findings:
                if finding.value not in question.choices:
                    raise DecisionContractError("finding value is not permitted for its question")
        validate_evidence_references(decision, case, attempts, proposals)


def validate_evidence_references(
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    proposals: tuple[ActionProposal, ...] = (),
) -> None:
    """Require every citation to identify one record in the supplied evidence view."""
    known = Counter([("case", case.case_id)])
    for source_type, records, attribute in (
        ("alert", case.alerts, "alert_id"),
        ("event", case.events, "event_id"),
        ("entity", case.entities, "entity_id"),
        ("enrichment", attempts, "attempt_id"),
    ):
        known.update((source_type, getattr(record, attribute)) for record in records)
    refs = list(decision.evidence_refs)
    refs.extend(ref for judgment in decision.judgments for ref in judgment.evidence_refs)
    refs.extend(ref for proposal in proposals for ref in proposal.evidence_refs)
    for judgment in decision.judgments:
        for finding in judgment.event_findings:
            subjects = tuple(
                event for event in case.events
                if (event.source_namespace, event.event_id)
                == (finding.source_namespace, finding.event_id)
            )
            if len(subjects) != 1 or (
                subject_from_event(subjects[0]).content_hash != finding.content_hash
            ):
                raise DecisionContractError("finding must bind to one available event's content")
            if _parse_timestamp(subjects[0].occurred_at, "occurred_at") > _parse_timestamp(
                judgment.created_at, "created_at"
            ):
                raise DecisionContractError("finding subject must be available before assessment")
            refs.append(EvidenceRef("event", finding.event_id))
            refs.extend(finding.evidence_refs)
    for ref in refs:
        if not isinstance(ref, EvidenceRef) or known[(ref.source_type, ref.reference_id)] != 1:
            raise DecisionContractError("evidence reference must identify one available record")


def _text(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise DecisionContractError(f"{name} must be a non-empty string")


def _identifier(value: object, name: str) -> None:
    _text(value, name)
    if any(character.isspace() for character in value):
        raise DecisionContractError(f"{name} must not contain whitespace")
