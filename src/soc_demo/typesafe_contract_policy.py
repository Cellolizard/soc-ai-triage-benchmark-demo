"""Normalize TypeSafe contract answers without selecting response actions."""

from __future__ import annotations

from copy import deepcopy

from .api_typesafe import TypeSafePolicyContext
from .decision_contracts import DecisionContract
from .domain import DecisionRecord
from .errors import WorkflowError
from .experiment import PolicyResult
from .typesafe_decision import judgments_from_typesafe_response


class ContractTypeSafeAssessmentPolicy:
    """Convert TypeSafe contract answers into a no-action assessment record."""

    def __init__(self, contract: DecisionContract) -> None:
        if not isinstance(contract, DecisionContract):
            raise WorkflowError("contract must be a DecisionContract value")
        self.contract = deepcopy(contract)

    def evaluate(self, context: TypeSafePolicyContext) -> PolicyResult:
        """Return normalized judgments, leaving actions and review routing unset.

        Args:
            context: Case evidence and the validated TypeSafe response.

        Returns:
            A policy result containing one judgment per contract question.

        Raises:
            WorkflowError: The context or its TypeSafe answers do not match the contract.
        """
        if not isinstance(context, TypeSafePolicyContext):
            raise WorkflowError("context must be a TypeSafePolicyContext value")
        judgments = judgments_from_typesafe_response(
            self.contract, context.response,
        )
        uncertain_questions = {
            question.question_id: question.uncertain_value
            for question in self.contract.questions
        }
        abstained = any(
            judgment.value == uncertain_questions[judgment.question_id]
            for judgment in judgments
        )
        return PolicyResult(
            decision=DecisionRecord(
                decision_id=f"decision-{context.response.call_id}",
                component=f"typesafe:{context.response.model}",
                created_at=context.response.received_at,
                judgments=judgments,
                abstained=abstained,
            )
        )
