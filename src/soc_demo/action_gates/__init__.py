"""Route action proposals through their registered deterministic gates."""

from __future__ import annotations

from collections.abc import Callable

from ..domain import (
    ActionGateDecision,
    ActionProposal,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
)
from ..sops import ResolvedSopBundle
from .message_quarantine import evaluate_message_quarantine


GateEvaluator = Callable[
    [
        ActionProposal,
        DecisionRecord,
        Case,
        tuple[EnrichmentAttempt, ...],
        ResolvedSopBundle | None,
        str,
    ],
    ActionGateDecision,
]

_ACTION_GATES: dict[str, tuple[GateEvaluator, ...]] = {
    "quarantine_message": (evaluate_message_quarantine,),
}


def evaluate_action_gates(
    proposals: tuple[ActionProposal, ...],
    decision: DecisionRecord,
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
    evaluated_at: str,
) -> tuple[ActionGateDecision, ...]:
    """Evaluate the registered gates for each proposed action."""
    return tuple(
        evaluator(proposal, decision, case, attempts, sop_bundle, evaluated_at)
        for proposal in proposals
        for evaluator in _ACTION_GATES.get(proposal.action_name, ())
    )
