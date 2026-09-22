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
from .cloud_network_containment import (
    evaluate_cloud_network_containment,
    routing_matches_gate as cloud_network_routing_matches_gate,
)
from .endpoint_isolation import (
    evaluate_endpoint_isolation,
    routing_matches_gate as endpoint_routing_matches_gate,
)
from .export_restriction import (
    evaluate_export_restriction, routing_matches_gate as export_routing_matches_gate,
)
from .message_quarantine import (
    evaluate_message_quarantine,
    routing_matches_gate as message_routing_matches_gate,
)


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
    "restrict_data_export": (evaluate_export_restriction,),
    "isolate_endpoint": (evaluate_endpoint_isolation,),
    "quarantine_message": (evaluate_message_quarantine,),
    "restrict_cloud_workload_network": (evaluate_cloud_network_containment,),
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


def routing_matches_gate(
    gate: ActionGateDecision,
    case: Case,
    decision: DecisionRecord | None,
    attempts: tuple[EnrichmentAttempt, ...],
    sop_bundle: ResolvedSopBundle | None,
) -> bool:
    """Check whether a saved action route still matches its source records."""
    if gate.proposal.action_name == "quarantine_message":
        return message_routing_matches_gate(gate, attempts)
    if gate.proposal.action_name == "isolate_endpoint" and decision is not None:
        return endpoint_routing_matches_gate(gate, case, decision, attempts, sop_bundle)
    if gate.proposal.action_name == "restrict_cloud_workload_network" and decision is not None:
        return cloud_network_routing_matches_gate(gate, case, decision, attempts, sop_bundle)
    if gate.proposal.action_name == "restrict_data_export" and decision is not None:
        return export_routing_matches_gate(gate, case, decision, attempts, sop_bundle)
    return False
