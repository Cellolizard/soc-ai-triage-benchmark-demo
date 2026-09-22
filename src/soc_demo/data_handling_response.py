"""Create bounded export restrictions from shared assessment findings."""

from dataclasses import replace

from .domain import ActionProposal, ActionRisk, EvidenceRef
from .experiment import DecisionPostprocessingResult


DATA_HANDLING_RESPONSE_VERSION = "data-handling-response-v1"


class DataHandlingResponsePlanner:
    """Require a reviewed exact scope before proposing export containment."""

    version = DATA_HANDLING_RESPONSE_VERSION

    def process(self, decision, action_proposals, review_specs, case, enrichment_attempts):
        """Create a canonical proposal while preserving nonaction analyst work."""
        from .action_gates.export_restriction import export_proposal_id, verified_export_plan, latest_export_record

        values = {}
        for judgment in decision.judgments:
            values.setdefault(judgment.question_id, []).append(judgment.value)
        plan = verified_export_plan(case, enrichment_attempts, decision.created_at)
        proposals = ()
        if (plan is not None and values.get("identity_attribution") == ["matched"]
                and values.get("authorization_scope") in (["unclear"], ["not_covered"])
                and values.get("containment_eligibility") == ["propose_narrow_restriction"]):
            record = latest_export_record(enrichment_attempts, plan.payload["resource_name"],
                                          "export_scope_lookup", decision.created_at)
            refs = tuple(dict.fromkeys((EvidenceRef("event", plan.event_id),
                                       EvidenceRef("enrichment", record.attempt_id),
                                       *(ref for j in decision.judgments for ref in j.evidence_refs))))
            proposals = (ActionProposal(
                export_proposal_id(case.case_id, plan.payload), "restrict_data_export",
                plan.payload["resource_name"], ActionRisk.HIGH, True, self.version,
                decision.created_at, refs),)
        return DecisionPostprocessingResult(
            replace(decision, proposed_action_ids=tuple(p.proposal_id for p in proposals)),
            proposals, tuple(review for review in review_specs if not review.proposal_ids))
