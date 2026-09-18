"""Select read-only phishing investigation lookups from case evidence."""

from __future__ import annotations

from collections.abc import Mapping

from .domain import EntityType, EvidenceStatus
from .enrichment_plan import EnrichmentStep, InvestigationContext
from .errors import WorkflowError
from .lookup_catalog import enrichment_step


PHISHING_INVESTIGATION_VERSION = "phishing-investigation-v1"
_PAYMENT_EVENTS = {"payment_prepared", "payment_sent", "payment_instruction_sent"}
_SUPPLIER_EVENTS = {
    "beneficiary_change_request",
    "out_of_band_supplier_verification",
    "business_verification_completed",
}


class PhishingInvestigationPlanner:
    """Select phishing, payment, supplier, and cloud-audit queries after defaults.

    Rules consume synthetic event fields and normalized lookup responses, not
    vendor API schemas. Selection does not establish compromise, verify a
    payment instruction, or authorize a response action.
    """

    version = PHISHING_INVESTIGATION_VERSION

    def plan(self, context: InvestigationContext) -> tuple[EnrichmentStep, ...]:
        """Return deduplicated lookups ordered by capability name and target."""
        if not isinstance(context, InvestigationContext):
            raise WorkflowError("context must be an InvestigationContext value")
        case = context.case
        selected: set[tuple[str, str]] = set()
        for event in case.events:
            if event.event_type == "message_received":
                recipient = event.payload.get("recipient")
                message_id = event.payload.get("message_id")
                _select(selected, "lookup_mailbox_profile", recipient)
                if recipient is not None and message_id is not None:
                    _select(selected, "lookup_message_containment_scope", message_id)
            elif event.event_type in _PAYMENT_EVENTS:
                _select(selected, "lookup_payment_context", event.payload.get("payment_id"))
            elif event.event_type == "cloud_api_activity":
                _select(selected, "lookup_cloud_activity", event.payload.get("principal"))

        supplier_context = any(event.event_type in _SUPPLIER_EVENTS for event in case.events)
        email_domains = {
            entity.normalized_value.rpartition("@")[2].lower().removesuffix(".")
            for entity in case.entities if entity.entity_type is EntityType.EMAIL_ADDRESS
        }
        users = {
            entity.normalized_value
            for entity in case.entities if entity.entity_type is EntityType.USER
        }
        cloud_context = any(
            entity.entity_type is EntityType.CLOUD_RESOURCE for entity in case.entities
        )
        for attempt in context.evidence_by_step.values():
            response = (
                attempt.response
                if attempt.evidence_status is EvidenceStatus.AVAILABLE
                and isinstance(attempt.response, Mapping)
                else {}
            )
            if (attempt.provider, attempt.operation) == (
                "Google Threat Intelligence", "domain_lookup"
            ):
                if (
                    (supplier_context and attempt.target in email_domains)
                    or response.get("relationship_to_supplier") == "not_established"
                ):
                    _select(selected, "lookup_supplier_context", attempt.target)
            elif (attempt.provider, attempt.operation) == (
                "Frontier Identity Directory", "user_lookup"
            ):
                if cloud_context and attempt.target in users and response.get("privileged") is True:
                    _select(selected, "lookup_cloud_activity", attempt.target)
        return tuple(enrichment_step(name, target) for name, target in sorted(selected))


def _select(selected: set[tuple[str, str]], tool_name: str, target: object) -> None:
    if target is None:
        return
    if not isinstance(target, str) or not target.strip():
        raise WorkflowError("investigation target must be a non-empty string")
    selected.add((tool_name, target))
