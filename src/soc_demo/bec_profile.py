"""Define synthetic authority and human work for the pending-payment BEC replay."""

from .attestations import AttestationResponse, AuditRecordRef, RecordedAttestation
from .domain import AnalystTier, to_dict
from .experiment import AnalystCostModel, AnalystRate, ReviewStep
from .human_tasks import (
    HumanLaborRate, HumanTaskPhase, HumanTaskPhaseKind, HumanTaskScript, HumanTaskStatus,
    HumanTaskSubject,
)
from .instruction_verification import (
    INSTRUCTION_VERIFICATION_TASK, InstructionAuthorityScope, InstructionVerificationPolicy,
)
from .investigation import InvestigationConfig


BEC_PROFILE_VERSION = "bec-pending-replay-v1"
BEC_SCENARIO_ID = "frontier-phishing-bec-pending-001"
BEC_SUBJECT = HumanTaskSubject(
    "google-secops-synthetic", "event-bec-pending-message",
    "19faa508a620e18c5a044529f7f41969801683204ac641069bc301a178c6bf12",
)
POLICY_LATENCY_MS = 10
INVESTIGATION_LAYER_LATENCY_MS = 5
PAYMENT_MAX_AGE_MS = 600_000
VERIFICATION_TIMEOUT_MS = 600_000
VERIFICATION_REQUESTER = "soc-tier-2-investigator"
REVIEW_TIMING = (
    ReviewStep(AnalystTier.TIER_1, 60_000, 60_000),
    ReviewStep(AnalystTier.TIER_2, 120_000, 180_000),
    ReviewStep(AnalystTier.TIER_3, 300_000, 300_000),
)
ANALYST_COST_MODEL = AnalystCostModel((
    AnalystRate(AnalystTier.TIER_1, "104000", "2080"),
    AnalystRate(AnalystTier.TIER_2, "156000", "2080"),
    AnalystRate(AnalystTier.TIER_3, "208000", "2080"),
))


def bec_verification_policy() -> InstructionVerificationPolicy:
    """Return the declared mandate and accepted record source, not a case outcome."""
    return InstructionVerificationPolicy(
        "1", ("frontier-itsm-synthetic",), (
            InstructionAuthorityScope(
                "northstar-beneficiary-instructions", "google-secops-synthetic",
                "supplier-northstar-clearing", "beneficiary_change_request",
                ("claimed_supplier", "payment_id", "business_reference", "beneficiary",
                 "amount", "currency"),
                ("northstar-finance-contact",),
                AuditRecordRef("frontier-procurement-synthetic", "northstar/mandate", "1"),
                "2026-01-01T00:00:00+00:00",
            ),
        ), ("fraud-duty-reviewer",),
    )


def bec_investigation() -> InvestigationConfig:
    """Return private collection fixtures bound to the authored instruction version."""
    attestation = RecordedAttestation(
        AuditRecordRef("frontier-itsm-synthetic", "FRAUD-1042/signoff-1", "1"),
        BEC_SUBJECT, "northstar-finance-contact", "northstar-beneficiary-instructions",
        "business_instruction_authorized", AttestationResponse.DENIED,
        "Northstar Clearing did not authorize the requested beneficiary change for "
        "invoice-northstar-2026-0918 or payment-bec-pending-001.",
        "2026-09-18T11:02:00+00:00", "2026-09-18T11:02:10+00:00",
        "2026-09-18T11:03:00+00:00",
        supporting_records=(AuditRecordRef(
            "frontier-itsm-synthetic", "FRAUD-1042/attached-email-1", "1",
        ),),
    )
    script = HumanTaskScript(
        "collect-northstar-signoff", "1", INSTRUCTION_VERIFICATION_TASK, BEC_SUBJECT,
        "fraud-case-worker", HumanLaborRate("fraud_operations", "120000", "2000"), (
            HumanTaskPhase(HumanTaskPhaseKind.QUEUE, 60_000),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 60_000),
            HumanTaskPhase(HumanTaskPhaseKind.EXTERNAL_WAIT, 60_000),
            HumanTaskPhase(HumanTaskPhaseKind.HANDLING, 60_000),
        ), HumanTaskStatus.COMPLETED, {"attestation": to_dict(attestation)},
    )
    return InvestigationConfig("bec-pending-collection", "1", 1,
                               VERIFICATION_TIMEOUT_MS, (script,))
