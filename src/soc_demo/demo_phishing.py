"""Provide a synthetic phishing fixture and bounded proposal policies."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from .api_contracts import PolicyContext
from .api_llm_typesafe import TypeSafeValidationContext
from .api_typesafe import TypeSafePolicyContext
from .domain import (
    ActionProposal,
    ActionRisk,
    AnalystTier,
    ArtifactRef,
    Case,
    DecisionRecord,
    EvidenceRef,
    Judgment,
    Scenario,
    to_dict,
)
from .enrichment_plan import EnrichmentStep
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .scenarios import load_scenario
from .sops import (
    ResolvedSopBundle,
    load_sop_bundle,
    resolve_sop_bundle,
    sop_requirement_ref,
)
from .typesafe import NoulAnswer, NoulQuestion, TypeSafeQuestion

PHISHING_TIMESTAMP = "2026-09-16T12:00:00+00:00"
_URL = "https://example.invalid/login"
_STEP_ID = "url-reputation"
_FIXTURE_ID = "fixture-demo-url-reputation"
_PROPOSAL_ID = "proposal-demo-block-url"
_REVIEW_ID = "review-demo-block-url"
_COMPONENT = "synthetic-phishing-policy"
_APPROVAL_ID = "general-tier2-approval"
_REQUIREMENT_IDS = (
    _APPROVAL_ID,
    "general-missing-evidence",
    "phishing-url-reputation",
    "phishing-block-url",
)


def _load_sops() -> ResolvedSopBundle:
    assets = files("soc_demo").joinpath("demo_assets")
    parent = load_sop_bundle({
        "bundle_id": "demo-general-handling",
        "version": "1.0",
        "root_document_id": "general-handling",
        "documents": [{
            "document_id": "general-handling",
            "title": "General alert handling",
            "version": "1.0",
            "content_markdown": assets.joinpath("general-handling.md").read_text("utf-8"),
        }],
        "requirements": [{
            "requirement_id": _APPROVAL_ID,
            "document_id": "general-handling",
            "kind": "approval",
            "statement": "Require one Tier 2 approval review before a high-risk URL block.",
        }, {
            "requirement_id": "general-missing-evidence",
            "document_id": "general-handling",
            "kind": "stop_condition",
            "statement": "Abstain when required evidence is missing or unexpected.",
        }],
    })
    parent_ref = ArtifactRef(parent.bundle_id, parent.version, parent.content_hash)
    parent_document = parent.documents[0]
    child = load_sop_bundle({
        "bundle_id": "demo-phishing-handling",
        "version": "1.0",
        "root_document_id": "phishing-handling",
        "parent_bundle_ref": to_dict(parent_ref),
        "documents": [to_dict(parent_document), {
            "document_id": "phishing-handling",
            "title": "Phishing URL triage",
            "version": "1.0",
            "content_markdown": assets.joinpath("phishing.md").read_text("utf-8"),
            "parent_document_ref": to_dict(ArtifactRef(
                parent_document.document_id, parent_document.version, parent_document.content_hash,
            )),
        }],
        "requirements": [{
            "requirement_id": "phishing-url-reputation",
            "document_id": "phishing-handling",
            "kind": "evidence",
            "statement": "Require available malicious VirusTotal url_lookup evidence for the URL.",
        }, {
            "requirement_id": "phishing-block-url",
            "document_id": "phishing-handling",
            "kind": "action",
            "statement": "Propose one high-risk block_url with approval required.",
        }],
    })
    return resolve_sop_bundle(child, {parent_ref: parent})


def load_phishing_example() -> tuple[Scenario, ResolvedSopBundle]:
    """Load the packaged case and resolve inherited SOP requirements."""
    resolved = _load_sops()
    payload = json.loads(
        files("soc_demo").joinpath("demo_assets").joinpath("phishing.json").read_text("utf-8")
    )
    bundle = resolved.bundle
    payload["sop_bundle_ref"] = to_dict(
        ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash)
    )
    return load_scenario(payload), resolved


class PhishingPolicy:
    """Apply the packaged evidence rule and propose an approval-gated URL block."""

    def __init__(self, resolved_sop: ResolvedSopBundle) -> None:
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise TypeError("resolved_sop must be a ResolvedSopBundle")
        if resolved_sop != _load_sops():
            raise ValueError("PhishingPolicy requires the packaged synthetic SOP bundle")
        self.resolved_sop = resolved_sop
        self.requirement_refs = {
            requirement.requirement_id: sop_requirement_ref(requirement, resolved_sop.bundle)
            for requirement in resolved_sop.requirements
        }

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Plan one fixture lookup for the single reported example URL."""
        if _case_target(to_dict(case)) is None:
            return ()
        return (EnrichmentStep(_STEP_ID, "VirusTotal", "url_lookup", _URL, _FIXTURE_ID),)

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Require available malicious reputation before proposing containment."""
        evidence = {key: to_dict(attempt) for key, attempt in context.evidence_by_step.items()}
        if _case_target(to_dict(context.case)) is None or not _malicious_evidence(evidence):
            return _abstain()
        attempt = context.evidence_by_step[_STEP_ID]
        return self._positive((EvidenceRef("enrichment", attempt.attempt_id),))

    def _review(self) -> ReviewSpec:
        return ReviewSpec(
            review_id=_REVIEW_ID,
            reason="Require Tier 2 approval for the synthetic URL block proposal.",
            permitted_responses=("approve", "reject"),
            steps=(ReviewStep(AnalystTier.TIER_2, 60_000, 120_000),),
            proposal_ids=(_PROPOSAL_ID,),
            requirement_refs=(self.requirement_refs[_APPROVAL_ID],),
        )

    def _positive(self, evidence_refs: tuple[EvidenceRef, ...]) -> PolicyResult:
        proposal = ActionProposal(
            _PROPOSAL_ID, "block_url", _URL, ActionRisk.HIGH, True,
            _COMPONENT, PHISHING_TIMESTAMP, evidence_refs,
        )
        return PolicyResult(
            decision=DecisionRecord(
                decision_id="decision-demo-phishing",
                component=_COMPONENT,
                created_at=PHISHING_TIMESTAMP,
                judgments=(Judgment(
                    "judgment-demo-malicious", "is_malicious", "malicious", _COMPONENT,
                    PHISHING_TIMESTAMP, evidence_refs=evidence_refs,
                ),),
                proposed_action_ids=(_PROPOSAL_ID,),
                evidence_refs=evidence_refs,
            ),
            action_proposals=(proposal,),
            review_specs=(self._review(),),
            matched_rule_ids=("phishing-url-reputation", "phishing-block-url"),
            sop_requirement_refs=tuple(self.requirement_refs[key] for key in _REQUIREMENT_IDS),
        )

    def scripted_output(self, case: Case) -> dict[str, Any]:
        """Return deliberate mock output, not an evidence evaluation or accuracy label."""
        result = (
            self._positive((EvidenceRef("case", case.case_id),))
            if _case_target(to_dict(case)) is not None else _abstain()
        )
        return {
            "judgments": [to_dict(item) for item in result.decision.judgments],
            "evidence_refs": [to_dict(item) for item in result.decision.evidence_refs],
            "action_proposals": [to_dict(item) for item in result.action_proposals],
            "reviews": [to_dict(item) for item in result.review_specs],
            "abstained": result.decision.abstained,
            "escalated": result.decision.escalated,
        }


@dataclass(frozen=True)
class PhishingTypeSafePolicy:
    """Require an illustrative affirmative switch and the evidence policy."""

    policy: PhishingPolicy

    def evaluate(self, context: TypeSafePolicyContext) -> PolicyResult:
        """Abstain unless is_malicious is an affirmative Noul answer."""
        if not _affirmative(context.response.answers, "is_malicious"):
            return _abstain()
        return self.policy.evaluate(PolicyContext(context.case, context.evidence_by_step))


@dataclass(frozen=True)
class PhishingValidationPolicy:
    """Check the fixture evidence and approval shape, not complete SOP compliance."""

    policy: PhishingPolicy

    def evaluate(self, context: TypeSafeValidationContext) -> PolicyResult:
        """Accept only affirmative validation with the required proposal and review."""
        state = context.request.state
        candidate = context.candidate
        if (
            not isinstance(state, Mapping)
            or not _affirmative(context.response.answers, "sop_compliant")
            or _case_target(state.get("case")) is None
            or not _contains_malicious_evidence(state.get("enrichment"))
            or candidate.decision.abstained
            or len(candidate.action_proposals) != 1
            or len(candidate.review_specs) != 1
        ):
            return _abstain()
        proposal = candidate.action_proposals[0]
        review = candidate.review_specs[0]
        required_review = self.policy._review()
        if (
            proposal.proposal_id != _PROPOSAL_ID
            or proposal.action_name != "block_url"
            or proposal.target != _URL
            or proposal.risk is not ActionRisk.HIGH
            or proposal.requires_approval is not True
            or candidate.decision.proposed_action_ids != (_PROPOSAL_ID,)
            or review.review_id != required_review.review_id
            or review.proposal_ids != required_review.proposal_ids
            or review.steps != required_review.steps
            or review.permitted_responses != required_review.permitted_responses
            or review.requirement_refs != required_review.requirement_refs
        ):
            return _abstain()
        return candidate


class PhishingQuestions:
    """Ask bounded questions against the supplied case, evidence, and SOP state."""

    def plan(self, state: Mapping[str, Any]) -> Mapping[str, TypeSafeQuestion]:
        """Select proposal validation when the state contains a candidate."""
        if "candidate" in state:
            return {"sop_compliant": NoulQuestion(
                "Using case, enrichment, sop, and candidate, does this fixture have available "
                "malicious VirusTotal url_lookup evidence for the reported URL and exactly one "
                "high-risk block_url proposal requiring approval, with one inherited Tier 2 "
                "approve/reject review linked to the proposal and SOP requirement? Require "
                "60000 ms queue and 120000 ms handling. Check only this bounded gate shape; "
                "do not infer complete SOP compliance. Missing or unexpected data is false.",
            )}
        return {"is_malicious": NoulQuestion(
            "Using case, enrichment, and sop, is the reported URL supported by an available "
            "VirusTotal url_lookup result with reputation equal to malicious, as required by "
            "phishing-url-reputation? Missing, unavailable, stale, conflicting, unexpected, "
            "or nonmalicious evidence is false. An affirmative answer does not authorize action.",
        )}


def _case_target(case: Any) -> str | None:
    if not isinstance(case, Mapping):
        return None
    entities = case.get("entities")
    alerts = case.get("alerts")
    if not isinstance(entities, (list, tuple)) or not isinstance(alerts, (list, tuple)):
        return None
    if len(entities) != 1 or len(alerts) != 1:
        return None
    entity, alert = entities[0], alerts[0]
    if not isinstance(entity, Mapping) or not isinstance(alert, Mapping):
        return None
    if (
        entity.get("entity_type") == "url"
        and entity.get("normalized_value") == _URL
        and entity.get("value") == _URL
        and alert.get("alert_type") == "user_reported_phishing"
        and alert.get("entity_ids") in ([entity.get("entity_id")], (entity.get("entity_id"),))
        and entity.get("entity_id") is not None
    ):
        return _URL
    return None


def _malicious_evidence(evidence: Any) -> bool:
    if not isinstance(evidence, Mapping) or set(evidence) != {_STEP_ID}:
        return False
    return _is_malicious_attempt(evidence[_STEP_ID])


def _contains_malicious_evidence(evidence: Any) -> bool:
    if not isinstance(evidence, Mapping):
        return False
    matches = tuple(attempt for attempt in evidence.values() if _is_malicious_attempt(attempt))
    return len(matches) == 1


def _is_malicious_attempt(attempt: Any) -> bool:
    if not isinstance(attempt, Mapping):
        return False
    response = attempt.get("response")
    return (
        attempt.get("fixture_id") == _FIXTURE_ID
        and attempt.get("provider") == "VirusTotal"
        and attempt.get("operation") == "url_lookup"
        and attempt.get("target") == _URL
        and attempt.get("evidence_status") == "available"
        and attempt.get("error_code") is None
        and isinstance(response, Mapping)
        and response.get("reputation") == "malicious"
    )


def _affirmative(answers: Mapping[str, Any], key: str) -> bool:
    answer = answers.get(key)
    return isinstance(answer, NoulAnswer) and answer.noul == 1


def _abstain() -> PolicyResult:
    return PolicyResult(DecisionRecord(
        decision_id="decision-demo-phishing-abstain",
        component=_COMPONENT,
        created_at=PHISHING_TIMESTAMP,
        abstained=True,
    ))
