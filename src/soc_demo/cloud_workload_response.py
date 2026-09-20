"""Create an exact-scope network containment proposal from cloud findings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime

from .domain import (
    ActionProposal,
    ActionRisk,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    Entity,
    EntityType,
    EvidenceRef,
    EvidenceStatus,
    Event,
    Judgment,
)
from .errors import WorkflowError
from .experiment import DecisionPostprocessingResult, ReviewSpec


CLOUD_WORKLOAD_RESPONSE_VERSION = "cloud-workload-response-planner-v1"
_GOOGLE_CLOUD = "Google Cloud"
_SERVICE_NOW = "ServiceNow CMDB"


class CloudWorkloadResponsePlanner:
    """Build a canonical network restriction proposal across all model arms."""

    version = CLOUD_WORKLOAD_RESPONSE_VERSION

    def process(
        self,
        decision: DecisionRecord,
        action_proposals: tuple[ActionProposal, ...],
        review_specs: tuple[ReviewSpec, ...],
        case: Case,
        enrichment_attempts: tuple[EnrichmentAttempt, ...],
    ) -> DecisionPostprocessingResult:
        """Replace model-authored actions with a bounded workload proposal."""
        if not isinstance(decision, DecisionRecord) or not isinstance(case, Case):
            raise WorkflowError("process requires a decision and case")
        if not isinstance(action_proposals, tuple) or any(
            not isinstance(item, ActionProposal) for item in action_proposals
        ):
            raise WorkflowError("action_proposals must contain ActionProposal values")
        if not isinstance(review_specs, tuple) or any(
            not isinstance(item, ReviewSpec) for item in review_specs
        ):
            raise WorkflowError("review_specs must contain ReviewSpec values")
        if not isinstance(enrichment_attempts, tuple) or any(
            not isinstance(item, EnrichmentAttempt) for item in enrichment_attempts
        ):
            raise WorkflowError("enrichment_attempts must contain EnrichmentAttempt values")

        proposal = self._plan_restriction(decision, case, enrichment_attempts)
        proposals = (proposal,) if proposal is not None else ()
        reviews = tuple(item for item in review_specs if not item.proposal_ids)
        return DecisionPostprocessingResult(
            decision=replace(
                decision,
                proposed_action_ids=tuple(item.proposal_id for item in proposals),
            ),
            action_proposals=proposals,
            review_specs=reviews,
        )

    def _plan_restriction(
        self,
        decision: DecisionRecord,
        case: Case,
        attempts: tuple[EnrichmentAttempt, ...],
    ) -> ActionProposal | None:
        required = (
            "workload_identity",
            "asset_classification",
            "configuration_integrity",
            "workload_containment_state",
            "containment_eligibility",
        )
        by_id: dict[str, list[Judgment]] = {}
        for judgment in decision.judgments:
            by_id.setdefault(judgment.question_id, []).append(judgment)
        if any(len(by_id.get(question, ())) != 1 for question in required):
            return None
        judgments = {question: by_id[question][0] for question in required}
        required_values = {
            "workload_identity": "resolved",
            "asset_classification": "protected",
            "configuration_integrity": "unauthorized_change",
            "containment_eligibility": "supported",
        }
        if any(
            judgments[question].value != value
            for question, value in required_values.items()
        ):
            return None
        if judgments["workload_containment_state"].value in {"pending", "contained"}:
            return None

        workload = _verified_workload(case, attempts, decision.created_at)
        if workload is None:
            return None
        resource, instance_id, instance_attempt, asset_attempt = workload
        network_plan = _network_plan(case, resource, instance_id, decision.created_at)
        refs = tuple(dict.fromkeys(
            reference
            for question in required
            for reference in judgments[question].evidence_refs
        ))
        refs = tuple(dict.fromkeys((
            *refs,
            EvidenceRef("entity", resource.entity_id),
            EvidenceRef("enrichment", instance_attempt.attempt_id),
            EvidenceRef("enrichment", asset_attempt.attempt_id),
            *(
                (EvidenceRef("event", network_plan[0].event_id),)
                if network_plan is not None else ()
            ),
        )))
        if not refs:
            return None
        plan_digest = network_plan[1] if network_plan is not None else "unplanned"
        digest = hashlib.sha256(
            f"{case.case_id}\0{resource.normalized_value}\0{instance_id}\0{plan_digest}"
            .encode("utf-8")
        ).hexdigest()[:20]
        return ActionProposal(
            proposal_id=f"proposal-restrict-cloud-network-{digest}",
            action_name="restrict_cloud_workload_network",
            target=resource.normalized_value,
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by=self.version,
            created_at=decision.created_at,
            evidence_refs=refs,
        )


def _verified_workload(
    case: Case,
    attempts: tuple[EnrichmentAttempt, ...],
    assessed_at: str,
) -> tuple[Entity, str, EnrichmentAttempt, EnrichmentAttempt] | None:
    resources = tuple(
        item for item in case.entities if item.entity_type is EntityType.CLOUD_RESOURCE
    )
    hosts = tuple(item for item in case.entities if item.entity_type is EntityType.HOST)
    if len(resources) != 1 or len(hosts) != 1:
        return None
    resource, = resources
    host, = hosts
    instance = _latest_attempt(
        attempts, _GOOGLE_CLOUD, "instance_lookup", resource.normalized_value, assessed_at,
    )
    asset = _latest_attempt(
        attempts, _SERVICE_NOW, "configuration_item_lookup", host.normalized_value,
        assessed_at,
    )
    if instance is None or asset is None:
        return None
    instance_response = instance.response
    asset_response = asset.response
    if not isinstance(instance_response, Mapping) or not isinstance(asset_response, Mapping):
        return None
    instance_id = instance_response.get("id")
    resource_path = _resource_path(resource.normalized_value)
    if (
        instance_response.get("name") != host.normalized_value
        or _resource_path(instance_response.get("resource_name")) != resource_path
        or asset_response.get("host_id") != host.normalized_value
        or _resource_path(asset_response.get("resource_name")) != resource_path
        or asset_response.get("instance_id") != instance_id
        or not _identifier(instance_id)
    ):
        return None
    return resource, instance_id, instance, asset


def _latest_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str,
    assessed_at: str,
) -> EnrichmentAttempt | None:
    eligible = tuple(
        item for item in attempts
        if (item.provider, item.operation, item.target) == (provider, operation, target)
        and item.evidence_status is EvidenceStatus.AVAILABLE
        and _time(item.observed_at) <= _time(assessed_at)
    )
    return max(eligible, key=lambda item: _time(item.observed_at), default=None)


def _network_plan(
    case: Case,
    resource: Entity,
    instance_id: str,
    assessed_at: str,
) -> tuple[Event, str] | None:
    matching = tuple(
        event for event in case.events
        if event.event_type == "cloud_network_containment_plan"
        and _time(event.occurred_at) <= _time(assessed_at)
        and event.payload.get("resource_name") == resource.normalized_value
        and event.payload.get("instance_id") == instance_id
    )
    if len(matching) != 1:
        return None
    event, = matching
    serialized = json.dumps(
        dict(event.payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return event, digest


def _resource_path(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    prefix = "//compute.googleapis.com/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    return value if value.startswith("projects/") and not any(
        character.isspace() for character in value
    ) else None


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(
        character.isspace() for character in value
    )


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
