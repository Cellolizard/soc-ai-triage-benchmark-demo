"""Assess cloud workload evidence and route unresolved questions for review."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime

from .decision_provenance import is_decision_model_component
from .api_contracts import PolicyContext
from .cloud_resource_names import cloud_lookup_target_matches
from .decision_contracts import DecisionContract
from .default_enrichment import DefaultEnrichmentPlanner
from .domain import (
    AnalystTier,
    ArtifactRef,
    Case,
    DecisionRecord,
    EnrichmentAttempt,
    Entity,
    EntityType,
    EvidenceRef,
    EvidenceStatus,
    Judgment,
)
from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .lookup_catalog import enrichment_step
from .cloud_workload_decision import cloud_workload_decision_contract
from .sops import ResolvedSopBundle, sop_requirement_ref


CLOUD_WORKLOAD_ASSESSMENT_VERSION = "cloud-workload-assessment-v2"
_GOOGLE_CLOUD = "Google Cloud"
_ASSET_PROVIDER = "ServiceNow CMDB"
_ASSET_OPERATION = "configuration_item_lookup"
_INSTANCE_OPERATION = "instance_lookup"
_RESOURCE_OPERATION = "resource_lookup"
_AUDIT_OPERATION = "audit_log_lookup"
_HOST_PROVIDER = "CrowdStrike"
_HOST_OPERATION = "host_lookup"


class CloudWorkloadAssessmentPolicy:
    """Combine deterministic cloud records with routed model judgments."""

    version = CLOUD_WORKLOAD_ASSESSMENT_VERSION

    def __init__(
        self,
        resolved_sop: ResolvedSopBundle,
        *,
        review_step: ReviewStep,
        question_ids: tuple[str, ...] | None = None,
    ) -> None:
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise WorkflowError("resolved_sop must be a ResolvedSopBundle value")
        if not isinstance(review_step, ReviewStep) or review_step.tier is not AnalystTier.TIER_2:
            raise WorkflowError("cloud workload assessment requires a Tier 2 review step")
        requirements = {item.requirement_id: item for item in resolved_sop.requirements}
        review_ids = ("IR-ID-05", "CW-ID-05")
        if any(
            item not in requirements or not requirements[item].is_mandatory
            for item in review_ids
        ):
            raise WorkflowError("cloud workload assessment requires IR-ID-05 and CW-ID-05")
        self.resolved_sop = resolved_sop
        self.review_step = review_step
        self.contract = cloud_workload_decision_contract()
        self.assessment_contract = (
            self.contract if question_ids is None
            else self.contract.select_questions(question_ids)
        )
        self.review_requirement_refs = tuple(
            sop_requirement_ref(requirements[item], resolved_sop.bundle)
            for item in review_ids
        )

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Add asset, instance, and audit records to the shared default lookups."""
        if not isinstance(case, Case):
            raise WorkflowError("case must be a Case value")
        steps = {
            (step.step_id, step.provider, step.operation, step.target): step
            for step in DefaultEnrichmentPlanner().plan(case)
        }
        for resource in _entities(case, EntityType.CLOUD_RESOURCE):
            step = enrichment_step("lookup_cloud_instance_context", resource.normalized_value)
            steps[(step.step_id, step.provider, step.operation, step.target)] = step
            step = enrichment_step("lookup_cloud_network_policy", resource.normalized_value)
            steps[(step.step_id, step.provider, step.operation, step.target)] = step
        for host in _entities(case, EntityType.HOST):
            step = enrichment_step("lookup_asset_record", host.normalized_value)
            steps[(step.step_id, step.provider, step.operation, step.target)] = step
        for principal in _entities(case, EntityType.USER):
            step = enrichment_step("lookup_cloud_activity", principal.normalized_value)
            steps[(step.step_id, step.provider, step.operation, step.target)] = step
        return tuple(steps[key] for key in sorted(steps))

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Return deterministic judgments for the assigned questions."""
        if not isinstance(context, PolicyContext) or context.logical_time is None:
            raise WorkflowError("cloud assessment requires PolicyContext with logical_time")
        findings = _assess(context)
        judgments = tuple(
            Judgment(
                f"cloud-assessment-{context.case.case_id}-{question.question_id}",
                question.question_id,
                findings[question.question_id][0],
                self.version,
                context.logical_time,
                evidence_refs=findings[question.question_id][1],
            )
            for question in self.assessment_contract.questions
        )
        decision = _decision(context, judgments, self.assessment_contract)
        if len(judgments) != len(self.contract.questions):
            return PolicyResult(decision)
        return self.finalize_routed(decision, context)

    def finalize_routed(
        self,
        decision: DecisionRecord,
        context: PolicyContext,
    ) -> PolicyResult:
        """Validate the shared contract and request review for unresolved evidence."""
        if not isinstance(context, PolicyContext) or context.logical_time is None:
            raise WorkflowError("cloud assessment finalization requires logical_time")
        attempts = _unique_attempts(context)
        findings = _assess(context)
        judgments = tuple(
            replace(
                judgment,
                evidence_refs=_refs((
                    *judgment.evidence_refs,
                    *findings[judgment.question_id][1],
                )),
            )
            if is_decision_model_component(judgment.component)
            and judgment.question_id in findings
            else judgment
            for judgment in decision.judgments
        )
        unresolved = _has_unresolved(judgments, self.contract)
        decision = replace(
            decision,
            judgments=judgments,
            evidence_refs=_refs((
                *decision.evidence_refs,
                *(reference for judgment in judgments for reference in judgment.evidence_refs),
            )),
            abstained=decision.abstained or unresolved,
            escalated=decision.escalated or unresolved,
        )
        self.contract.validate(decision, context.case, attempts)
        review = _unresolved_review(
            decision, self.contract, self.review_step, self.review_requirement_refs,
        )
        return PolicyResult(
            decision,
            review_specs=(review,) if review is not None else (),
            sop_requirement_refs=self.review_requirement_refs,
        )


def _assess(
    context: PolicyContext,
) -> dict[str, tuple[str, tuple[EvidenceRef, ...]]]:
    case = context.case
    now = _time(context.logical_time)
    attempts = _unique_attempts(context)
    resources = _entities(case, EntityType.CLOUD_RESOURCE)
    hosts = _entities(case, EntityType.HOST)
    principals = _entities(case, EntityType.USER)
    resource = resources[0] if len(resources) == 1 else None
    host = hosts[0] if len(hosts) == 1 else None
    principal = principals[0] if len(principals) == 1 else None
    resource_ref = _entity_ref(resource)
    host_ref = _entity_ref(host)
    principal_ref = _entity_ref(principal)
    target = resource.normalized_value if resource is not None else None
    host_id = host.normalized_value if host is not None else None
    principal_id = principal.normalized_value if principal is not None else None
    resource_record = _latest_attempt(
        attempts, _GOOGLE_CLOUD, _RESOURCE_OPERATION, target, now,
    )
    instance = _latest_attempt(attempts, _GOOGLE_CLOUD, _INSTANCE_OPERATION, target, now)
    network_policy = _latest_attempt(
        attempts, _GOOGLE_CLOUD, "network_policy_lookup", target, now,
    )
    asset = _latest_attempt(attempts, _ASSET_PROVIDER, _ASSET_OPERATION, host_id, now)
    audit = _latest_attempt(attempts, _GOOGLE_CLOUD, _AUDIT_OPERATION, principal_id, now)
    host_context = _latest_attempt(attempts, _HOST_PROVIDER, _HOST_OPERATION, host_id, now)
    identity, identity_refs = _workload_identity(
        resource, host, resource_record, instance, asset, resource_ref, host_ref,
    )
    classification, classification_refs = _asset_classification(
        identity, asset, host_id, host_ref,
    )
    configuration, configuration_refs = _configuration_integrity(
        case, resource, host, principal, identity, instance, asset, audit, now,
        _refs((*resource_ref, *host_ref, *principal_ref)),
    )
    containment, containment_refs = _containment_state(
        identity, instance, network_policy, target, resource_ref,
    )
    guest, guest_refs = _guest_execution(
        case, host, identity, instance, host_context, now, host_ref,
    )
    exposure, exposure_refs = _data_exposure(
        case, resource, identity, audit, now, resource_ref,
    )
    eligibility = _containment_eligibility(
        identity, classification, configuration, containment,
    )
    eligibility_refs = _refs((
        *identity_refs, *classification_refs, *configuration_refs, *containment_refs,
    ))
    return {
        "workload_identity": (identity, identity_refs),
        "asset_classification": (classification, classification_refs),
        "configuration_integrity": (configuration, configuration_refs),
        "workload_containment_state": (containment, containment_refs),
        "guest_execution": (guest, guest_refs),
        "data_exposure": (exposure, exposure_refs),
        "containment_eligibility": (eligibility, eligibility_refs),
    }


def _workload_identity(
    resource: Entity | None,
    host: Entity | None,
    resource_record: EnrichmentAttempt | None,
    instance: EnrichmentAttempt | None,
    asset: EnrichmentAttempt | None,
    resource_ref: tuple[EvidenceRef, ...],
    host_ref: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _refs((
        *resource_ref, *host_ref,
        *_attempt_refs(resource_record, ()),
        *_attempt_refs(instance, ()),
        *_attempt_refs(asset, ()),
    ))
    if resource is None or host is None:
        return "unknown", refs
    if not all(_available(item) for item in (resource_record, instance, asset)):
        return "unknown", refs
    target_path = _resource_path(resource.normalized_value)
    resource_response = resource_record.response
    instance_response = instance.response
    asset_response = asset.response
    if not all(isinstance(value, Mapping) for value in (
        resource_response, instance_response, asset_response,
    )):
        return "unknown", refs
    resource_name = resource_response.get("resource_name")
    instance_name = instance_response.get("resource_name")
    asset_name = asset_response.get("resource_name")
    if (
        resource_name != resource.normalized_value
        or _resource_path(instance_name) != target_path
        or _resource_path(asset_name) != target_path
        or instance_response.get("name") != host.normalized_value
        or asset_response.get("host_id") != host.normalized_value
    ):
        return "conflicting", refs
    instance_id = instance_response.get("id")
    if (
        not _identifier(instance_id)
        or asset_response.get("instance_id") != instance_id
        or not _identifier(asset_response.get("configuration_item_id"))
        or not _identifier(asset_response.get("owner_identity"))
        or not _identifier(asset_response.get("record_version"))
    ):
        return "unknown", refs
    return "resolved", refs


def _asset_classification(
    identity: str,
    asset: EnrichmentAttempt | None,
    host_id: str | None,
    host_ref: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _attempt_refs(asset, host_ref)
    if identity != "resolved" or not _available(asset):
        return "unknown", refs
    response = asset.response
    if not isinstance(response, Mapping) or response.get("host_id") != host_id:
        return "unknown", refs
    classification = response.get("classification")
    if classification in {"ordinary", "protected"}:
        return classification, refs
    return "unknown", refs


def _configuration_integrity(
    case: Case,
    resource: Entity | None,
    host: Entity | None,
    principal: Entity | None,
    identity: str,
    instance: EnrichmentAttempt | None,
    asset: EnrichmentAttempt | None,
    audit: EnrichmentAttempt | None,
    now: datetime,
    entity_refs: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _refs((
        *entity_refs,
        *_attempt_refs(instance, ()),
        *_attempt_refs(asset, ()),
        *_attempt_refs(audit, ()),
    ))
    if (
        identity != "resolved" or resource is None or host is None or principal is None
        or not all(_available(item) for item in (instance, asset, audit))
    ):
        return "uncertain", refs
    audit_entries = _audit_entries(audit)
    instance_metadata = _metadata_items(instance.response)
    asset_response = asset.response
    related = tuple(
        event for event in case.events
        if event.event_type == "recorded_change_authorization_review"
        and _time(event.occurred_at) <= now
        and _resource_path(event.payload.get("resource_name"))
        == _resource_path(resource.normalized_value)
    )
    if len(related) != 1 or not isinstance(asset_response, Mapping):
        return "uncertain", refs
    event = related[0]
    payload = event.payload
    matching_logs = tuple(
        entry for entry in audit_entries
        if entry.get("insertId") == payload.get("audit_insert_id")
    )
    if len(matching_logs) != 1:
        return "uncertain", _refs((*refs, EvidenceRef("event", event.event_id)))
    entry = matching_logs[0]
    proto_payload = entry.get("protoPayload")
    authentication = (
        proto_payload.get("authenticationInfo")
        if isinstance(proto_payload, Mapping) else None
    )
    status = (
        proto_payload.get("status")
        if isinstance(proto_payload, Mapping) else None
    )
    identity_matches = (
        isinstance(authentication, Mapping)
        and authentication.get("principalEmail") == principal.normalized_value
    )
    operation_matches = (
        isinstance(proto_payload, Mapping)
        and proto_payload.get("methodName") == "v1.compute.instances.setMetadata"
        and _resource_path(proto_payload.get("resourceName"))
        == _resource_path(resource.normalized_value)
        and isinstance(status, Mapping) and status.get("code") == 0
    )
    owner_matches = (
        payload.get("signer_identity") == asset_response.get("owner_identity")
        and payload.get("instance_id") == asset_response.get("instance_id")
        and _identifier(payload.get("record_id"))
        and _identifier(payload.get("record_version"))
        and isinstance(payload.get("signer_role"), str)
        and bool(payload["signer_role"].strip())
    )
    metadata_matches = (
        payload.get("reviewed_metadata_key") in instance_metadata
        and instance_metadata.get(payload.get("reviewed_metadata_key"))
        == payload.get("reviewed_value")
    )
    event_ref = EvidenceRef("event", event.event_id)
    refs = _refs((*refs, event_ref))
    if not all((identity_matches, operation_matches, owner_matches, metadata_matches)):
        return "uncertain", refs
    if payload.get("response_approval") is not False:
        return "uncertain", refs
    if payload.get("decision") == "unauthorized":
        return "unauthorized_change", refs
    if payload.get("decision") == "authorized":
        return "authorized_change", refs
    return "uncertain", refs


def _containment_state(
    identity: str,
    instance: EnrichmentAttempt | None,
    network_policy: EnrichmentAttempt | None,
    resource_name: str | None,
    resource_ref: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _refs((
        *_attempt_refs(instance, resource_ref),
        *_attempt_refs(network_policy, ()),
    ))
    if identity != "resolved" or not _available(instance) or not _available(network_policy):
        return "unknown", refs
    instance_response = instance.response
    response = network_policy.response
    if (
        not isinstance(instance_response, Mapping)
        or not isinstance(response, Mapping)
        or _resource_path(response.get("resource_name")) != _resource_path(resource_name)
        or response.get("instance_id") != instance_response.get("id")
        or response.get("effective_policy_coverage") != "complete"
    ):
        return "unknown", refs
    state = response.get("network_containment_state")
    if state in {"not_contained", "pending", "contained"}:
        return state, refs
    return "unknown", refs


def _guest_execution(
    case: Case,
    host: Entity | None,
    identity: str,
    instance: EnrichmentAttempt | None,
    host_context: EnrichmentAttempt | None,
    now: datetime,
    host_ref: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _refs((
        *host_ref, *_attempt_refs(instance, ()), *_attempt_refs(host_context, ()),
    ))
    if identity != "resolved" or host is None:
        return "unknown", refs
    execution_events = tuple(
        event for event in case.events
        if event.event_type in {"process_execution", "suspicious_process_execution"}
        and event.payload.get("device_id") == host.normalized_value
        and _time(event.occurred_at) <= now
    )
    if execution_events:
        value = "confirmed" if any(
            event.payload.get("execution_status") == "observed"
            for event in execution_events
        ) else "suspected"
        refs = _refs((*refs, *(EvidenceRef("event", item.event_id)
                               for item in execution_events)))
        return value, refs
    if _available(host_context) and isinstance(host_context.response, Mapping):
        if host_context.response.get("host_id") != host.normalized_value:
            return "unknown", refs
        value = host_context.response.get("guest_execution_state")
        if value in {"confirmed", "suspected"}:
            return value, refs
        if (
            value == "not_observed"
            and host_context.response.get("process_telemetry_coverage") == "complete"
        ):
            return "not_observed", refs
    if _available(instance) and isinstance(instance.response, Mapping):
        value = instance.response.get("guest_execution_state")
        if value in {"confirmed", "suspected"}:
            return value, refs
    return "unknown", refs


def _data_exposure(
    case: Case,
    resource: Entity | None,
    identity: str,
    audit: EnrichmentAttempt | None,
    now: datetime,
    resource_ref: tuple[EvidenceRef, ...],
) -> tuple[str, tuple[EvidenceRef, ...]]:
    refs = _attempt_refs(audit, resource_ref)
    if identity != "resolved" or resource is None:
        return "unknown", refs
    exposure_events = tuple(
        event for event in case.events
        if event.event_type == "cloud_data_access"
        and event.payload.get("resource_name") == resource.normalized_value
        and _time(event.occurred_at) <= now
    )
    confirmed = tuple(
        event for event in exposure_events
        if event.payload.get("access_authorized") is False
        and event.payload.get("sensitive_data") is True
    )
    if confirmed:
        refs = _refs((*refs, *(EvidenceRef("event", item.event_id) for item in confirmed)))
        return "confirmed", refs
    return "unknown", refs


def _containment_eligibility(
    identity: str,
    classification: str,
    configuration: str,
    state: str,
) -> str:
    if state in {"pending", "contained"}:
        return "not_supported"
    if configuration == "authorized_change":
        return "not_supported"
    if (
        identity == "resolved"
        and classification in {"ordinary", "protected"}
        and configuration == "unauthorized_change"
    ):
        return "supported"
    return "unknown"


def _audit_entries(attempt: EnrichmentAttempt | None) -> tuple[Mapping, ...]:
    if not _available(attempt) or not isinstance(attempt.response, Mapping):
        return ()
    entries = attempt.response.get("entries")
    if not isinstance(entries, list):
        return ()
    return tuple(item for item in entries if isinstance(item, Mapping))


def _metadata_items(response: Mapping | None) -> Mapping:
    if not isinstance(response, Mapping):
        return {}
    metadata = response.get("metadata")
    items = metadata.get("items") if isinstance(metadata, Mapping) else None
    if not isinstance(items, list):
        return {}
    return {
        item["key"]: item["value"] for item in items
        if isinstance(item, Mapping)
        and _identifier(item.get("key"))
        and isinstance(item.get("value"), str)
    }


def _decision(
    context: PolicyContext,
    judgments: tuple[Judgment, ...],
    contract: DecisionContract,
) -> DecisionRecord:
    questions = {item.question_id: item for item in contract.questions}
    unresolved = any(
        item.value in {questions[item.question_id].uncertain_value, "suspected"}
        for item in judgments
    )
    return DecisionRecord(
        decision_id=f"cloud-workload-assessment-{context.case.case_id}",
        component=CLOUD_WORKLOAD_ASSESSMENT_VERSION,
        created_at=context.logical_time,
        judgments=judgments,
        evidence_refs=_refs(ref for item in judgments for ref in item.evidence_refs),
        abstained=unresolved,
        escalated=unresolved,
    )


def _unresolved_review(
    decision: DecisionRecord,
    contract: DecisionContract,
    review_step: ReviewStep,
    requirement_refs: tuple[ArtifactRef, ...],
) -> ReviewSpec | None:
    question_by_id = {item.question_id: item for item in contract.questions}
    unresolved = tuple(
        item for item in decision.judgments
        if item.value in {question_by_id[item.question_id].uncertain_value, "suspected"}
    )
    if not unresolved:
        return None
    details = "; ".join(f"{item.question_id}: {item.value}" for item in unresolved)
    return ReviewSpec(
        "cloud-workload-assessment-review",
        "Tier 2 review is required to record evidence gaps and next steps: " + details,
        ("continue_investigation", "escalate"),
        (review_step,),
        requirement_refs=requirement_refs,
        evidence_refs=_refs(ref for item in unresolved for ref in item.evidence_refs),
    )


def _has_unresolved(judgments: tuple[Judgment, ...], contract: DecisionContract) -> bool:
    question_by_id = {item.question_id: item for item in contract.questions}
    return any(
        judgment.value in {
            question_by_id[judgment.question_id].uncertain_value,
            "suspected",
        }
        for judgment in judgments
    )


def _entities(case: Case, entity_type: EntityType) -> tuple[Entity, ...]:
    return tuple(item for item in case.entities if item.entity_type is entity_type)


def _entity_ref(entity: Entity | None) -> tuple[EvidenceRef, ...]:
    return () if entity is None else (EvidenceRef("entity", entity.entity_id),)


def _available(attempt: EnrichmentAttempt | None) -> bool:
    return attempt is not None and attempt.evidence_status is EvidenceStatus.AVAILABLE


def _attempt_refs(
    attempt: EnrichmentAttempt | None,
    refs: tuple[EvidenceRef, ...],
) -> tuple[EvidenceRef, ...]:
    if attempt is None:
        return refs
    return _refs((*refs, EvidenceRef("enrichment", attempt.attempt_id)))


def _latest_attempt(
    attempts: tuple[EnrichmentAttempt, ...],
    provider: str,
    operation: str,
    target: str | None,
    now: datetime,
) -> EnrichmentAttempt | None:
    if target is None:
        return None
    matches = tuple(
        item for item in attempts
        if (item.provider, item.operation) == (provider, operation)
        and cloud_lookup_target_matches(provider, operation, item.target, target)
        and _time(item.observed_at) <= now
    )
    return max(matches, key=lambda item: _time(item.observed_at), default=None)


def _unique_attempts(context: PolicyContext) -> tuple[EnrichmentAttempt, ...]:
    attempts = tuple(context.evidence_by_step.values())
    ids = tuple(item.attempt_id for item in attempts)
    if len(ids) != len(set(ids)):
        raise WorkflowError("evidence attempts must have unique IDs")
    return attempts


def _resource_path(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    prefix = "//compute.googleapis.com/"
    if value.startswith(prefix):
        value = value[len(prefix):]
    if not value.startswith("projects/") or any(char.isspace() for char in value):
        return None
    return value


def _refs(values) -> tuple[EvidenceRef, ...]:
    return tuple(dict.fromkeys(values))


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(
        character.isspace() for character in value
    )


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))
