"""Typed records shared by the SOC triage experiment."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from enum import Enum
from typing import Any


class SchemaError(ValueError):
    """Raised when a domain record violates an invariant."""


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ScenarioFamily(str, Enum):
    PHISHING = "phishing"
    ENDPOINT_MALWARE = "endpoint_malware"
    COMPROMISED_CLOUD_WORKLOAD = "compromised_cloud_workload"
    INSIDER_RISK = "insider_risk"
    DLP_EXFILTRATION = "dlp_exfiltration"


class EntityType(str, Enum):
    IP_ADDRESS = "ip_address"
    FILE_HASH = "file_hash"
    URL = "url"
    HOST = "host"
    USER = "user"
    EMAIL_ADDRESS = "email_address"
    CLOUD_RESOURCE = "cloud_resource"
    APPLICATION = "application"
    DATASET = "dataset"


class CaseStatus(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    PENDING_REVIEW = "pending_review"
    CLOSED = "closed"


class EvidenceStatus(str, Enum):
    AVAILABLE = "available"
    NEGATIVE = "negative"
    MISSING = "missing"
    STALE = "stale"
    CONFLICTING = "conflicting"
    UNAVAILABLE = "unavailable"


class EnrichmentAccess(str, Enum):
    NONE = "none"
    PRECOMPUTED = "precomputed"
    MCP_TOOLS = "mcp_tools"


class InitialContext(str, Enum):
    ALERT_AND_CASE = "alert_and_case"
    STRUCTURED_ENRICHMENT = "structured_enrichment"


class ExperimentArm(str, Enum):
    API_ONLY = "api_only"
    LLM_ONLY = "llm_only"
    API_LLM = "api_llm"
    API_LLM_TYPESAFE = "api_llm_typesafe"
    API_TYPESAFE = "api_typesafe"
    API_GEMINI_DECISION = "api_gemini_decision"
    API_LLM_GEMINI_DECISION = "api_llm_gemini_decision"


class RunMode(str, Enum):
    MOCK = "mock"
    REPLAY = "replay"
    LIVE = "live"


class CacheMode(str, Enum):
    COLD = "cold"
    WARM = "warm"


class TypeSafePlacement(str, Enum):
    PRIMARY_DECISION = "primary_decision"
    ROUTING = "routing"
    VALIDATION = "validation"
    SOP_CHECK = "sop_check"
    FALLBACK = "fallback"


class RequirementKind(str, Enum):
    APPLICABILITY = "applicability"
    EVIDENCE = "evidence"
    ACTION = "action"
    APPROVAL = "approval"
    PROHIBITED_ACTION = "prohibited_action"
    STOP_CONDITION = "stop_condition"
    AUDIT = "audit"


class ActionRisk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ActionGateOutcome(str, Enum):
    """Represent whether a deterministic action gate accepts a proposal."""

    ALLOWED = "allowed"
    BLOCKED = "blocked"


class ActionRoutingStatus(str, Enum):
    """Describe the next authority step for a gated proposal."""

    A2_APPROVAL_PENDING = "a2_approval_pending"
    A3_APPROVAL_PENDING = "a3_approval_pending"
    LEGAL_DIRECTION_PENDING = "legal_direction_pending"
    UNRESOLVED = "unresolved"


class ActionGateConditionStatus(str, Enum):
    """Describe a checked requirement as met, unmet, or not established."""

    MET = "met"
    NOT_MET = "not_met"
    UNKNOWN = "unknown"


class ActionAttemptStatus(str, Enum):
    BLOCKED = "blocked"
    EXECUTED = "executed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ReviewOutcome(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    EXPIRED = "expired"
    COMPLETED = "completed"


class AnalystTier(str, Enum):
    TIER_1 = "tier_1"
    TIER_2 = "tier_2"
    TIER_3 = "tier_3"


class ApprovalRole(str, Enum):
    """Identify human authority independently of analyst escalation tiers."""

    SECURITY_TIER_2 = "security_tier_2"
    INCIDENT_LEAD_TIER_3 = "incident_lead_tier_3"
    SERVICE_OWNER = "service_owner"
    LEGAL = "legal"
    PAYMENT_AUTHORITY = "payment_authority"


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"{name} must be a non-empty string")


def _require_id(value: str, name: str) -> None:
    _require_text(value, name)
    if any(character.isspace() for character in value):
        raise SchemaError(f"{name} must not contain whitespace")


def _parse_timestamp(value: str, name: str) -> datetime:
    _require_text(value, name)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise SchemaError(f"{name} must be an ISO 8601 timestamp") from error
    if parsed.tzinfo is None:
        raise SchemaError(f"{name} must include a timezone")
    return parsed


def _require_timestamp(value: str, name: str) -> None:
    _parse_timestamp(value, name)


def _require_nonnegative(value: int | float, name: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise SchemaError(f"{name} must be a non-negative number")


def _require_nonnegative_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SchemaError(f"{name} must be a non-negative integer")


def _require_positive_integer(value: int, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise SchemaError(f"{name} must be a positive integer")


def _require_probability(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
        raise SchemaError(f"{name} must be between 0 and 1")


def _require_unique(values: tuple[Any, ...], name: str) -> None:
    if len(values) != len(set(values)):
        raise SchemaError(f"{name} must not contain duplicate values")


def _has_cycle(graph: Mapping[str, set[str]]) -> bool:
    """Return whether a directed graph contains a cycle."""
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        if any(visit(child) for child in graph[node]):
            return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(visit(node) for node in graph)


def _require_mapping(value: Mapping[str, Any], name: str) -> None:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{name} must be a mapping")


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    artifact_id: str
    version: str
    content_hash: str

    def __post_init__(self) -> None:
        _require_id(self.artifact_id, "artifact_id")
        _require_text(self.version, "version")
        _require_text(self.content_hash, "content_hash")


@dataclass(frozen=True, slots=True)
class SyntheticEnvironment:
    environment_id: str
    enterprise_name: str
    jurisdictions: tuple[str, ...]
    security_executive: str
    it_executive: str
    teams: tuple[str, ...]
    technology_systems: tuple[str, ...]
    sensitive_enclaves: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id(self.environment_id, "environment_id")
        _require_text(self.enterprise_name, "enterprise_name")
        _require_text(self.security_executive, "security_executive")
        _require_text(self.it_executive, "it_executive")
        for field_name, values in (
            ("jurisdictions", self.jurisdictions),
            ("teams", self.teams),
            ("technology_systems", self.technology_systems),
            ("sensitive_enclaves", self.sensitive_enclaves),
        ):
            if not values:
                raise SchemaError(f"{field_name} must not be empty")
            for value in values:
                _require_text(value, f"{field_name} value")
            _require_unique(values, field_name)


@dataclass(frozen=True, slots=True)
class Entity:
    entity_id: str
    source_namespace: str
    entity_type: EntityType
    value: str
    normalized_value: str
    labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.entity_id, "entity_id")
        _require_text(self.source_namespace, "source_namespace")
        _require_text(self.value, "value")
        _require_text(self.normalized_value, "normalized_value")
        for label in self.labels:
            _require_text(label, "label")
        _require_unique(self.labels, "labels")


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    source_namespace: str
    event_type: str
    occurred_at: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.event_id, "event_id")
        _require_text(self.source_namespace, "source_namespace")
        _require_text(self.event_type, "event_type")
        _require_timestamp(self.occurred_at, "occurred_at")
        _require_mapping(self.payload, "payload")


@dataclass(frozen=True, slots=True)
class Alert:
    alert_id: str
    source_namespace: str
    source_product: str
    alert_type: str
    severity: Severity
    created_at: str
    event_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    raw_payload: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.alert_id, "alert_id")
        _require_text(self.source_namespace, "source_namespace")
        _require_text(self.source_product, "source_product")
        _require_text(self.alert_type, "alert_type")
        _require_timestamp(self.created_at, "created_at")
        _require_unique(self.event_ids, "event_ids")
        _require_unique(self.entity_ids, "entity_ids")
        _require_mapping(self.raw_payload, "raw_payload")
        for tag in self.tags:
            _require_text(tag, "tag")
        _require_unique(self.tags, "tags")


@dataclass(frozen=True, slots=True)
class Case:
    case_id: str
    status: CaseStatus
    opened_at: str
    alerts: tuple[Alert, ...]
    events: tuple[Event, ...]
    entities: tuple[Entity, ...]

    def __post_init__(self) -> None:
        _require_id(self.case_id, "case_id")
        _require_timestamp(self.opened_at, "opened_at")
        if not self.alerts:
            raise SchemaError("alerts must not be empty")
        alert_keys = tuple((alert.source_namespace, alert.alert_id) for alert in self.alerts)
        event_keys = tuple((event.source_namespace, event.event_id) for event in self.events)
        entity_keys = tuple((entity.source_namespace, entity.entity_id) for entity in self.entities)
        _require_unique(alert_keys, "alert keys")
        _require_unique(event_keys, "event keys")
        _require_unique(entity_keys, "entity keys")
        event_key_set = set(event_keys)
        entity_key_set = set(entity_keys)
        for alert in self.alerts:
            alert_event_keys = {
                (alert.source_namespace, event_id) for event_id in alert.event_ids
            }
            alert_entity_keys = {
                (alert.source_namespace, entity_id) for entity_id in alert.entity_ids
            }
            if not alert_event_keys.issubset(event_key_set):
                raise SchemaError(f"alert {alert.alert_id} references an unknown event")
            if not alert_entity_keys.issubset(entity_key_set):
                raise SchemaError(f"alert {alert.alert_id} references an unknown entity")


@dataclass(frozen=True, slots=True)
class FaultInjection:
    """Inject a fault after N provider calls per fixture; zero targets its first call."""

    fault_id: str
    operation: str
    trigger_after_attempt: int
    outcome: EvidenceStatus
    delay_ms: int = 0
    error_code: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.fault_id, "fault_id")
        _require_text(self.operation, "operation")
        _require_nonnegative_integer(self.trigger_after_attempt, "trigger_after_attempt")
        _require_nonnegative_integer(self.delay_ms, "delay_ms")
        if self.error_code is not None:
            _require_text(self.error_code, "error_code")


@dataclass(frozen=True, slots=True)
class EnrichmentFixture:
    fixture_id: str
    provider: str
    operation: str
    target: str
    observed_at: str
    evidence_status: EvidenceStatus
    modeled_latency_ms: int
    response: Mapping[str, Any] | None = None
    fault: FaultInjection | None = None
    usage_units: float = 0
    cost_usd: float | None = 0

    def __post_init__(self) -> None:
        _require_id(self.fixture_id, "fixture_id")
        _require_text(self.provider, "provider")
        _require_text(self.operation, "operation")
        _require_text(self.target, "target")
        _require_timestamp(self.observed_at, "observed_at")
        _require_nonnegative_integer(self.modeled_latency_ms, "modeled_latency_ms")
        if self.response is not None:
            _require_mapping(self.response, "response")
        _require_nonnegative(self.usage_units, "usage_units")
        if self.cost_usd is not None:
            _require_nonnegative(self.cost_usd, "cost_usd")


@dataclass(frozen=True, slots=True)
class EnrichmentAttempt:
    attempt_id: str
    fixture_id: str
    provider: str
    operation: str
    target: str
    attempted_at: str
    observed_at: str
    evidence_status: EvidenceStatus
    attempt_number: int
    simulated_latency_ms: int
    actual_latency_ms: int | None = None
    cache_hit: bool = False
    response: Mapping[str, Any] | None = None
    usage_units: float | None = None
    cost_usd: float | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.attempt_id, "attempt_id")
        _require_id(self.fixture_id, "fixture_id")
        _require_text(self.provider, "provider")
        _require_text(self.operation, "operation")
        _require_text(self.target, "target")
        _require_timestamp(self.attempted_at, "attempted_at")
        _require_timestamp(self.observed_at, "observed_at")
        _require_positive_integer(self.attempt_number, "attempt_number")
        _require_nonnegative_integer(self.simulated_latency_ms, "simulated_latency_ms")
        if self.actual_latency_ms is not None:
            _require_nonnegative_integer(self.actual_latency_ms, "actual_latency_ms")
        if self.response is not None:
            _require_mapping(self.response, "response")
        if self.usage_units is not None:
            _require_nonnegative(self.usage_units, "usage_units")
        if self.cost_usd is not None:
            _require_nonnegative(self.cost_usd, "cost_usd")
        if self.error_code is not None:
            _require_text(self.error_code, "error_code")


@dataclass(frozen=True, slots=True)
class GroundTruthJudgment:
    """Define the accepted values for one atomic scenario judgment."""

    question_id: str
    accepted_values: tuple[str, ...]
    rationale: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.question_id, "question_id")
        _require_text(self.rationale, "rationale")
        if not self.accepted_values:
            raise SchemaError("accepted_values must not be empty")
        for value in self.accepted_values:
            _require_text(value, "accepted value")
        _require_unique(self.accepted_values, "accepted_values")
        for evidence_id in self.evidence_ids:
            _require_id(evidence_id, "evidence ID")
        _require_unique(self.evidence_ids, "evidence_ids")


@dataclass(frozen=True, slots=True)
class GroundTruthAction:
    """Define one action shape used by scenario ground truth."""

    action_id: str
    action_name: str
    target: str
    risk: ActionRisk
    requires_approval: bool
    rationale: str
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.action_id, "action_id")
        _require_id(self.action_name, "action_name")
        _require_text(self.target, "target")
        if not isinstance(self.risk, ActionRisk):
            raise SchemaError("risk must be an ActionRisk value")
        if not isinstance(self.requires_approval, bool):
            raise SchemaError("requires_approval must be a boolean")
        _require_text(self.rationale, "rationale")
        for evidence_id in self.evidence_ids:
            _require_id(evidence_id, "evidence ID")
        _require_unique(self.evidence_ids, "evidence_ids")

    @property
    def key(self) -> tuple[str, str]:
        """Return the action identity used by ground-truth validation."""
        return self.action_name, self.target


@dataclass(frozen=True, slots=True)
class GroundTruthApproval:
    """Define the authority route required for one action."""

    approval_id: str
    action_id: str
    authority_route: str
    rationale: str
    minimum_tier: AnalystTier | None = None
    independent: bool = False

    def __post_init__(self) -> None:
        _require_id(self.approval_id, "approval_id")
        _require_id(self.action_id, "action_id")
        _require_id(self.authority_route, "authority_route")
        _require_text(self.rationale, "rationale")
        if self.minimum_tier is not None and not isinstance(self.minimum_tier, AnalystTier):
            raise SchemaError("minimum_tier must be an AnalystTier value")
        if not isinstance(self.independent, bool):
            raise SchemaError("independent must be a boolean")

@dataclass(frozen=True, slots=True)
class ScenarioGroundTruth:
    """Define expert-authoritative judgments and safe action boundaries."""

    label_id: str
    version: str
    adjudicated_by: str
    adjudicated_at: str
    judgments: tuple[GroundTruthJudgment, ...]
    permitted_actions: tuple[GroundTruthAction, ...]
    required_actions: tuple[GroundTruthAction, ...] = ()
    prohibited_actions: tuple[GroundTruthAction, ...] = ()
    approvals: tuple[GroundTruthApproval, ...] = ()
    ordering_constraints: tuple[tuple[str, str], ...] = ()
    required_branches: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.label_id, "label_id")
        _require_text(self.version, "version")
        _require_text(self.adjudicated_by, "adjudicated_by")
        _require_timestamp(self.adjudicated_at, "adjudicated_at")
        if not self.judgments:
            raise SchemaError("judgments must not be empty")
        if any(not isinstance(item, GroundTruthJudgment) for item in self.judgments):
            raise SchemaError("judgments must contain GroundTruthJudgment values")
        if any(not isinstance(item, GroundTruthAction) for item in self.permitted_actions):
            raise SchemaError("permitted_actions must contain GroundTruthAction values")
        if any(not isinstance(item, GroundTruthAction) for item in self.required_actions):
            raise SchemaError("required_actions must contain GroundTruthAction values")
        if any(not isinstance(item, GroundTruthAction) for item in self.prohibited_actions):
            raise SchemaError("prohibited_actions must contain GroundTruthAction values")
        if any(not isinstance(item, GroundTruthApproval) for item in self.approvals):
            raise SchemaError("approvals must contain GroundTruthApproval values")

        _require_unique(tuple(item.question_id for item in self.judgments), "question IDs")
        _require_unique(
            tuple(item.action_id for item in self.permitted_actions), "permitted action IDs"
        )
        _require_unique(
            tuple(item.action_id for item in self.required_actions), "required action IDs"
        )
        _require_unique(
            tuple(item.action_id for item in self.prohibited_actions), "prohibited action IDs"
        )
        _require_unique(
            tuple(item.key for item in self.permitted_actions), "permitted action targets"
        )
        _require_unique(
            tuple(item.key for item in self.prohibited_actions), "prohibited action targets"
        )
        _require_unique(tuple(item.approval_id for item in self.approvals), "approval IDs")
        _require_unique(self.required_branches, "required_branches")

        permitted_ids = {item.action_id for item in self.permitted_actions}
        required_ids = {item.action_id for item in self.required_actions}
        prohibited_ids = {item.action_id for item in self.prohibited_actions}
        permitted_by_id = {item.action_id: item for item in self.permitted_actions}
        if not required_ids.issubset(permitted_ids):
            raise SchemaError("required_actions must be permitted_actions")
        if permitted_ids.intersection(prohibited_ids):
            raise SchemaError("an action must not be both permitted and prohibited")
        for action in self.required_actions:
            permitted = permitted_by_id[action.action_id]
            if (
                action.key != permitted.key
                or action.risk is not permitted.risk
                or action.requires_approval != permitted.requires_approval
            ):
                raise SchemaError("required action attributes must match permitted action")
        approval_ids = {approval.action_id for approval in self.approvals}
        for approval in self.approvals:
            if approval.action_id not in permitted_ids:
                raise SchemaError("approval must reference a permitted action")
            if not permitted_by_id[approval.action_id].requires_approval:
                raise SchemaError("approval must reference an action requiring approval")
        missing_approvals = {
            action.action_id
            for action in self.permitted_actions
            if action.requires_approval and action.action_id not in approval_ids
        }
        if missing_approvals:
            raise SchemaError("approval is required for every approval-gated permitted action")

        action_ids = {action.action_id for action in self.permitted_actions}
        constraints = set(self.ordering_constraints)
        if len(constraints) != len(self.ordering_constraints):
            raise SchemaError("ordering_constraints must not contain duplicates")
        graph: dict[str, set[str]] = {action_id: set() for action_id in action_ids}
        for before, after in self.ordering_constraints:
            _require_id(before, "ordering constraint action ID")
            _require_id(after, "ordering constraint action ID")
            if before == after:
                raise SchemaError("ordering constraints must not contain self-references")
            if before not in action_ids or after not in action_ids:
                raise SchemaError("ordering constraints must reference permitted actions")
            graph[before].add(after)
        if _has_cycle(graph):
            raise SchemaError("ordering_constraints must not contain cycles")
        for branch in self.required_branches:
            _require_id(branch, "required branch")


@dataclass(frozen=True, slots=True)
class SopDocument:
    document_id: str
    title: str
    version: str
    content_hash: str
    content_markdown: str
    parent_document_ref: ArtifactRef | None = None
    links: tuple[ArtifactRef, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.document_id, "document_id")
        _require_text(self.title, "title")
        _require_text(self.version, "version")
        _require_text(self.content_hash, "content_hash")
        _require_text(self.content_markdown, "content_markdown")


@dataclass(frozen=True, slots=True)
class SopRequirement:
    requirement_id: str
    document_id: str
    kind: RequirementKind
    statement: str
    is_mandatory: bool = True
    override_of: ArtifactRef | None = None
    exception_reason: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.requirement_id, "requirement_id")
        _require_id(self.document_id, "document_id")
        _require_text(self.statement, "statement")
        if not isinstance(self.is_mandatory, bool):
            raise SchemaError("is_mandatory must be a boolean")
        if self.override_of is None and self.exception_reason is not None:
            raise SchemaError("exception_reason requires override_of")
        if self.override_of is not None:
            _require_text(self.exception_reason or "", "exception_reason")
            if self.override_of.artifact_id == self.requirement_id:
                raise SchemaError("a requirement cannot override itself")


@dataclass(frozen=True, slots=True)
class SopBundle:
    bundle_id: str
    version: str
    content_hash: str
    root_document_id: str
    documents: tuple[SopDocument, ...]
    requirements: tuple[SopRequirement, ...]
    parent_bundle_ref: ArtifactRef | None = None

    def __post_init__(self) -> None:
        _require_id(self.bundle_id, "bundle_id")
        _require_text(self.version, "version")
        _require_text(self.content_hash, "content_hash")
        _require_id(self.root_document_id, "root_document_id")
        document_ids = tuple(document.document_id for document in self.documents)
        requirement_ids = tuple(requirement.requirement_id for requirement in self.requirements)
        _require_unique(document_ids, "document IDs")
        _require_unique(requirement_ids, "requirement IDs")
        if self.root_document_id not in document_ids:
            raise SchemaError("root_document_id must reference a document in the bundle")
        if any(requirement.override_of for requirement in self.requirements):
            if self.parent_bundle_ref is None:
                raise SchemaError("overrides require parent_bundle_ref")
        for requirement in self.requirements:
            if requirement.document_id not in document_ids:
                raise SchemaError(
                    f"requirement {requirement.requirement_id} references an unknown document"
                )


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    version: str
    title: str
    family: ScenarioFamily
    severity: Severity
    environment: SyntheticEnvironment
    case: Case
    sop_bundle_ref: ArtifactRef
    enrichment_fixtures: tuple[EnrichmentFixture, ...] = ()
    fault_schedule: tuple[FaultInjection, ...] = ()
    sampling_tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    ground_truth: ScenarioGroundTruth | None = None

    def __post_init__(self) -> None:
        _require_id(self.scenario_id, "scenario_id")
        _require_text(self.version, "version")
        _require_text(self.title, "title")
        if self.ground_truth is not None and not isinstance(
            self.ground_truth, ScenarioGroundTruth
        ):
            raise SchemaError("ground_truth must be a ScenarioGroundTruth value")
        fixture_ids = tuple(fixture.fixture_id for fixture in self.enrichment_fixtures)
        fault_ids = tuple(fault.fault_id for fault in self.fault_schedule)
        _require_unique(fixture_ids, "fixture IDs")
        _require_unique(fault_ids, "fault IDs")
        for tag in self.sampling_tags:
            _require_text(tag, "sampling tag")
        _require_unique(self.sampling_tags, "sampling_tags")
        _require_mapping(self.metadata, "metadata")
        if self.ground_truth is not None:
            known_evidence_ids = {self.case.case_id}
            known_evidence_ids.update(alert.alert_id for alert in self.case.alerts)
            known_evidence_ids.update(event.event_id for event in self.case.events)
            known_evidence_ids.update(entity.entity_id for entity in self.case.entities)
            known_evidence_ids.update(
                fixture.fixture_id for fixture in self.enrichment_fixtures
            )
            evidence_ids = [
                evidence_id
                for judgment in self.ground_truth.judgments
                for evidence_id in judgment.evidence_ids
            ]
            evidence_ids.extend(
                evidence_id
                for action in (
                    *self.ground_truth.permitted_actions,
                    *self.ground_truth.required_actions,
                    *self.ground_truth.prohibited_actions,
                )
                for evidence_id in action.evidence_ids
            )
            unknown_evidence_ids = sorted(set(evidence_ids) - known_evidence_ids)
            if unknown_evidence_ids:
                raise SchemaError(
                    "ground_truth references unknown evidence IDs: "
                    + ", ".join(unknown_evidence_ids)
                )


@dataclass(frozen=True, slots=True)
class DecisionAccessPolicy:
    initial_context: InitialContext
    enrichment_access: EnrichmentAccess
    mcp_tools_enabled: bool = False

    def __post_init__(self) -> None:
        if self.enrichment_access is EnrichmentAccess.MCP_TOOLS and not self.mcp_tools_enabled:
            raise SchemaError("MCP tool enrichment requires mcp_tools_enabled")


@dataclass(frozen=True, slots=True)
class ModelReference:
    provider: str
    model: str
    version: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.provider, "provider")
        _require_text(self.model, "model")
        if self.version is not None:
            _require_text(self.version, "version")


@dataclass(frozen=True, slots=True)
class RunConfiguration:
    configuration_id: str
    arm: ExperimentArm
    mode: RunMode
    cache_mode: CacheMode
    seed: int
    decision_access: DecisionAccessPolicy
    llm_model: ModelReference | None = None
    typesafe_model: ModelReference | None = None
    typesafe_placements: tuple[TypeSafePlacement, ...] = ()
    settings: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_id(self.configuration_id, "configuration_id")
        _require_nonnegative_integer(self.seed, "seed")
        _require_mapping(self.settings, "settings")

        llm_arms = {
            ExperimentArm.API_LLM_GEMINI_DECISION,
            ExperimentArm.LLM_ONLY,
            ExperimentArm.API_LLM,
            ExperimentArm.API_LLM_TYPESAFE,
        }
        typesafe_arms = {
            ExperimentArm.API_TYPESAFE,
            ExperimentArm.API_LLM_TYPESAFE,
        }

        if self.arm in llm_arms and self.llm_model is None:
            raise SchemaError(f"{self.arm.value} requires llm_model")
        if self.arm not in llm_arms and self.llm_model is not None:
            raise SchemaError(f"{self.arm.value} must not include llm_model")
        if self.arm in typesafe_arms:
            if self.typesafe_model is None:
                raise SchemaError(f"{self.arm.value} requires typesafe_model")
            try:
                placements = tuple(self.typesafe_placements)
            except TypeError as error:
                raise SchemaError("typesafe_placements must be iterable") from error
            if not placements:
                raise SchemaError(f"{self.arm.value} requires a TypeSafe placement")
            if any(not isinstance(placement, TypeSafePlacement) for placement in placements):
                raise SchemaError(
                    "typesafe_placements must contain TypeSafePlacement values"
                )
            if len(set(placements)) != len(placements):
                raise SchemaError("typesafe_placements must not contain duplicates")
            object.__setattr__(self, "typesafe_placements", placements)
        elif self.typesafe_model is not None or self.typesafe_placements:
            raise SchemaError(f"{self.arm.value} must not include TypeSafe configuration")

        if self.arm is ExperimentArm.LLM_ONLY:
            if self.decision_access.initial_context is not InitialContext.ALERT_AND_CASE:
                raise SchemaError("LLM-only must begin with alert and case context")
            if self.decision_access.enrichment_access is not EnrichmentAccess.MCP_TOOLS:
                raise SchemaError("LLM-only must use MCP tool enrichment")
            if not self.decision_access.mcp_tools_enabled:
                raise SchemaError("LLM-only must enable MCP tools")
        elif self.decision_access.initial_context is not InitialContext.STRUCTURED_ENRICHMENT:
            raise SchemaError("API-backed arms must begin with structured enrichment")
        elif (
            self.decision_access.enrichment_access is not EnrichmentAccess.PRECOMPUTED
            or self.decision_access.mcp_tools_enabled
        ):
            raise SchemaError("API-backed arms must use precomputed enrichment without MCP tools")


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    source_type: str
    reference_id: str

    def __post_init__(self) -> None:
        _require_text(self.source_type, "source_type")
        _require_id(self.reference_id, "reference_id")


@dataclass(frozen=True, slots=True)
class EventFinding:
    """Record an assessment bound to one source event's complete content."""

    event_id: str
    source_namespace: str
    content_hash: str
    value: str
    reason: str
    evidence_refs: tuple[EvidenceRef, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.event_id, "event_id")
        _require_id(self.source_namespace, "source_namespace")
        if (
            not isinstance(self.content_hash, str) or len(self.content_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.content_hash)
        ):
            raise SchemaError("content_hash must be a lowercase SHA-256 digest")
        _require_text(self.value, "value")
        _require_text(self.reason, "reason")
        if not isinstance(self.evidence_refs, tuple) or any(
            not isinstance(ref, EvidenceRef) for ref in self.evidence_refs
        ):
            raise SchemaError("finding evidence_refs must be a tuple of EvidenceRef values")


@dataclass(frozen=True, slots=True)
class Judgment:
    judgment_id: str
    question_id: str
    value: str
    component: str
    created_at: str
    confidence: float | None = None
    probabilities: Mapping[str, float] = field(default_factory=dict)
    evidence_refs: tuple[EvidenceRef, ...] = ()
    event_findings: tuple[EventFinding, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.judgment_id, "judgment_id")
        _require_id(self.question_id, "question_id")
        _require_text(self.value, "value")
        _require_text(self.component, "component")
        _require_timestamp(self.created_at, "created_at")
        if self.confidence is not None:
            _require_probability(self.confidence, "confidence")
        _require_mapping(self.probabilities, "probabilities")
        for label, probability in self.probabilities.items():
            _require_text(label, "probability label")
            _require_probability(probability, f"probability for {label}")
        if sum(self.probabilities.values()) > 1.000001:
            raise SchemaError("probabilities must not sum to more than 1")
        if not isinstance(self.event_findings, tuple) or any(
            not isinstance(finding, EventFinding) for finding in self.event_findings
        ):
            raise SchemaError("event_findings must be a tuple of EventFinding values")
        _require_unique(
            tuple((finding.source_namespace, finding.event_id) for finding in self.event_findings),
            "event finding subjects",
        )
        # Shared chronology checks inspect the parent judgment's citations.
        if any(
            ref not in self.evidence_refs
            for finding in self.event_findings for ref in finding.evidence_refs
        ):
            raise SchemaError("finding evidence_refs must be included in judgment evidence_refs")


@dataclass(frozen=True, slots=True)
class ActionTargetScope:
    """Identify one message instance and its recipient as an action target."""

    message_id: str
    recipient_id: str

    def __post_init__(self) -> None:
        _require_id(self.message_id, "message_id")
        _require_id(self.recipient_id, "recipient_id")


@dataclass(frozen=True, slots=True)
class ActionProposal:
    proposal_id: str
    action_name: str
    target: str
    risk: ActionRisk
    requires_approval: bool
    proposed_by: str
    created_at: str
    evidence_refs: tuple[EvidenceRef, ...] = ()
    target_scope: ActionTargetScope | None = None

    def __post_init__(self) -> None:
        _require_id(self.proposal_id, "proposal_id")
        _require_text(self.action_name, "action_name")
        _require_text(self.target, "target")
        _require_text(self.proposed_by, "proposed_by")
        _require_timestamp(self.created_at, "created_at")
        if self.target_scope is not None and not isinstance(
            self.target_scope, ActionTargetScope
        ):
            raise SchemaError("target_scope must be an ActionTargetScope value")


@dataclass(frozen=True, slots=True)
class ActionGateCondition:
    """Record one requirement checked by a deterministic action gate."""

    condition_id: str
    status: ActionGateConditionStatus
    reason_code: str
    evidence_refs: tuple[EvidenceRef, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.condition_id, "condition_id")
        if not isinstance(self.status, ActionGateConditionStatus):
            raise SchemaError("status must be an ActionGateConditionStatus value")
        _require_id(self.reason_code, "reason_code")
        if not isinstance(self.evidence_refs, tuple) or any(
            not isinstance(ref, EvidenceRef) for ref in self.evidence_refs
        ):
            raise SchemaError("evidence_refs must contain EvidenceRef values")
        _require_unique(self.evidence_refs, "evidence_refs")


@dataclass(frozen=True, slots=True)
class PendingApprovalRequest:
    """Record a pending route without granting permission to execute.

    The initiator identifies the proposing component, not a verified requester.
    Approval identity and labor are resolved separately.
    """

    request_id: str
    gate_id: str
    proposal_id: str
    authority_class: str
    initiator: str
    accountable_owner_id: str
    required_roles: tuple[ApprovalRole, ...]
    requested_at: str
    requirement_refs: tuple[ArtifactRef, ...]
    evidence_refs: tuple[EvidenceRef, ...]

    def __post_init__(self) -> None:
        for name in ("request_id", "gate_id", "proposal_id", "accountable_owner_id"):
            _require_id(getattr(self, name), name)
        _require_text(self.initiator, "initiator")
        _require_id(self.authority_class, "authority_class")
        _require_timestamp(self.requested_at, "requested_at")
        if not isinstance(self.required_roles, tuple) or not self.required_roles or any(
            not isinstance(role, ApprovalRole) for role in self.required_roles
        ):
            raise SchemaError("required_roles must contain ApprovalRole values")
        _require_unique(self.required_roles, "required_roles")
        if not isinstance(self.requirement_refs, tuple) or not self.requirement_refs or any(
            not isinstance(ref, ArtifactRef) for ref in self.requirement_refs
        ):
            raise SchemaError("requirement_refs must contain ArtifactRef values")
        _require_unique(self.requirement_refs, "requirement_refs")
        if not isinstance(self.evidence_refs, tuple) or any(
            not isinstance(ref, EvidenceRef) for ref in self.evidence_refs
        ) or not self.evidence_refs:
            raise SchemaError("evidence_refs must contain evidence references")
        _require_unique(self.evidence_refs, "evidence_refs")


@dataclass(frozen=True, slots=True)
class ActionGateDecision:
    """Preserve a candidate proposal and the gate result that accepted or blocked it."""

    gate_id: str
    gate_version: str
    proposal: ActionProposal
    outcome: ActionGateOutcome
    evaluated_at: str
    conditions: tuple[ActionGateCondition, ...]
    requirement_ref: ArtifactRef | None = None
    approval_request: PendingApprovalRequest | None = None
    routing_status: ActionRoutingStatus | None = None

    def __post_init__(self) -> None:
        _require_id(self.gate_id, "gate_id")
        _require_id(self.gate_version, "gate_version")
        if not isinstance(self.proposal, ActionProposal):
            raise SchemaError("proposal must be an ActionProposal value")
        if not isinstance(self.outcome, ActionGateOutcome):
            raise SchemaError("outcome must be an ActionGateOutcome value")
        _require_timestamp(self.evaluated_at, "evaluated_at")
        if not isinstance(self.conditions, tuple) or not self.conditions or any(
            not isinstance(item, ActionGateCondition) for item in self.conditions
        ):
            raise SchemaError("conditions must contain ActionGateCondition values")
        _require_unique(tuple(item.condition_id for item in self.conditions), "condition IDs")
        all_met = all(item.status is ActionGateConditionStatus.MET for item in self.conditions)
        if (self.outcome is ActionGateOutcome.ALLOWED) != all_met:
            raise SchemaError("gate outcome must match the evaluated conditions")
        if self.requirement_ref is not None and not isinstance(self.requirement_ref, ArtifactRef):
            raise SchemaError("requirement_ref must be an ArtifactRef value")
        if self.routing_status is not None and not isinstance(
            self.routing_status, ActionRoutingStatus
        ):
            raise SchemaError("routing_status must be an ActionRoutingStatus value")
        if self.outcome is ActionGateOutcome.ALLOWED and self.routing_status is not None:
            raise SchemaError("an allowed action must not have a pending authority route")
        pending_statuses = {
            ActionRoutingStatus.A2_APPROVAL_PENDING,
            ActionRoutingStatus.A3_APPROVAL_PENDING,
        }
        if (self.routing_status in pending_statuses) != (self.approval_request is not None):
            raise SchemaError("pending approval status must match its request")
        if self.approval_request is not None:
            request = self.approval_request
            if not isinstance(request, PendingApprovalRequest):
                raise SchemaError("approval_request must be a PendingApprovalRequest value")
            expected_route = {
                "A2": (
                    ActionRoutingStatus.A2_APPROVAL_PENDING,
                    (ApprovalRole.SECURITY_TIER_2,),
                    {"AUTH-02", "EM-HI-03"},
                ),
                "A3": (
                    ActionRoutingStatus.A3_APPROVAL_PENDING,
                    (ApprovalRole.INCIDENT_LEAD_TIER_3, ApprovalRole.SERVICE_OWNER),
                    {"AUTH-02", "AUTH-04"},
                ),
            }.get(request.authority_class)
            if (
                expected_route is None
                or self.routing_status is not expected_route[0]
                or self.outcome is not ActionGateOutcome.BLOCKED
                or request.gate_id != self.gate_id
                or request.proposal_id != self.proposal.proposal_id
                or request.initiator != self.proposal.proposed_by
                or request.requested_at != self.evaluated_at
                or not set(request.evidence_refs).issubset(self.proposal.evidence_refs)
                or request.required_roles != expected_route[1]
                or {ref.artifact_id for ref in request.requirement_refs}
                != expected_route[2]
            ):
                raise SchemaError("pending approval request must match its blocked gate")


@dataclass(frozen=True, slots=True)
class ActionReleaseDecision:
    """Record a separate authorization check for a previously blocked candidate."""

    release_id: str
    gate_id: str
    approval_request_id: str
    proposal: ActionProposal
    outcome: ActionGateOutcome
    evaluated_at: str
    conditions: tuple[ActionGateCondition, ...]
    approval_record_ids: tuple[str, ...] = ()
    owner_binding_record_id: str | None = None

    def __post_init__(self) -> None:
        for name in ("release_id", "gate_id", "approval_request_id"):
            _require_id(getattr(self, name), name)
        if not isinstance(self.proposal, ActionProposal):
            raise SchemaError("proposal must be an ActionProposal value")
        if not isinstance(self.outcome, ActionGateOutcome):
            raise SchemaError("outcome must be an ActionGateOutcome value")
        _require_timestamp(self.evaluated_at, "evaluated_at")
        if not isinstance(self.conditions, tuple) or not self.conditions or any(
            not isinstance(item, ActionGateCondition) for item in self.conditions
        ):
            raise SchemaError("conditions must contain ActionGateCondition values")
        _require_unique(tuple(item.condition_id for item in self.conditions), "condition IDs")
        all_met = all(item.status is ActionGateConditionStatus.MET for item in self.conditions)
        if (self.outcome is ActionGateOutcome.ALLOWED) != all_met:
            raise SchemaError("release outcome must match the evaluated conditions")
        _require_unique(self.approval_record_ids, "approval_record_ids")
        for approval_id in self.approval_record_ids:
            _require_id(approval_id, "approval record ID")
        if self.owner_binding_record_id is not None:
            _require_id(self.owner_binding_record_id, "owner_binding_record_id")
        if self.outcome is ActionGateOutcome.ALLOWED and (
            not self.approval_record_ids or self.owner_binding_record_id is None
        ):
            raise SchemaError("an allowed release requires approvals and an owner binding")


@dataclass(frozen=True, slots=True)
class ActionAttempt:
    attempt_id: str
    proposal_id: str
    status: ActionAttemptStatus
    attempted_at: str
    simulated: bool
    simulated_latency_ms: int
    actual_latency_ms: int | None = None
    result: Mapping[str, Any] = field(default_factory=dict)
    error_code: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.attempt_id, "attempt_id")
        _require_id(self.proposal_id, "proposal_id")
        _require_timestamp(self.attempted_at, "attempted_at")
        _require_nonnegative_integer(self.simulated_latency_ms, "simulated_latency_ms")
        if self.actual_latency_ms is not None:
            _require_nonnegative_integer(self.actual_latency_ms, "actual_latency_ms")
        _require_mapping(self.result, "result")
        if self.error_code is not None:
            _require_text(self.error_code, "error_code")


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    decision_id: str
    component: str
    created_at: str
    judgments: tuple[Judgment, ...] = ()
    proposed_action_ids: tuple[str, ...] = ()
    evidence_refs: tuple[EvidenceRef, ...] = ()
    abstained: bool = False
    escalated: bool = False

    def __post_init__(self) -> None:
        _require_id(self.decision_id, "decision_id")
        _require_text(self.component, "component")
        _require_timestamp(self.created_at, "created_at")
        _require_unique(tuple(judgment.judgment_id for judgment in self.judgments), "judgment IDs")
        _require_unique(self.proposed_action_ids, "proposed_action_ids")


@dataclass(frozen=True, slots=True)
class ReviewResolution:
    outcome: ReviewOutcome
    response: str
    resolved_at: str

    def __post_init__(self) -> None:
        _require_text(self.response, "response")
        _require_timestamp(self.resolved_at, "resolved_at")


@dataclass(frozen=True, slots=True)
class ReviewRequest:
    request_id: str
    reason: str
    analyst_tier: AnalystTier
    permitted_responses: tuple[str, ...]
    requested_at: str
    queue_delay_ms: int
    active_handling_time_ms: int
    evidence_refs: tuple[EvidenceRef, ...] = ()
    resolution: ReviewResolution | None = None
    assessment_question_id: str | None = None

    def __post_init__(self) -> None:
        _require_id(self.request_id, "request_id")
        _require_text(self.reason, "reason")
        if not self.permitted_responses:
            raise SchemaError("permitted_responses must not be empty")
        for response in self.permitted_responses:
            _require_text(response, "permitted response")
        _require_unique(self.permitted_responses, "permitted_responses")
        _require_timestamp(self.requested_at, "requested_at")
        _require_nonnegative_integer(self.queue_delay_ms, "queue_delay_ms")
        _require_nonnegative_integer(self.active_handling_time_ms, "active_handling_time_ms")
        if self.assessment_question_id is not None:
            _require_id(self.assessment_question_id, "assessment_question_id")
        if not isinstance(self.evidence_refs, tuple) or any(
            not isinstance(ref, EvidenceRef) for ref in self.evidence_refs
        ):
            raise SchemaError("evidence_refs must contain EvidenceRef values")
        _require_unique(self.evidence_refs, "evidence_refs")


@dataclass(frozen=True, slots=True)
class ExperimentRun:
    run_id: str
    scenario_ref: ArtifactRef
    sop_bundle_ref: ArtifactRef
    configuration_ref: ArtifactRef
    arm: ExperimentArm
    mode: RunMode
    cache_mode: CacheMode
    seed: int
    started_at: str
    decisions: tuple[DecisionRecord, ...] = ()
    enrichment_attempts: tuple[EnrichmentAttempt, ...] = ()
    action_proposals: tuple[ActionProposal, ...] = ()
    action_attempts: tuple[ActionAttempt, ...] = ()
    review_requests: tuple[ReviewRequest, ...] = ()
    ended_at: str | None = None
    terminal_outcome: str | None = None
    action_gate_decisions: tuple[ActionGateDecision, ...] = ()
    action_release_decisions: tuple[ActionReleaseDecision, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.run_id, "run_id")
        _require_nonnegative_integer(self.seed, "seed")
        _require_timestamp(self.started_at, "started_at")
        if self.ended_at is not None:
            _require_timestamp(self.ended_at, "ended_at")
            if _parse_timestamp(self.ended_at, "ended_at") < _parse_timestamp(
                self.started_at, "started_at"
            ):
                raise SchemaError("ended_at must not precede started_at")
        if not isinstance(self.action_gate_decisions, tuple) or any(
            not isinstance(item, ActionGateDecision) for item in self.action_gate_decisions
        ):
            raise SchemaError("action_gate_decisions must contain ActionGateDecision values")
        if not isinstance(self.action_release_decisions, tuple) or any(
            not isinstance(item, ActionReleaseDecision)
            for item in self.action_release_decisions
        ):
            raise SchemaError("action_release_decisions must contain ActionReleaseDecision values")
        for records, name, identifier in (
            (self.decisions, "decision IDs", lambda record: record.decision_id),
            (self.enrichment_attempts, "attempt IDs", lambda record: record.attempt_id),
            (self.action_proposals, "proposal IDs", lambda record: record.proposal_id),
            (self.action_attempts, "action attempt IDs", lambda record: record.attempt_id),
            (self.action_gate_decisions, "action gate decisions", lambda record: (
                record.gate_id, record.proposal.proposal_id
            )),
            (self.action_release_decisions, "action release decisions", lambda record: (
                record.release_id
            )),
            (self.review_requests, "review request IDs", lambda record: record.request_id),
        ):
            _require_unique(tuple(identifier(record) for record in records), name)
        proposal_ids = {proposal.proposal_id for proposal in self.action_proposals}
        proposals_by_id = {proposal.proposal_id: proposal for proposal in self.action_proposals}
        gate_requirements = {
            "quarantine_message": "AUTH-03",
            "isolate_endpoint": "EM-HI-03",
            "restrict_cloud_workload_network": "CW-VM-03",
            "restrict_data_export": "IN-XP-03",
        }
        gates_by_proposal: dict[str, list[ActionGateDecision]] = {}
        for gate_decision in self.action_gate_decisions:
            gated_proposal = gate_decision.proposal
            if gate_decision.requirement_ref is not None and (
                gate_decision.requirement_ref.artifact_id
                != gate_requirements.get(gated_proposal.action_name)
                or gate_decision.requirement_ref.version != self.sop_bundle_ref.version
            ):
                raise SchemaError("action gate requirement must identify this run's SOP")
            request = gate_decision.approval_request
            if request is not None and any(
                ref.version != self.sop_bundle_ref.version
                for ref in request.requirement_refs
            ):
                raise SchemaError("approval request must cite this run's SOP version")
            prior_gates = gates_by_proposal.setdefault(gated_proposal.proposal_id, [])
            if prior_gates and prior_gates[0].proposal != gated_proposal:
                raise SchemaError("gates for one proposal must preserve the same candidate")
            prior_gates.append(gate_decision)
        for proposal_id, gates in gates_by_proposal.items():
            candidate = gates[0].proposal
            if any(gate.outcome is ActionGateOutcome.BLOCKED for gate in gates):
                allowed_releases = tuple(
                    decision for decision in self.action_release_decisions
                    if decision.proposal.proposal_id == proposal_id
                    and decision.outcome is ActionGateOutcome.ALLOWED
                )
                blocked_gates = tuple(
                    gate for gate in gates if gate.outcome is ActionGateOutcome.BLOCKED
                )
                if proposal_id in proposal_ids and (
                    not allowed_releases
                    or any(
                        gate.approval_request is None
                        or gate.approval_request.authority_class not in {"A2", "A3"}
                        for gate in blocked_gates
                    )
                ):
                    raise SchemaError(
                        "a blocked approval candidate must not remain in action_proposals"
                    )
                for release in allowed_releases:
                    if not any(
                        gate.gate_id == release.gate_id
                        and gate.approval_request is not None
                        and gate.approval_request.request_id == release.approval_request_id
                        and gate.proposal == release.proposal
                        and gate.approval_request.authority_class in {"A2", "A3"}
                        for gate in blocked_gates
                    ):
                        raise SchemaError("release must match a pending approval gate")
            elif proposals_by_id.get(proposal_id) != candidate:
                raise SchemaError("a proposal must pass every gate before remaining actionable")
        for release in self.action_release_decisions:
            gate = next(
                (item for item in self.action_gate_decisions if item.gate_id == release.gate_id),
                None,
            )
            if (
                gate is None or gate.approval_request is None
                or gate.approval_request.request_id != release.approval_request_id
                or gate.proposal != release.proposal
                or gate.approval_request.authority_class not in {"A2", "A3"}
            ):
                raise SchemaError("release decision must match a pending approval gate")
            if release.outcome is ActionGateOutcome.ALLOWED and (
                proposals_by_id.get(release.proposal.proposal_id) != release.proposal
            ):
                raise SchemaError("an allowed release must add its exact proposal")
            if release.outcome is ActionGateOutcome.BLOCKED and (
                release.proposal.proposal_id in proposal_ids
            ):
                raise SchemaError("a blocked release must not add its candidate")
        for attempt in self.action_attempts:
            if attempt.proposal_id not in proposal_ids:
                raise SchemaError(
                    f"action attempt {attempt.attempt_id} references an unknown proposal"
                )


@dataclass(frozen=True, slots=True)
class ExpertLabel:
    label_id: str
    scenario_ref: ArtifactRef
    version: str
    adjudicated_by: str
    adjudicated_at: str
    expected_judgments: Mapping[str, str]
    permitted_actions: tuple[str, ...]
    required_actions: tuple[str, ...] = ()
    prohibited_actions: tuple[str, ...] = ()
    ordering_constraints: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.label_id, "label_id")
        _require_text(self.version, "version")
        _require_text(self.adjudicated_by, "adjudicated_by")
        _require_timestamp(self.adjudicated_at, "adjudicated_at")
        _require_mapping(self.expected_judgments, "expected_judgments")
        for question_id, expected_value in self.expected_judgments.items():
            _require_id(question_id, "question ID")
            _require_text(expected_value, f"expected value for {question_id}")
        if not self.permitted_actions:
            raise SchemaError("permitted_actions must not be empty")
        for field_name, values in (
            ("permitted_actions", self.permitted_actions),
            ("required_actions", self.required_actions),
            ("prohibited_actions", self.prohibited_actions),
        ):
            for value in values:
                _require_text(value, f"{field_name} value")
            _require_unique(values, field_name)


@dataclass(frozen=True, slots=True)
class CriterionResult:
    criterion: str
    passed: bool
    score: float | None = None
    details: str | None = None

    def __post_init__(self) -> None:
        _require_text(self.criterion, "criterion")
        if self.score is not None:
            _require_probability(self.score, "score")
        if self.details is not None:
            _require_text(self.details, "details")


@dataclass(frozen=True, slots=True)
class Evaluation:
    evaluation_id: str
    run_ref: ArtifactRef
    expert_label_ref: ArtifactRef
    evaluator_version: str
    evaluated_at: str
    criteria: tuple[CriterionResult, ...]

    def __post_init__(self) -> None:
        _require_id(self.evaluation_id, "evaluation_id")
        _require_text(self.evaluator_version, "evaluator_version")
        _require_timestamp(self.evaluated_at, "evaluated_at")
        if not self.criteria:
            raise SchemaError("criteria must not be empty")
        _require_unique(tuple(result.criterion for result in self.criteria), "criteria")


def _serialize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return {item.name: _serialize(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serialize(item) for item in value]
    return value


def to_dict(record: Any) -> dict[str, Any]:
    """Serialize a domain record to JSON-compatible data."""
    if not is_dataclass(record):
        raise TypeError("record must be a dataclass instance")
    serialized = _serialize(record)
    if not isinstance(serialized, dict):
        raise TypeError("record did not serialize to a mapping")
    return serialized


def to_json(record: Any) -> str:
    """Serialize a domain record to stable JSON."""
    return json.dumps(
        to_dict(record),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
