"""In-memory Google SecOps-shaped case state for the experiment."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .domain import Alert, Case, CaseStatus, Entity, Event, SchemaError, to_json


class CaseStateError(SchemaError):
    """Raised when mock case state cannot accept an ingestion event."""


class CaseGroupingMode(str, Enum):
    ONE_ALERT_PER_CASE = "one_alert_per_case"
    SOURCE_GROUPING_KEY = "source_grouping_key"


class IngestionDisposition(str, Enum):
    CREATED = "created"
    ADDED_TO_CASE = "added_to_case"
    DUPLICATE = "duplicate"


@dataclass(frozen=True, slots=True)
class CaseGroupingPolicy:
    mode: CaseGroupingMode = CaseGroupingMode.ONE_ALERT_PER_CASE
    version: str = "1"

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise CaseStateError("grouping policy version must be a non-empty string")


@dataclass(frozen=True, slots=True)
class AlertAssignment:
    environment_id: str
    source_namespace: str
    alert_id: str
    case_id: str
    grouping_kind: str
    grouping_value: str


@dataclass(frozen=True, slots=True)
class IngestionResult:
    case: Case
    disposition: IngestionDisposition


@dataclass(frozen=True, slots=True)
class MockSecOpsSnapshot:
    environment_id: str
    grouping_policy: CaseGroupingPolicy
    cases: tuple[Case, ...]
    alert_assignments: tuple[AlertAssignment, ...]


@dataclass(slots=True)
class MockSecOpsState:
    environment_id: str
    grouping_policy: CaseGroupingPolicy = field(default_factory=CaseGroupingPolicy)
    _cases: dict[str, Case] = field(default_factory=dict, init=False, repr=False)
    _alert_to_case: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)
    _alert_assignments: dict[tuple[str, str], AlertAssignment] = field(
        default_factory=dict, init=False, repr=False
    )
    _group_to_case: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id.strip():
            raise CaseStateError("environment_id must be a non-empty string")

    def ingest(
        self,
        alert: Alert,
        events: tuple[Event, ...],
        entities: tuple[Entity, ...],
        source_grouping_key: str | None = None,
    ) -> IngestionResult:
        """Ingest an alert and return its case disposition."""
        alert, events, entities = deepcopy((alert, events, entities))
        self._validate_alert_bundle(alert, events, entities)
        grouping_kind, grouping_value = self._grouping_identity(alert, source_grouping_key)
        alert_key = (alert.source_namespace, alert.alert_id)
        existing_case_id = self._alert_to_case.get(alert_key)
        if existing_case_id is not None:
            assignment = self._alert_assignments[alert_key]
            if (
                assignment.grouping_kind != grouping_kind
                or assignment.grouping_value != grouping_value
            ):
                raise CaseStateError(
                    f"alert {alert.alert_id} has a conflicting grouping assignment"
                )
            existing_case = self._cases[existing_case_id]
            if not self._bundle_matches(existing_case, alert, events, entities):
                raise CaseStateError(f"alert {alert.alert_id} conflicts with existing state")
            return IngestionResult(deepcopy(existing_case), IngestionDisposition.DUPLICATE)

        group_key = None
        if grouping_kind == "source_grouping_key":
            group_key = (alert.source_namespace, grouping_value)
        existing_case_id = None if group_key is None else self._group_to_case.get(group_key)
        if existing_case_id is not None:
            case = self._append_to_case(self._cases[existing_case_id], alert, events, entities)
            stored_case = self._store_case(case, alert, grouping_kind, grouping_value)
            return IngestionResult(deepcopy(stored_case), IngestionDisposition.ADDED_TO_CASE)

        case = Case(
            case_id=self._case_id(alert, grouping_kind, grouping_value),
            status=CaseStatus.OPEN,
            opened_at=_utc_timestamp(alert.created_at),
            alerts=(alert,),
            events=events,
            entities=entities,
        )
        self._store_case(case, alert, grouping_kind, grouping_value)
        return IngestionResult(deepcopy(case), IngestionDisposition.CREATED)

    def get_case(self, case_id: str) -> Case:
        """Return a case by ID."""
        try:
            return deepcopy(self._cases[case_id])
        except KeyError as error:
            raise CaseStateError(f"case {case_id} does not exist") from error

    def case_for_alert(self, alert_id: str, source_namespace: str) -> Case | None:
        """Return the case containing an alert, if one exists."""
        case_id = self._alert_to_case.get((source_namespace, alert_id))
        return None if case_id is None else deepcopy(self._cases[case_id])

    def snapshot(self) -> MockSecOpsSnapshot:
        """Return a stable snapshot of the case state."""
        cases = tuple(deepcopy(self._cases[case_id]) for case_id in sorted(self._cases))
        assignments = tuple(
            deepcopy(self._alert_assignments[key]) for key in sorted(self._alert_assignments)
        )
        return MockSecOpsSnapshot(
            environment_id=self.environment_id,
            grouping_policy=self.grouping_policy,
            cases=cases,
            alert_assignments=assignments,
        )

    def _grouping_identity(
        self,
        alert: Alert,
        source_grouping_key: str | None,
    ) -> tuple[str, str]:
        if self.grouping_policy.mode is CaseGroupingMode.ONE_ALERT_PER_CASE:
            if source_grouping_key is not None:
                raise CaseStateError(
                    "source_grouping_key is not allowed by the grouping policy"
                )
            return "alert_id", alert.alert_id

        if source_grouping_key is None:
            return "alert_id", alert.alert_id
        if not source_grouping_key.strip():
            raise CaseStateError("source_grouping_key must not be blank")
        return "source_grouping_key", source_grouping_key

    @staticmethod
    def _validate_alert_bundle(
        alert: Alert,
        events: tuple[Event, ...],
        entities: tuple[Entity, ...],
    ) -> None:
        event_keys = {(event.source_namespace, event.event_id) for event in events}
        entity_keys = {(entity.source_namespace, entity.entity_id) for entity in entities}
        expected_event_keys = {(alert.source_namespace, event_id) for event_id in alert.event_ids}
        expected_entity_keys = {
            (alert.source_namespace, entity_id) for entity_id in alert.entity_ids
        }
        if event_keys != expected_event_keys:
            raise CaseStateError(
                f"alert {alert.alert_id} must submit exactly its referenced events"
            )
        if entity_keys != expected_entity_keys:
            raise CaseStateError(
                f"alert {alert.alert_id} must submit exactly its referenced entities"
            )
        try:
            Case(
                case_id=f"validation-{alert.source_namespace}-{alert.alert_id}",
                status=CaseStatus.OPEN,
                opened_at=alert.created_at,
                alerts=(alert,),
                events=events,
                entities=entities,
            )
        except SchemaError as error:
            raise CaseStateError(f"cannot ingest alert {alert.alert_id}: {error}") from error

    @staticmethod
    def _bundle_matches(
        case: Case,
        alert: Alert,
        events: tuple[Event, ...],
        entities: tuple[Entity, ...],
    ) -> bool:
        existing_alert = next(
            item
            for item in case.alerts
            if (item.source_namespace, item.alert_id)
            == (alert.source_namespace, alert.alert_id)
        )
        if to_json(existing_alert) != to_json(alert):
            return False
        event_by_key = {(event.source_namespace, event.event_id): event for event in case.events}
        entity_by_key = {
            (entity.source_namespace, entity.entity_id): entity for entity in case.entities
        }
        return all(
            key in event_by_key and to_json(event_by_key[key]) == to_json(event)
            for event in events
            for key in [(event.source_namespace, event.event_id)]
        ) and all(
            key in entity_by_key and to_json(entity_by_key[key]) == to_json(entity)
            for entity in entities
            for key in [(entity.source_namespace, entity.entity_id)]
        )

    @staticmethod
    def _append_to_case(
        case: Case,
        alert: Alert,
        events: tuple[Event, ...],
        entities: tuple[Entity, ...],
    ) -> Case:
        event_by_key = {
            (event.source_namespace, event.event_id): event for event in case.events
        }
        for event in events:
            key = (event.source_namespace, event.event_id)
            existing = event_by_key.get(key)
            if existing is not None and to_json(existing) != to_json(event):
                raise CaseStateError(f"event {event.event_id} conflicts with existing state")
            event_by_key[key] = event

        entity_by_key = {
            (entity.source_namespace, entity.entity_id): entity
            for entity in case.entities
        }
        for entity in entities:
            key = (entity.source_namespace, entity.entity_id)
            existing = entity_by_key.get(key)
            if existing is not None and to_json(existing) != to_json(entity):
                raise CaseStateError(f"entity {entity.entity_id} conflicts with existing state")
            entity_by_key[key] = entity

        return Case(
            case_id=case.case_id,
            status=case.status,
            opened_at=_earliest_timestamp(case.opened_at, alert.created_at),
            alerts=case.alerts + (alert,),
            events=tuple(event_by_key.values()),
            entities=tuple(entity_by_key.values()),
        )

    def _store_case(
        self,
        case: Case,
        alert: Alert,
        grouping_kind: str,
        grouping_value: str,
    ) -> Case:
        canonical_case = self._canonical_case(case)
        self._cases[canonical_case.case_id] = deepcopy(canonical_case)
        alert_key = (alert.source_namespace, alert.alert_id)
        self._alert_to_case[alert_key] = canonical_case.case_id
        self._alert_assignments[alert_key] = AlertAssignment(
            environment_id=self.environment_id,
            source_namespace=alert.source_namespace,
            alert_id=alert.alert_id,
            case_id=canonical_case.case_id,
            grouping_kind=grouping_kind,
            grouping_value=grouping_value,
        )
        if grouping_kind == "source_grouping_key":
            self._group_to_case[(alert.source_namespace, grouping_value)] = canonical_case.case_id
        return canonical_case

    @staticmethod
    def _canonical_case(case: Case) -> Case:
        return Case(
            case_id=case.case_id,
            status=case.status,
            opened_at=_utc_timestamp(case.opened_at),
            alerts=tuple(
                sorted(case.alerts, key=lambda item: (item.source_namespace, item.alert_id))
            ),
            events=tuple(
                sorted(case.events, key=lambda item: (item.source_namespace, item.event_id))
            ),
            entities=tuple(
                sorted(case.entities, key=lambda item: (item.source_namespace, item.entity_id))
            ),
        )

    def _case_id(self, alert: Alert, grouping_kind: str, grouping_value: str) -> str:
        material = json.dumps(
            [
                "mock-secops-case-v1",
                self.environment_id,
                alert.source_namespace,
                grouping_kind,
                grouping_value,
            ],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"case-{hashlib.sha256(material).hexdigest()}"


def _utc_timestamp(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _earliest_timestamp(first: str, second: str) -> str:
    first_parsed = datetime.fromisoformat(first.replace("Z", "+00:00"))
    second_parsed = datetime.fromisoformat(second.replace("Z", "+00:00"))
    return _utc_timestamp(first if first_parsed <= second_parsed else second)
