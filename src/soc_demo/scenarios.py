"""Load synthetic scenarios."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, TypeVar

from .domain import (
    ActionRisk,
    AnalystTier,
    Alert,
    ArtifactRef,
    Case,
    CaseStatus,
    EnrichmentFixture,
    Entity,
    EntityType,
    Event,
    EvidenceStatus,
    FaultInjection,
    GroundTruthAction,
    GroundTruthApproval,
    GroundTruthJudgment,
    Scenario,
    ScenarioFamily,
    ScenarioGroundTruth,
    SchemaError,
    Severity,
    SyntheticEnvironment,
    to_dict,
)


class ScenarioLoadError(SchemaError):
    """Raised when a scenario document cannot be loaded."""

    def __init__(self, message: str, *, path: str = "$", source: str | None = None) -> None:
        self.path = path
        self.source = source
        super().__init__(message)


_EnumType = TypeVar("_EnumType")
_RecordType = TypeVar("_RecordType")


def _construct(factory: Callable[[], _RecordType], path: str) -> _RecordType:
    try:
        return factory()
    except ScenarioLoadError:
        raise
    except SchemaError as error:
        raise ScenarioLoadError(f"{path}: {error}", path=path) from error


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ScenarioLoadError(f"{path} must be an object")
    return value


def _fields(
    value: Any,
    path: str,
    required: set[str],
    optional: set[str],
) -> Mapping[str, Any]:
    data = _object(value, path)
    missing = sorted(required - set(data))
    if missing:
        raise ScenarioLoadError(f"{path} is missing required fields: {', '.join(missing)}")
    unknown = sorted(set(data) - required - optional)
    if unknown:
        raise ScenarioLoadError(f"{path} has unknown fields: {', '.join(unknown)}")
    return data


def _required(data: Mapping[str, Any], key: str, path: str) -> Any:
    return data[key]


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScenarioLoadError(f"{path} must be a non-empty string")
    return value


def _optional_string(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _string(value, path)


def _enum(value: Any, enum_type: type[_EnumType], path: str) -> _EnumType:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        raise ScenarioLoadError(f"{path} has an unsupported value: {value!r}") from error


def _string_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ScenarioLoadError(f"{path} must be an array")
    return tuple(_string(item, f"{path}[{index}]") for index, item in enumerate(value))


def _object_list(value: Any, path: str) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        raise ScenarioLoadError(f"{path} must be an array")
    return tuple(_object(item, f"{path}[{index}]") for index, item in enumerate(value))


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    return deepcopy(_object(value, path))


def _optional_mapping(value: Any, path: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return _mapping(value, path)


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ScenarioLoadError(f"{path} must be a boolean")
    return value


def _string_pairs(value: Any, path: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, (list, tuple)):
        raise ScenarioLoadError(f"{path} must be an array")
    pairs: list[tuple[str, str]] = []
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if isinstance(item, Mapping):
            data = _fields(item, item_path, {"before", "after"}, set())
            pair = (
                _string(_required(data, "before", item_path), f"{item_path}.before"),
                _string(_required(data, "after", item_path), f"{item_path}.after"),
            )
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pair = (
                _string(item[0], f"{item_path}[0]"),
                _string(item[1], f"{item_path}[1]"),
            )
        else:
            raise ScenarioLoadError(
                f"{item_path} must be an object or a two-item array"
            )
        pairs.append(pair)
    return tuple(pairs)


def _validate_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScenarioLoadError(f"{path} must contain only finite numbers")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ScenarioLoadError(f"{path} has a non-string object key")
            _validate_json_value(item, f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    raise ScenarioLoadError(f"{path} contains a value that is not JSON-compatible")


def _artifact_ref(value: Any, path: str) -> ArtifactRef:
    data = _fields(value, path, {"artifact_id", "version", "content_hash"}, set())
    return _construct(
        lambda: ArtifactRef(
            artifact_id=_string(_required(data, "artifact_id", path), f"{path}.artifact_id"),
            version=_string(_required(data, "version", path), f"{path}.version"),
            content_hash=_string(
                _required(data, "content_hash", path), f"{path}.content_hash"
            ),
        ),
        path,
    )


def _environment(value: Any, path: str) -> SyntheticEnvironment:
    data = _fields(
        value,
        path,
        {
            "environment_id",
            "enterprise_name",
            "jurisdictions",
            "security_executive",
            "it_executive",
            "teams",
            "technology_systems",
            "sensitive_enclaves",
        },
        set(),
    )
    return _construct(
        lambda: SyntheticEnvironment(
            environment_id=_string(
                _required(data, "environment_id", path), f"{path}.environment_id"
            ),
            enterprise_name=_string(
                _required(data, "enterprise_name", path), f"{path}.enterprise_name"
            ),
            jurisdictions=_string_list(
                _required(data, "jurisdictions", path), f"{path}.jurisdictions"
            ),
            security_executive=_string(
                _required(data, "security_executive", path), f"{path}.security_executive"
            ),
            it_executive=_string(
                _required(data, "it_executive", path), f"{path}.it_executive"
            ),
            teams=_string_list(_required(data, "teams", path), f"{path}.teams"),
            technology_systems=_string_list(
                _required(data, "technology_systems", path), f"{path}.technology_systems"
            ),
            sensitive_enclaves=_string_list(
                _required(data, "sensitive_enclaves", path), f"{path}.sensitive_enclaves"
            ),
        ),
        path,
    )


def _entity(value: Any, path: str) -> Entity:
    data = _fields(
        value,
        path,
        {"entity_id", "source_namespace", "entity_type", "value", "normalized_value"},
        {"labels"},
    )
    return _construct(
        lambda: Entity(
            entity_id=_string(_required(data, "entity_id", path), f"{path}.entity_id"),
            source_namespace=_string(
                _required(data, "source_namespace", path), f"{path}.source_namespace"
            ),
            entity_type=_enum(
                _required(data, "entity_type", path), EntityType, f"{path}.entity_type"
            ),
            value=_string(_required(data, "value", path), f"{path}.value"),
            normalized_value=_string(
                _required(data, "normalized_value", path), f"{path}.normalized_value"
            ),
            labels=_string_list(data.get("labels", []), f"{path}.labels"),
        ),
        path,
    )


def _event(value: Any, path: str) -> Event:
    data = _fields(
        value,
        path,
        {"event_id", "source_namespace", "event_type", "occurred_at"},
        {"payload"},
    )
    return _construct(
        lambda: Event(
            event_id=_string(_required(data, "event_id", path), f"{path}.event_id"),
            source_namespace=_string(
                _required(data, "source_namespace", path), f"{path}.source_namespace"
            ),
            event_type=_string(_required(data, "event_type", path), f"{path}.event_type"),
            occurred_at=_string(
                _required(data, "occurred_at", path), f"{path}.occurred_at"
            ),
            payload=_mapping(data.get("payload", {}), f"{path}.payload"),
        ),
        path,
    )


def _alert(value: Any, path: str) -> Alert:
    data = _fields(
        value,
        path,
        {
            "alert_id",
            "source_namespace",
            "source_product",
            "alert_type",
            "severity",
            "created_at",
            "event_ids",
            "entity_ids",
        },
        {"raw_payload", "tags"},
    )
    return _construct(
        lambda: Alert(
            alert_id=_string(_required(data, "alert_id", path), f"{path}.alert_id"),
            source_namespace=_string(
                _required(data, "source_namespace", path), f"{path}.source_namespace"
            ),
            source_product=_string(
                _required(data, "source_product", path), f"{path}.source_product"
            ),
            alert_type=_string(_required(data, "alert_type", path), f"{path}.alert_type"),
            severity=_enum(_required(data, "severity", path), Severity, f"{path}.severity"),
            created_at=_string(_required(data, "created_at", path), f"{path}.created_at"),
            event_ids=_string_list(_required(data, "event_ids", path), f"{path}.event_ids"),
            entity_ids=_string_list(
                _required(data, "entity_ids", path), f"{path}.entity_ids"
            ),
            raw_payload=_mapping(data.get("raw_payload", {}), f"{path}.raw_payload"),
            tags=_string_list(data.get("tags", []), f"{path}.tags"),
        ),
        path,
    )


def _case(value: Any, path: str) -> Case:
    data = _fields(
        value,
        path,
        {"case_id", "status", "opened_at", "alerts", "events", "entities"},
        set(),
    )
    alert_values = _object_list(data["alerts"], f"{path}.alerts")
    event_values = _object_list(data["events"], f"{path}.events")
    entity_values = _object_list(data["entities"], f"{path}.entities")
    alerts = tuple(
        _alert(item, f"{path}.alerts[{index}]") for index, item in enumerate(alert_values)
    )
    events = tuple(
        _event(item, f"{path}.events[{index}]") for index, item in enumerate(event_values)
    )
    entities = tuple(
        _entity(item, f"{path}.entities[{index}]") for index, item in enumerate(entity_values)
    )
    return _construct(
        lambda: Case(
            case_id=_string(_required(data, "case_id", path), f"{path}.case_id"),
            status=_enum(_required(data, "status", path), CaseStatus, f"{path}.status"),
            opened_at=_string(_required(data, "opened_at", path), f"{path}.opened_at"),
            alerts=alerts,
            events=events,
            entities=entities,
        ),
        path,
    )


def _fault(value: Any, path: str) -> FaultInjection:
    data = _fields(
        value,
        path,
        {"fault_id", "operation", "trigger_after_attempt", "outcome"},
        {"delay_ms", "error_code"},
    )
    return _construct(
        lambda: FaultInjection(
            fault_id=_string(_required(data, "fault_id", path), f"{path}.fault_id"),
            operation=_string(_required(data, "operation", path), f"{path}.operation"),
            trigger_after_attempt=data["trigger_after_attempt"],
            outcome=_enum(
                _required(data, "outcome", path), EvidenceStatus, f"{path}.outcome"
            ),
            delay_ms=data.get("delay_ms", 0),
            error_code=_optional_string(data.get("error_code"), f"{path}.error_code"),
        ),
        path,
    )


def _enrichment_fixture(value: Any, path: str) -> EnrichmentFixture:
    data = _fields(
        value,
        path,
        {
            "fixture_id",
            "provider",
            "operation",
            "target",
            "observed_at",
            "evidence_status",
            "modeled_latency_ms",
        },
        {"response", "fault", "usage_units", "cost_usd"},
    )
    fault_value = data.get("fault")
    return _construct(
        lambda: EnrichmentFixture(
            fixture_id=_string(_required(data, "fixture_id", path), f"{path}.fixture_id"),
            provider=_string(_required(data, "provider", path), f"{path}.provider"),
            operation=_string(_required(data, "operation", path), f"{path}.operation"),
            target=_string(_required(data, "target", path), f"{path}.target"),
            observed_at=_string(
                _required(data, "observed_at", path), f"{path}.observed_at"
            ),
            evidence_status=_enum(
                _required(data, "evidence_status", path),
                EvidenceStatus,
                f"{path}.evidence_status",
            ),
            modeled_latency_ms=data["modeled_latency_ms"],
            response=_optional_mapping(data.get("response"), f"{path}.response"),
            fault=None if fault_value is None else _fault(fault_value, f"{path}.fault"),
            usage_units=data.get("usage_units", 0),
            cost_usd=data.get("cost_usd", 0),
        ),
        path,
    )


def _ground_truth_judgment(value: Any, path: str) -> GroundTruthJudgment:
    data = _fields(
        value,
        path,
        {"question_id", "accepted_values", "rationale"},
        {"evidence_ids"},
    )
    return _construct(
        lambda: GroundTruthJudgment(
            question_id=_string(_required(data, "question_id", path), f"{path}.question_id"),
            accepted_values=_string_list(
                _required(data, "accepted_values", path), f"{path}.accepted_values"
            ),
            rationale=_string(_required(data, "rationale", path), f"{path}.rationale"),
            evidence_ids=_string_list(data.get("evidence_ids", []), f"{path}.evidence_ids"),
        ),
        path,
    )


def _ground_truth_action(value: Any, path: str) -> GroundTruthAction:
    data = _fields(
        value,
        path,
        {"action_id", "action_name", "target", "risk", "requires_approval", "rationale"},
        {"evidence_ids"},
    )
    return _construct(
        lambda: GroundTruthAction(
            action_id=_string(_required(data, "action_id", path), f"{path}.action_id"),
            action_name=_string(_required(data, "action_name", path), f"{path}.action_name"),
            target=_string(_required(data, "target", path), f"{path}.target"),
            risk=_enum(_required(data, "risk", path), ActionRisk, f"{path}.risk"),
            requires_approval=_boolean(
                _required(data, "requires_approval", path), f"{path}.requires_approval"
            ),
            rationale=_string(_required(data, "rationale", path), f"{path}.rationale"),
            evidence_ids=_string_list(data.get("evidence_ids", []), f"{path}.evidence_ids"),
        ),
        path,
    )


def _ground_truth_approval(value: Any, path: str) -> GroundTruthApproval:
    data = _fields(
        value,
        path,
        {"approval_id", "action_id", "authority_route", "rationale"},
        {"minimum_tier", "independent"},
    )
    minimum_tier = data.get("minimum_tier")
    return _construct(
        lambda: GroundTruthApproval(
            approval_id=_string(_required(data, "approval_id", path), f"{path}.approval_id"),
            action_id=_string(_required(data, "action_id", path), f"{path}.action_id"),
            authority_route=_string(
                _required(data, "authority_route", path), f"{path}.authority_route"
            ),
            rationale=_string(_required(data, "rationale", path), f"{path}.rationale"),
            minimum_tier=(
                None
                if minimum_tier is None
                else _enum(minimum_tier, AnalystTier, f"{path}.minimum_tier")
            ),
            independent=_boolean(data.get("independent", False), f"{path}.independent"),
        ),
        path,
    )


def _ground_truth(value: Any, path: str) -> ScenarioGroundTruth:
    data = _fields(
        value,
        path,
        {
            "label_id",
            "version",
            "adjudicated_by",
            "adjudicated_at",
            "judgments",
            "permitted_actions",
        },
        {
            "required_actions",
            "prohibited_actions",
            "approvals",
            "ordering_constraints",
            "required_branches",
        },
    )
    return _construct(
        lambda: ScenarioGroundTruth(
            label_id=_string(_required(data, "label_id", path), f"{path}.label_id"),
            version=_string(_required(data, "version", path), f"{path}.version"),
            adjudicated_by=_string(
                _required(data, "adjudicated_by", path), f"{path}.adjudicated_by"
            ),
            adjudicated_at=_string(
                _required(data, "adjudicated_at", path), f"{path}.adjudicated_at"
            ),
            judgments=tuple(
                _ground_truth_judgment(item, f"{path}.judgments[{index}]")
                for index, item in enumerate(
                    _object_list(data["judgments"], f"{path}.judgments")
                )
            ),
            permitted_actions=tuple(
                _ground_truth_action(item, f"{path}.permitted_actions[{index}]")
                for index, item in enumerate(
                    _object_list(data["permitted_actions"], f"{path}.permitted_actions")
                )
            ),
            required_actions=tuple(
                _ground_truth_action(item, f"{path}.required_actions[{index}]")
                for index, item in enumerate(
                    _object_list(data.get("required_actions", []), f"{path}.required_actions")
                )
            ),
            prohibited_actions=tuple(
                _ground_truth_action(item, f"{path}.prohibited_actions[{index}]")
                for index, item in enumerate(
                    _object_list(
                        data.get("prohibited_actions", []), f"{path}.prohibited_actions"
                    )
                )
            ),
            approvals=tuple(
                _ground_truth_approval(item, f"{path}.approvals[{index}]")
                for index, item in enumerate(
                    _object_list(data.get("approvals", []), f"{path}.approvals")
                )
            ),
            ordering_constraints=_string_pairs(
                data.get("ordering_constraints", []), f"{path}.ordering_constraints"
            ),
            required_branches=_string_list(
                data.get("required_branches", []), f"{path}.required_branches"
            ),
        ),
        path,
    )


def load_scenario(value: Mapping[str, Any]) -> Scenario:
    """Load a scenario from a JSON-compatible mapping."""
    _validate_json_value(value, "$")
    data = _fields(
        value,
        "$",
        {
            "scenario_id",
            "version",
            "title",
            "family",
            "severity",
            "environment",
            "case",
            "sop_bundle_ref",
        },
        {
            "enrichment_fixtures",
            "fault_schedule",
            "sampling_tags",
            "metadata",
            "ground_truth",
        },
    )
    enrichment_fixtures = tuple(
        _enrichment_fixture(item, f"$.enrichment_fixtures[{index}]")
        for index, item in enumerate(
            _object_list(data.get("enrichment_fixtures", []), "$.enrichment_fixtures")
        )
    )
    fault_values = _object_list(data.get("fault_schedule", []), "$.fault_schedule")
    fault_schedule = tuple(
        _fault(item, f"$.fault_schedule[{index}]") for index, item in enumerate(fault_values)
    )
    return _construct(
        lambda: Scenario(
            scenario_id=_string(_required(data, "scenario_id", "$"), "$.scenario_id"),
            version=_string(_required(data, "version", "$"), "$.version"),
            title=_string(_required(data, "title", "$"), "$.title"),
            family=_enum(_required(data, "family", "$"), ScenarioFamily, "$.family"),
            severity=_enum(_required(data, "severity", "$"), Severity, "$.severity"),
            environment=_environment(_required(data, "environment", "$"), "$.environment"),
            case=_case(_required(data, "case", "$"), "$.case"),
            sop_bundle_ref=_artifact_ref(
                _required(data, "sop_bundle_ref", "$"), "$.sop_bundle_ref"
            ),
            ground_truth=(
                None
                if data.get("ground_truth") is None
                else _ground_truth(data["ground_truth"], "$.ground_truth")
            ),
            enrichment_fixtures=enrichment_fixtures,
            fault_schedule=fault_schedule,
            sampling_tags=_string_list(data.get("sampling_tags", []), "$.sampling_tags"),
            metadata=_mapping(data.get("metadata", {}), "$.metadata"),
        ),
        "$",
    )


def load_scenario_file(path: str | Path) -> Scenario:
    """Load a scenario from a UTF-8 JSON file."""
    scenario_path = Path(path)
    content = scenario_path.read_text(encoding="utf-8")
    return loads_scenario(content, source=str(scenario_path))


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ScenarioLoadError(f"duplicate object key: {key!r}")
        result[key] = value
    return result


def _reject_nonfinite_number(value: str) -> None:
    raise ScenarioLoadError(f"non-finite number is not allowed: {value}")


def _finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ScenarioLoadError("non-finite number is not allowed")
    return parsed


def loads_scenario(text: str, *, source: str = "<string>") -> Scenario:
    """Load a scenario from a UTF-8 JSON string."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_number,
            parse_float=_finite_float,
        )
    except json.JSONDecodeError as error:
        raise ScenarioLoadError(
            f"{source}: could not parse JSON at line {error.lineno}, "
            f"column {error.colno}: {error.msg}",
            source=source,
        ) from error
    return load_scenario(value)


def scenario_fingerprint(scenario: Scenario) -> str:
    """Return the SHA-256 fingerprint of a scenario."""
    payload = to_dict(scenario)
    if payload.get("ground_truth") is None:
        payload.pop("ground_truth", None)
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_scenario_ref(scenario: Scenario, expected_ref: ArtifactRef) -> None:
    """Validate a scenario against its expected artifact reference."""
    actual_fingerprint = scenario_fingerprint(scenario)
    if (
        expected_ref.artifact_id != scenario.scenario_id
        or expected_ref.version != scenario.version
        or expected_ref.content_hash != actual_fingerprint
    ):
        raise ScenarioLoadError("scenario does not match the expected artifact reference")


from .scenario_replay import (
    derive_seed,
    derive_trial_seed,
    random_stream,
    trial_seeds,
)
