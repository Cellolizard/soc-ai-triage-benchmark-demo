"""Define versioned run snapshots and storage contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from .domain import Evaluation, ExperimentArm, RunMode
from .metric_records import CostBreakdown, RunMetrics, StageMetrics
from .run_validation import validate_snapshot_metrics


class RunStoreError(Exception):
    """Report a run storage error without including recorded payloads."""


class RunConflictError(RunStoreError):
    """Report a run ID that already identifies different content."""


class RunFormatError(RunStoreError):
    """Report an unsupported or inconsistent run snapshot."""


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Identify a saved run and summarize its recorded timing and cost."""

    run_id: str
    scenario_id: str
    arm: ExperimentArm
    mode: RunMode
    started_at: str
    ended_at: str
    terminal_outcome: str
    total_latency_ms: int
    total_known_cost_usd: str
    unknown_charge_count: int
    unknown_duration_count: int


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """Contain immutable JSON for inspection, not executable provider replay.

    Provider response bodies are excluded. Normalized model outputs and synthetic
    inputs remain available for analysis.
    """

    document_json: str = field(repr=False)

    def __post_init__(self) -> None:
        try:
            document = json.loads(
                self.document_json,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            _validate_document(document)
            canonical = json.dumps(
                document, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            )
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
            raise RunFormatError("run snapshot is invalid") from error
        object.__setattr__(self, "document_json", canonical)

    @property
    def schema_version(self) -> int:
        """Return the snapshot schema version."""
        return self.to_dict()["schema_version"]

    @property
    def content_hash(self) -> str:
        """Return the SHA-256 hash of the canonical snapshot."""
        return hashlib.sha256(self.document_json.encode("utf-8")).hexdigest()

    @property
    def metrics(self) -> RunMetrics:
        """Load metrics without rerunning a model or workflow."""
        return _load_metrics(self.to_dict()["metrics"])

    @property
    def summary(self) -> RunSummary:
        """Return query metadata for the recorded terminal outcome."""
        document = self.to_dict()
        result = document["action_result"] or document["triage_result"]
        run = result["experiment_run"]
        metrics = _load_metrics(document["metrics"])
        return RunSummary(
            run_id=run["run_id"],
            scenario_id=run["scenario_ref"]["artifact_id"],
            arm=ExperimentArm(run["arm"]),
            mode=RunMode(run["mode"]),
            started_at=_timestamp(run["started_at"]),
            ended_at=_timestamp(run["ended_at"]),
            terminal_outcome=run["terminal_outcome"],
            total_latency_ms=metrics.total_latency_ms,
            total_known_cost_usd=metrics.cost.total_known_cost_usd,
            unknown_charge_count=metrics.cost.unknown_charge_count,
            unknown_duration_count=metrics.unknown_duration_count,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return an independent copy of the snapshot document."""
        return json.loads(self.document_json)


class RunStore(Protocol):
    """Define append-only storage for terminal run snapshots."""

    def save(self, snapshot: RunSnapshot) -> None:
        """Save a snapshot or reject conflicting content for the same run ID."""

    def get(self, run_id: str) -> RunSnapshot | None:
        """Return a saved snapshot, or None if the run ID is unknown."""

    def list_runs(
        self,
        *,
        arm: ExperimentArm | None = None,
        mode: RunMode | None = None,
        scenario_id: str | None = None,
        terminal_outcome: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[RunSummary, ...]:
        """List summaries by descending start time, then ascending run ID."""

    def save_evaluation(self, evaluation: Evaluation) -> None:
        """Save an immutable evaluation bound to a previously saved run."""

    def save_evaluations(self, evaluations: Iterable[Evaluation]) -> None:
        """Save a batch of evaluations atomically."""

    def get_evaluation(self, evaluation_id: str) -> Evaluation | None:
        """Return a saved evaluation, or None when its ID is unknown."""

    def list_evaluations(self, run_id: str) -> tuple[Evaluation, ...]:
        """List a run's evaluations by descending evaluation time, then ID."""


def _validate_document(document: Any) -> None:
    if not isinstance(document, dict):
        raise RunFormatError("snapshot must be a JSON object")
    version = document.get("schema_version")
    if type(version) is not int or version not in {1, 2, 3, 4}:
        raise RunFormatError("snapshot schema version is not supported")
    expected = {
        "schema_version", "experiment_input", "triage_result", "action_result", "metrics"
    }
    triage = document["triage_result"]
    investigation = triage.get("investigation")
    has_investigation = investigation is not None
    if has_investigation:
        expected.add("investigation_config")
    if set(document) != expected:
        raise RunFormatError("snapshot fields do not match the supported schema")
    if version in {2, 3} and not has_investigation:
        raise RunFormatError("snapshot schema version requires an investigation trace")
    if version == 1 and has_investigation:
        raise RunFormatError("investigation traces require snapshot schema version 2 or later")
    approval_simulation = triage.get("approval_simulation")
    if (version == 4) != (approval_simulation is not None):
        raise RunFormatError("approval simulation traces require snapshot schema version 4")
    spec = document["experiment_input"]["spec"]
    configuration = spec["configuration"]
    if has_investigation:
        investigation = triage["investigation"]
        investigation_configuration = document["investigation_config"]
        has_mcp = bool(investigation_configuration.get("mcp_tool_definitions"))
        if has_mcp and version not in {3, 4}:
            raise RunFormatError("MCP investigation records require snapshot schema version 3 or 4")
        if has_mcp:
            if not isinstance(investigation, dict) or not {
                "turns", "mcp_tool_executions",
            }.issubset(investigation):
                raise RunFormatError("MCP snapshots require complete investigation records")
        else:
            if version == 3 or (
                "turns" in investigation or "mcp_tool_executions" in investigation
                or any(request.get("tools") for request in triage["model_requests"])
            ):
                raise RunFormatError("MCP investigation records require schema version 3 or 4")
    triage_run = triage["experiment_run"]
    action = document["action_result"]
    run = action["experiment_run"] if action is not None else triage_run
    for name in ("run_id", "scenario_ref", "sop_bundle_ref", "configuration_ref", "started_at"):
        if spec[name] != triage_run[name] or spec[name] != run[name]:
            raise RunFormatError("snapshot inputs and results identify different runs")
    for name in ("arm", "mode", "cache_mode", "seed"):
        if configuration[name] != triage_run[name] or configuration[name] != run[name]:
            raise RunFormatError("snapshot configuration does not match the results")
    for name in ("workflow_version", "policy_version"):
        if triage[name] != spec[name]:
            raise RunFormatError("snapshot versions do not match the input")
    ExperimentArm(run["arm"])
    RunMode(run["mode"])
    if triage["status"] != triage_run["terminal_outcome"]:
        raise RunFormatError("triage status does not match the recorded outcome")
    if action is not None:
        if triage["failure"] is not None:
            raise RunFormatError("actions cannot follow failed triage")
        for name, value in triage_run.items():
            if name not in {"action_attempts", "ended_at", "terminal_outcome"} and (
                run[name] != value
            ):
                raise RunFormatError("action result changed the triage records")
        if (
            action["action_attempts"] != run["action_attempts"]
            or action["ended_at"] != run["ended_at"]
            or action["status"] != run["terminal_outcome"]
        ):
            raise RunFormatError("action result does not match its experiment run")
    if not isinstance(run["terminal_outcome"], str) or not run["terminal_outcome"]:
        raise RunFormatError("snapshot requires a terminal outcome")
    for name in ("model_responses", "typesafe_responses"):
        if any("raw_response" in response for response in triage[name]):
            raise RunFormatError("snapshot must exclude raw provider response bodies")
    for name in ("model_requests", "typesafe_requests"):
        if any(request["run_id"] != run["run_id"] for request in triage[name]):
            raise RunFormatError("provider request belongs to a different run")
    validate_snapshot_metrics(document, _load_metrics(document["metrics"]))


def _load_metrics(value: dict[str, Any]) -> RunMetrics:
    try:
        values = dict(value)
        values["cost"] = CostBreakdown(**values["cost"])
        values["stage_metrics"] = tuple(StageMetrics(**stage) for stage in values["stage_metrics"])
        for name in (
            "review_outcome_counts", "audit_event_type_counts",
            "approval_task_outcome_counts",
        ):
            if name not in values:
                continue
            values[name] = tuple(tuple(pair) for pair in values[name])
        return RunMetrics(**values)
    except (TypeError, ValueError, KeyError) as error:
        raise RunFormatError("snapshot metrics are invalid") from error


def _timestamp(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise RunFormatError("snapshot timestamps must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise RunFormatError("snapshot JSON must not contain duplicate keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise RunFormatError("snapshot JSON must contain only finite numbers")
