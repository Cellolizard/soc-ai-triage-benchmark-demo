"""Define versioned run snapshots and storage contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Protocol

from .arm_capabilities import GOOGLE_DECISION_ARMS
from .decision_snapshot_validation import workflow_feature_level
from .domain import Evaluation, ExperimentArm, RunMode, ScenarioFamily
from .metric_records import CostBreakdown, RunMetrics, StageMetrics
from .run_validation import validate_snapshot_metrics

if TYPE_CHECKING:
    from .experiment_manifest import ExperimentManifest


class RunStoreError(Exception):
    """Report a run storage error without including recorded payloads."""


class RunConflictError(RunStoreError):
    """Report a run ID that already identifies different content."""


class RunFormatError(RunStoreError):
    """Report an unsupported or inconsistent run snapshot."""


@dataclass(frozen=True, slots=True)
class StoredExperimentManifest:
    """Contain an immutable, canonical experiment manifest from the run store."""

    experiment_id: str
    trial_index: int
    manifest_json: str = field(repr=False)
    manifest_hash: str

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id:
            raise RunFormatError("stored experiment ID is invalid")
        if type(self.trial_index) is not int or self.trial_index < 0:
            raise RunFormatError("stored experiment trial index is invalid")
        if not isinstance(self.manifest_json, str):
            raise RunFormatError("stored experiment manifest is invalid")
        try:
            document = json.loads(
                self.manifest_json,
                object_pairs_hook=_unique_object,
                parse_constant=_reject_constant,
            )
            canonical = json.dumps(
                document, sort_keys=True, separators=(",", ":"),
                ensure_ascii=True, allow_nan=False,
            )
        except (TypeError, ValueError, OverflowError) as error:
            raise RunFormatError("stored experiment manifest is invalid") from error
        if (
            not isinstance(document, dict)
            or canonical != self.manifest_json
            or document.get("experiment_id") != self.experiment_id
            or document.get("trial_index") != self.trial_index
            or type(document.get("trial_index")) is not int
            or not isinstance(self.manifest_hash, str)
            or hashlib.sha256(canonical.encode("utf-8")).hexdigest() != self.manifest_hash
        ):
            raise RunFormatError("stored experiment manifest does not match its identity")


@dataclass(frozen=True, slots=True)
class ExperimentRunMembership:
    """Associate one saved run with its declared experiment slot."""

    experiment_id: str
    trial_index: int
    scenario_id: str
    arm: ExperimentArm
    run_id: str
    scenario_family: ScenarioFamily
    profile_id: str
    profile_version: str
    profile_hash: str
    mode: RunMode

    def __post_init__(self) -> None:
        for name in (
            "experiment_id", "scenario_id", "run_id", "profile_id", "profile_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise RunFormatError(f"experiment membership {name} is invalid")
        if type(self.trial_index) is not int or self.trial_index < 0:
            raise RunFormatError("experiment membership trial index is invalid")
        if not isinstance(self.arm, ExperimentArm):
            raise RunFormatError("experiment membership arm is invalid")
        if not isinstance(self.scenario_family, ScenarioFamily):
            raise RunFormatError("experiment membership scenario family is invalid")
        if not isinstance(self.mode, RunMode):
            raise RunFormatError("experiment membership mode is invalid")
        if (
            not isinstance(self.profile_hash, str)
            or len(self.profile_hash) != 64
            or any(char not in "0123456789abcdef" for char in self.profile_hash)
        ):
            raise RunFormatError("experiment membership profile hash is invalid")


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
        document = None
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
            context = _snapshot_context(document)
            raise RunFormatError(
                f"run snapshot{context} is invalid: {error}"
            ) from error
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

    def save_many(self, snapshots: Iterable[RunSnapshot]) -> None:
        """Save snapshots atomically or reject conflicting content."""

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

    def register_experiment(self, manifest: ExperimentManifest) -> None:
        """Register the immutable manifest or reject a conflicting experiment ID."""

    def save_experiment_runs(
        self,
        manifest: ExperimentManifest,
        snapshots: Iterable[RunSnapshot],
        evaluations: Iterable[Evaluation] = (),
    ) -> None:
        """Save a manifest, run snapshots, evaluations, and memberships atomically."""

    def get_experiment_manifest(
        self, experiment_id: str,
    ) -> StoredExperimentManifest | None:
        """Return a verified stored manifest, or None when it is not registered."""

    def list_experiment_manifests(self) -> tuple[StoredExperimentManifest, ...]:
        """List verified experiment manifests by experiment ID and trial."""

    def list_experiment_memberships(
        self, experiment_id: str, *, trial_index: int,
    ) -> tuple[ExperimentRunMembership, ...]:
        """Return verified run memberships for one experiment trial."""


def _validate_document(document: Any) -> None:
    if not isinstance(document, dict):
        raise RunFormatError("snapshot must be a JSON object")
    version = document.get("schema_version")
    if type(version) is not int or version not in {1, 2, 3, 4, 5, 6, 7}:
        raise RunFormatError("snapshot schema version is not supported")
    expected = {
        "schema_version", "experiment_input", "triage_result", "action_result", "metrics"
    }
    triage = document["triage_result"]
    neutral_capture = version == 7
    if neutral_capture:
        expected.add("workflow_schema_version")
        version = document["workflow_schema_version"]
        if type(version) is not int or version != workflow_feature_level(
            triage, document.get("investigation_config")
        ):
            raise RunFormatError("workflow schema version disagrees with the captured features")
    if any(present != neutral_capture for present in (
        "decision_calls" in triage, "decision_model_costs" in triage["cost"],
        "decision_model_costs" in document["metrics"]["cost"],
    )):
        raise RunFormatError("decision record fields do not match the snapshot schema")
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
    if (version in {4, 5, 6}) != (approval_simulation is not None):
        raise RunFormatError("approval simulation traces require snapshot schema version 4")
    release_decision = (
        approval_simulation.get("release_decision")
        if isinstance(approval_simulation, dict) else None
    )
    if (version in {5, 6}) != (release_decision is not None):
        raise RunFormatError(
            "approval release decisions require snapshot schema version 5 or later"
        )
    spec = document["experiment_input"]["spec"]
    configuration = spec["configuration"]
    if (configuration["arm"] in GOOGLE_DECISION_ARMS) != neutral_capture:
        raise RunFormatError("Google decision runs require snapshot schema version 7")
    if has_investigation:
        investigation = triage["investigation"]
        investigation_configuration = document["investigation_config"]
        has_mcp = bool(investigation_configuration.get("mcp_tool_definitions"))
        if has_mcp and version not in {3, 4, 5, 6}:
            raise RunFormatError(
                "MCP investigation records require snapshot schema version 3 or later"
            )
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
                raise RunFormatError("MCP investigation records require schema version 3 or later")
    triage_run = triage["experiment_run"]
    action = document["action_result"]
    release_proposal = (
        release_decision.get("proposal")
        if isinstance(release_decision, dict) else None
    )
    has_endpoint_release_checks = any(
        attempt.get("operation") in {
            "configuration_item_release_check",
            "host_state_release_check",
        }
        for attempt in triage_run.get("enrichment_attempts", [])
    )
    if (
        version == 5
        and isinstance(release_proposal, dict)
        and release_proposal.get("action_name") == "isolate_endpoint"
        and has_endpoint_release_checks
    ):
        raise RunFormatError("endpoint release checks require snapshot schema version 6")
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
        release_execution = _validate_action_release_transition(
            triage, triage_run, action, run,
        )
        for name, value in triage_run.items():
            allowed_changes = {"action_attempts", "ended_at", "terminal_outcome"}
            if release_execution:
                allowed_changes.update({"action_proposals", "action_release_decisions"})
            if name not in allowed_changes and (
                run[name] != value
            ):
                raise RunFormatError("action result changed the triage records")
        if (
            action["action_attempts"] != run["action_attempts"]
            or action["ended_at"] != run["ended_at"]
            or action["status"] != run["terminal_outcome"]
        ):
            raise RunFormatError("action result does not match its experiment run")
    if version in {5, 6} and release_decision["outcome"] == "allowed" and action is None:
        raise RunFormatError("an allowed approval release requires a simulated action result")
    if not isinstance(run["terminal_outcome"], str) or not run["terminal_outcome"]:
        raise RunFormatError("snapshot requires a terminal outcome")
    for name in ("model_responses", "typesafe_responses"):
        if any("raw_response" in response for response in triage[name]):
            raise RunFormatError("snapshot must exclude raw provider response bodies")
    for name in ("model_requests", "typesafe_requests"):
        if any(request["run_id"] != run["run_id"] for request in triage[name]):
            raise RunFormatError("provider request belongs to a different run")
    validate_snapshot_metrics(document, _load_metrics(document["metrics"]))


def _validate_action_release_transition(triage, triage_run, action, action_run) -> bool:
    """Allow one exact A2 or A3 candidate to enter action execution after release."""
    proposals_changed = action_run.get("action_proposals") != triage_run.get("action_proposals")
    releases = action_run.get("action_release_decisions", [])
    if not proposals_changed and not releases:
        return False
    simulation = triage.get("approval_simulation")
    release = simulation.get("release_decision") if isinstance(simulation, dict) else None
    if (
        not isinstance(release, dict)
        or release.get("outcome") != "allowed"
        or len(releases) != 1
        or releases[0] != release
    ):
        raise RunFormatError("action proposals require a recorded approval release decision")
    gates = [
        gate for gate in triage_run.get("action_gate_decisions", [])
        if gate.get("gate_id") == release.get("gate_id")
    ]
    if len(gates) != 1:
        raise RunFormatError("approval release must identify one original action gate")
    gate = gates[0]
    request = gate.get("approval_request")
    authority_class = (
        request.get("authority_class") if isinstance(request, dict) else None
    )
    expected_status = {
        "A2": "a2_approval_pending",
        "A3": "a3_approval_pending",
    }
    if (
        gate.get("outcome") != "blocked"
        or not isinstance(request, dict)
        or not isinstance(authority_class, str)
        or authority_class not in expected_status
        or gate.get("routing_status")
        != expected_status[authority_class]
        or request.get("request_id") != release.get("approval_request_id")
        or gate.get("proposal") != release.get("proposal")
    ):
        raise RunFormatError("approval release must match its blocked proposal and request")
    expected_proposals = [
        *triage_run.get("action_proposals", []), gate["proposal"],
    ]
    if action_run.get("action_proposals") != expected_proposals:
        raise RunFormatError("approval release must add only its exact blocked proposal")
    approval_simulation = simulation.get("result", {})
    expected_records = approval_simulation.get("approval_records", [])
    if (
        action.get("approval_records", []) != expected_records
        or action.get("role_approval_policy") != simulation.get("plan", {}).get("policy")
    ):
        raise RunFormatError("action execution must preserve its approved identities")
    expected_approval_ids = [record.get("approval_id") for record in expected_records]
    if release.get("approval_record_ids") != expected_approval_ids:
        raise RunFormatError("approval release must identify its complete approval records")
    return True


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


def _snapshot_context(document: Any) -> str:
    """Return scenario and arm identifiers when a snapshot can provide them."""
    if not isinstance(document, dict):
        return ""
    triage = document.get("triage_result")
    run = triage.get("experiment_run") if isinstance(triage, dict) else None
    if not isinstance(run, dict):
        return ""
    scenario = run.get("scenario_ref")
    scenario_id = scenario.get("artifact_id") if isinstance(scenario, dict) else None
    arm = run.get("arm")
    if not all(isinstance(value, str) and value for value in (scenario_id, arm)):
        return ""
    return f" for {scenario_id}/{arm}"
