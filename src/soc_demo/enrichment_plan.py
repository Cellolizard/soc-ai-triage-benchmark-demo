"""Execute deterministic enrichment plans shared by API-backed arms."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Protocol

from .domain import (
    Case,
    EnrichmentAttempt,
    ExperimentArm,
)
from .enrichment import EnrichmentRequest
from .enrichment_mock import MockEnrichmentProvider
from .enrichment_service import EnrichmentService
from .errors import WorkflowError
from .experiment import ExperimentCost, ExperimentInput
from .trace import StageSpan


class EnrichmentPlanner(Protocol):
    """Define the deterministic enrichment plan for an API-backed arm."""

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return the ordered precomputed enrichment plan."""


@dataclass(frozen=True, slots=True)
class EnrichmentStep:
    """Define one deterministic enrichment lookup in a plan."""

    step_id: str
    provider: str
    operation: str
    target: str
    fixture_id: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("step_id", self.step_id),
            ("operation", self.operation),
            ("target", self.target),
        ):
            _require_identifier(value, name)
        _require_identifier(self.provider, "provider", allow_whitespace=True)
        if self.fixture_id is not None:
            _require_identifier(self.fixture_id, "fixture_id")


@dataclass(frozen=True, slots=True)
class InvestigationContext:
    """Provide an isolated copy of the case and completed enrichment evidence."""

    case: Case
    evidence_by_step: Mapping[str, EnrichmentAttempt]

    def __post_init__(self) -> None:
        if not isinstance(self.case, Case):
            raise WorkflowError("case must be a Case value")
        if not isinstance(self.evidence_by_step, Mapping):
            raise WorkflowError("evidence_by_step must be a mapping")
        for step_id, attempt in self.evidence_by_step.items():
            _require_identifier(step_id, "evidence step ID")
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError("evidence values must be EnrichmentAttempt values")
        object.__setattr__(self, "case", deepcopy(self.case))
        object.__setattr__(self, "evidence_by_step", deepcopy(dict(self.evidence_by_step)))


class InvestigationPlanner(Protocol):
    """Select further enrichment from the case and evidence already collected."""

    def plan(self, context: InvestigationContext) -> tuple[EnrichmentStep, ...]:
        """Return the ordered lookups for one investigation layer."""


@dataclass(frozen=True, slots=True)
class InvestigationLayer:
    """Configure one planning pass and its explicit modeled latency."""

    layer_id: str
    planner: InvestigationPlanner
    planning_latency_ms: int

    def __post_init__(self) -> None:
        _require_identifier(self.layer_id, "layer_id")
        if not callable(getattr(self.planner, "plan", None)):
            raise WorkflowError("investigation planner must implement plan")
        _require_nonnegative_integer(self.planning_latency_ms, "planning_latency_ms")


@dataclass(frozen=True, slots=True)
class PrecomputedEnrichmentResult:
    """Contain the evidence and timing produced by a deterministic plan."""

    attempts: tuple[EnrichmentAttempt, ...]
    evidence_by_step: Mapping[str, EnrichmentAttempt]
    stage_spans: tuple[StageSpan, ...]
    cost: ExperimentCost
    completion_offset_ms: int

    def __post_init__(self) -> None:
        for attempt in self.attempts:
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError(
                    "attempts must contain EnrichmentAttempt values"
                )
        try:
            copied_evidence = dict(self.evidence_by_step)
        except (TypeError, ValueError) as error:
            raise WorkflowError("evidence_by_step must be a mapping") from error
        object.__setattr__(self, "evidence_by_step", copied_evidence)
        for step_id, attempt in copied_evidence.items():
            _require_identifier(step_id, "evidence step ID")
            if not isinstance(attempt, EnrichmentAttempt):
                raise WorkflowError(
                    "evidence_by_step values must be EnrichmentAttempt values"
                )
        attempt_ids = {attempt.attempt_id for attempt in self.attempts}
        if any(
            attempt.attempt_id not in attempt_ids
            for attempt in copied_evidence.values()
        ):
            raise WorkflowError("evidence_by_step must reference attempts")
        stage_ids = tuple(span.stage_id for span in self.stage_spans)
        if len(stage_ids) != len(set(stage_ids)):
            raise WorkflowError("stage spans must have unique IDs")
        if any(span.end_offset_ms > self.completion_offset_ms for span in self.stage_spans):
            raise WorkflowError("completion_offset_ms must include every stage span")
        if not isinstance(self.cost, ExperimentCost):
            raise WorkflowError("cost must be an ExperimentCost value")
        _require_nonnegative_integer(self.completion_offset_ms, "completion_offset_ms")


def run_precomputed_enrichment(
    experiment_input: ExperimentInput,
    steps: Iterable[EnrichmentStep],
    *,
    investigation_layers: Iterable[InvestigationLayer] = (),
) -> PrecomputedEnrichmentResult:
    """Run initial lookups and bounded investigation layers in one mock session.

    Each layer plans once, after all preceding lookups finish. Investigation
    lookups reuse matching results, including missing or unavailable evidence;
    reuse is not a retry or a cache hit. Initial steps retain their declared
    execution order, including repeated lookups with distinct step IDs.
    """
    if not isinstance(experiment_input, ExperimentInput):
        raise WorkflowError("experiment_input must be an ExperimentInput value")
    if experiment_input.spec.configuration.arm not in {
        ExperimentArm.API_ONLY,
        ExperimentArm.API_LLM,
        ExperimentArm.API_TYPESAFE,
        ExperimentArm.API_LLM_TYPESAFE,
    }:
        raise WorkflowError("precomputed enrichment requires an API-backed arm")
    copied_steps = validate_enrichment_plan(steps)
    layers = validate_investigation_layers(investigation_layers)

    scenario = experiment_input.scenario
    provider = MockEnrichmentProvider(
        scenario.enrichment_fixtures,
        fault_schedule=scenario.fault_schedule,
    )
    service = EnrichmentService(
        provider,
        cache_mode=experiment_input.spec.configuration.cache_mode,
        cache_seed=experiment_input.spec.cache_seed,
        cache_latency_ms=experiment_input.spec.cache_latency_ms,
        scenario_fingerprint=experiment_input.spec.scenario_ref.content_hash,
        provider_version=provider.provider_version,
    )
    attempts_by_step: dict[str, EnrichmentAttempt] = {}
    attempts_by_lookup: dict[tuple[str, str, str], EnrichmentAttempt] = {}
    stage_spans: list[StageSpan] = []
    elapsed_ms = 0

    def execute(step: EnrichmentStep) -> None:
        nonlocal elapsed_ms
        request = EnrichmentRequest(
            run_id=experiment_input.spec.run_id,
            call_id=f"enrichment-{step.step_id}",
            provider=step.provider,
            operation=step.operation,
            target=step.target,
            requested_at=_timestamp_at(experiment_input.spec.started_at, elapsed_ms),
            fixture_id=step.fixture_id,
        )
        attempt = service.lookup(request)
        attempts_by_step[step.step_id] = attempt
        attempts_by_lookup[_lookup_key(step)] = attempt
        stage_spans.append(
            StageSpan(
                stage_id=f"enrichment-{step.step_id}",
                kind="enrichment",
                start_offset_ms=elapsed_ms,
                duration_ms=attempt.simulated_latency_ms,
                record_ids=(attempt.attempt_id,),
            )
        )
        elapsed_ms += attempt.simulated_latency_ms

    for step in copied_steps:
        execute(step)
    for layer in layers:
        selected = validate_enrichment_plan(
            layer.planner.plan(InvestigationContext(scenario.case, attempts_by_step)),
            source=f"investigation layer {layer.layer_id}",
        )
        for step in selected:
            previous = attempts_by_step.get(step.step_id)
            if previous is not None and _lookup_key(previous) != _lookup_key(step):
                raise WorkflowError("investigation step ID conflicts with an earlier lookup")
        stage_spans.append(StageSpan(
            stage_id=f"investigation-{layer.layer_id}",
            kind="enrichment_planning",
            start_offset_ms=elapsed_ms,
            duration_ms=layer.planning_latency_ms,
        ))
        elapsed_ms += layer.planning_latency_ms
        for step in selected:
            previous = attempts_by_step.get(step.step_id) or attempts_by_lookup.get(
                _lookup_key(step)
            )
            if previous is None:
                execute(step)
            else:
                if step.fixture_id is not None and step.fixture_id != previous.fixture_id:
                    raise WorkflowError("investigation fixture ID conflicts with reused evidence")
                attempts_by_step[step.step_id] = previous

    attempts = service.history
    enrichment_cost = sum(
        (
            Decimal(str(attempt.cost_usd))
            for attempt in attempts
            if attempt.cost_usd is not None
        ),
        Decimal(0),
    )
    unknown_charges = sum(1 for attempt in attempts if attempt.cost_usd is None)
    return PrecomputedEnrichmentResult(
        attempts=attempts,
        evidence_by_step=attempts_by_step,
        stage_spans=tuple(stage_spans),
        cost=ExperimentCost(
            enrichment_cost_usd=_decimal_string(enrichment_cost),
            unknown_charge_count=unknown_charges,
        ),
        completion_offset_ms=elapsed_ms,
    )


def validate_enrichment_plan(
    value: object,
    *,
    source: str = "enrichment plan",
) -> tuple[EnrichmentStep, ...]:
    """Validate and materialize an ordered enrichment plan."""
    if not isinstance(value, Iterable):
        raise WorkflowError(f"{source} must return an iterable")
    try:
        steps = tuple(value)
    except TypeError as error:
        raise WorkflowError(f"{source} must return an iterable") from error
    for step in steps:
        if not isinstance(step, EnrichmentStep):
            raise WorkflowError(f"{source} must return EnrichmentStep values")
    step_ids = tuple(step.step_id for step in steps)
    if len(step_ids) != len(set(step_ids)):
        raise WorkflowError("enrichment steps must have unique IDs")
    return steps


def validate_investigation_layers(value: object) -> tuple[InvestigationLayer, ...]:
    """Materialize the ordered layers and reject ambiguous layer IDs."""
    if not isinstance(value, Iterable):
        raise WorkflowError("investigation_layers must be an iterable")
    layers = tuple(value)
    if any(not isinstance(layer, InvestigationLayer) for layer in layers):
        raise WorkflowError("investigation_layers must contain InvestigationLayer values")
    layer_ids = tuple(layer.layer_id for layer in layers)
    if len(layer_ids) != len(set(layer_ids)):
        raise WorkflowError("investigation layers must have unique IDs")
    return layers


def _lookup_key(value: EnrichmentStep | EnrichmentAttempt) -> tuple[str, str, str]:
    return value.provider, value.operation, value.target


def _timestamp_at(value: str, offset_ms: int) -> str:
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as error:
        raise WorkflowError("started_at must be an ISO 8601 timestamp") from error
    if timestamp.tzinfo is None:
        raise WorkflowError("started_at must include a timezone")
    _require_nonnegative_integer(offset_ms, "offset_ms")
    return (timestamp.astimezone(timezone.utc) + timedelta(milliseconds=offset_ms)).isoformat()


def _decimal_string(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _require_identifier(value: object, name: str, *, allow_whitespace: bool = False) -> None:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"{name} must be a non-empty string")
    if not allow_whitespace and any(character.isspace() for character in value):
        raise WorkflowError(f"{name} must not contain whitespace")


def _require_nonnegative_integer(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
