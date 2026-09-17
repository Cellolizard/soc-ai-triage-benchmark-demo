"""Execute enrichment plans against a supplied case view and retain completed work."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from .domain import Case
from .enrichment import EnrichmentRequest
from .enrichment_plan import (
    EnrichmentStep,
    InvestigationContext,
    InvestigationLayer,
    PrecomputedEnrichmentResult,
    _decimal_string,
    _lookup_key,
    _require_identifier,
    _timestamp_at,
    validate_enrichment_plan,
    validate_investigation_layers,
)
from .enrichment_service import EnrichmentService
from .errors import WorkflowError
from .experiment import ExperimentCost
from .trace import StageSpan


class EnrichmentPlanExecution:
    """Run one initial pass and its layers using a fresh enrichment service.

    The snapshot retains completed work if a later lookup or planner raises.
    Layer aliases reuse results without changing observation times or costs.
    """

    def __init__(
        self, service: EnrichmentService, *, run_id: str, started_at: str, case: Case,
        start_offset_ms: int = 0, stage_prefix: str = "", enforce_observation_time: bool = False,
    ) -> None:
        if not isinstance(service, EnrichmentService) or service.history:
            raise WorkflowError("execution requires a fresh EnrichmentService")
        if not isinstance(case, Case):
            raise WorkflowError("case must be a Case value")
        if not isinstance(stage_prefix, str) or not isinstance(enforce_observation_time, bool):
            raise WorkflowError(
                "stage_prefix must be a string and observation enforcement a boolean"
            )
        _require_identifier(run_id, "run_id")
        if stage_prefix:
            _require_identifier(stage_prefix, "stage_prefix")
        _timestamp_at(started_at, start_offset_ms)
        self._service = service
        self._run_id = run_id
        self._started_at = started_at
        self._case = deepcopy(case)
        self._elapsed_ms = start_offset_ms
        self._prefix = stage_prefix
        self._enforce_observation_time = enforce_observation_time
        self._by_step = {}
        self._by_lookup = {}
        self._spans = []
        self._used = False

    def run(
        self, steps: tuple[EnrichmentStep, ...], layers: tuple[InvestigationLayer, ...] = (),
    ) -> PrecomputedEnrichmentResult:
        """Execute a validated pass once, leaving progress available after an error."""
        if self._used:
            raise WorkflowError("enrichment execution cannot be reused")
        self._used = True
        steps = validate_enrichment_plan(steps)
        layers = validate_investigation_layers(layers)
        for step in steps:
            self._execute(step)
        for layer in layers:
            selected = validate_enrichment_plan(
                layer.planner.plan(InvestigationContext(self._case, self._by_step)),
                source=f"investigation layer {layer.layer_id}",
            )
            for step in selected:
                previous = self._by_step.get(step.step_id)
                if previous is not None and _lookup_key(previous) != _lookup_key(step):
                    raise WorkflowError("investigation step ID conflicts with an earlier lookup")
            self._spans.append(StageSpan(
                f"{self._prefix}investigation-{layer.layer_id}", "enrichment_planning",
                self._elapsed_ms, layer.planning_latency_ms,
            ))
            self._elapsed_ms += layer.planning_latency_ms
            for step in selected:
                previous = self._by_step.get(step.step_id) or self._by_lookup.get(_lookup_key(step))
                if previous is None:
                    self._execute(step)
                else:
                    if step.fixture_id is not None and step.fixture_id != previous.fixture_id:
                        raise WorkflowError(
                            "investigation fixture ID conflicts with reused evidence"
                        )
                    self._by_step[step.step_id] = previous
        return self.snapshot

    @property
    def snapshot(self) -> PrecomputedEnrichmentResult:
        """Return isolated records for completed work, including partial execution."""
        attempts = self._service.history
        with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
            cost = sum((Decimal(str(item.cost_usd)) for item in attempts
                        if item.cost_usd is not None), Decimal(0))
        return PrecomputedEnrichmentResult(
            attempts, deepcopy(self._by_step), tuple(self._spans),
            ExperimentCost(enrichment_cost_usd=_decimal_string(cost),
                           unknown_charge_count=sum(item.cost_usd is None for item in attempts)),
            self._elapsed_ms,
        )

    def _execute(self, step: EnrichmentStep) -> None:
        stage_id = f"{self._prefix}enrichment-{step.step_id}"
        attempt = self._service.lookup(EnrichmentRequest(
            self._run_id, stage_id, step.provider, step.operation, step.target,
            _timestamp_at(self._started_at, self._elapsed_ms), fixture_id=step.fixture_id,
        ))
        self._by_step[step.step_id] = attempt
        self._by_lookup[_lookup_key(step)] = attempt
        self._spans.append(StageSpan(
            stage_id, "enrichment", self._elapsed_ms, attempt.simulated_latency_ms,
            (attempt.attempt_id,),
        ))
        self._elapsed_ms += attempt.simulated_latency_ms
        if self._enforce_observation_time and (
            datetime.fromisoformat(attempt.observed_at.replace("Z", "+00:00"))
            > datetime.fromisoformat(_timestamp_at(self._started_at, self._elapsed_ms))
        ):
            raise WorkflowError("enrichment observation is not available at lookup completion")
