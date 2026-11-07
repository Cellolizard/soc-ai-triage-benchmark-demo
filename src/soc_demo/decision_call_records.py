"""Store normalized decision-service calls and their known charges."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from .decision_models import DecisionRequest, DecisionResponse, validate_decision_response
from .errors import WorkflowError
from .failures import RunFailure
from .trace import StageSpan


def _cost_amount(value: str) -> Decimal:
    if not isinstance(value, str):
        raise WorkflowError("decision cost must be a decimal string")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise WorkflowError("invalid decision cost") from error
    if not amount.is_finite() or amount < 0:
        raise WorkflowError("decision cost must be finite and nonnegative")
    return amount


def copy_decision_costs(costs: Mapping[str, str]) -> dict[str, str]:
    """Validate and detach service subtotals from the caller's mapping."""
    if not isinstance(costs, Mapping):
        raise WorkflowError("decision_model_costs must be a mapping")
    copied = dict(costs)
    for service, amount in copied.items():
        if not isinstance(service, str) or not service.strip():
            raise WorkflowError("decision cost requires a service name")
        _cost_amount(amount)
    return copied


@dataclass(frozen=True, slots=True)
class DecisionCallRecord:
    """Record one normalized decision request, its stage and its known charge.

    Attributes:
        request: Submitted questions and their service binding.
        response: Validated service answer, when available.
        stage_span: Logical interval linked to the local call ID.
        cost_usd: Known portion of the charge as a decimal string.
        unknown_charge: Whether any portion of the charge is unknown.
        failure: Recorded failure at the linked stage, if one occurred.
    """

    request: DecisionRequest
    response: DecisionResponse | None
    stage_span: StageSpan
    cost_usd: str
    unknown_charge: bool
    failure: RunFailure | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request, DecisionRequest):
            raise WorkflowError("decision call requires a normalized request")
        if (
            not isinstance(self.stage_span, StageSpan)
            or self.stage_span.kind != "decision_model_call"
            or self.stage_span.record_ids != (self.request.call_id,)
        ):
            raise WorkflowError("decision call stage must link its request")
        if type(self.unknown_charge) is not bool:
            raise WorkflowError("unknown_charge must be a boolean")
        _cost_amount(self.cost_usd)
        if self.failure is not None and (
            not isinstance(self.failure, RunFailure)
            or self.failure.stage_id != self.stage_span.stage_id
        ):
            raise WorkflowError("decision failure must identify its call stage")
        if self.response is None:
            if self.failure is None:
                raise WorkflowError("missing decision response requires a recorded failure")
        elif isinstance(self.response, DecisionResponse):
            validate_decision_response(self.response, self.request)
        else:
            raise WorkflowError("decision call requires a normalized response")

    @property
    def completion_offset_ms(self) -> int:
        """Return the logical completion time relative to run start, in milliseconds."""
        return self.stage_span.end_offset_ms
