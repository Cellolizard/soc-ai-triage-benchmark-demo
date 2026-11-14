"""Configure bounded direct model-provider calls for synthetic experiments."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from threading import Lock
from typing import Any

from .arm_capabilities import GOOGLE_DECISION_ARMS, LLM_ARMS, TYPESAFE_ARMS
from .decision_model_stage import DecisionCostModel
from .decision_models import DecisionClient, DecisionRequest, DecisionResponse
from .domain import ExperimentArm, ModelReference
from .errors import WorkflowError
from .experiment import ExperimentInput
from .gemini import GeminiClientConfig, GeminiInteractionClient
from .gemini_decision import GeminiDecisionClient, GeminiDecisionConfig
from .http_transport import UrllibJsonTransport
from .llm_decision import LlmCostModel
from .llm_only_investigation import DEFAULT_MAX_TOOL_ROUNDS
from .models import ModelClient, ModelRequest, ModelResponse
from .typesafe import (
    TypeSafeClient,
    TypeSafeClientConfig,
    TypeSafeRequest,
    TypeSafeResponse,
    TypeSafeSystemOneClient,
)
from .typesafe_decision import TypeSafeCostModel


class ProviderCallBudgetExceeded(WorkflowError):
    """Report an attempted provider request after the configured call limit."""


@dataclass(slots=True)
class ProviderCallBudget:
    """Limit the number of model-provider requests in one command invocation."""

    maximum_calls: int
    calls: int = 0
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.maximum_calls) is not int or self.maximum_calls < 0:
            raise WorkflowError("maximum_calls must be a non-negative integer")
        if type(self.calls) is not int or self.calls < 0:
            raise WorkflowError("calls must be a non-negative integer")
        if self.calls > self.maximum_calls:
            raise WorkflowError("calls must not exceed maximum_calls")

    def acquire(self) -> None:
        """Reserve one request or fail before a provider client is invoked."""
        with self._lock:
            if self.calls >= self.maximum_calls:
                raise ProviderCallBudgetExceeded("provider call budget is exhausted")
            self.calls += 1


@dataclass(slots=True)
class BudgetedModelClient:
    """Apply a shared request budget before calling a model adapter."""

    client: ModelClient
    budget: ProviderCallBudget
    version: str

    def __post_init__(self) -> None:
        if not callable(getattr(self.client, "generate", None)):
            raise WorkflowError("client must implement generate")
        if not isinstance(self.budget, ProviderCallBudget):
            raise WorkflowError("budget must be a ProviderCallBudget value")
        _identifier(self.version, "version")

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response after reserving one provider request."""
        self.budget.acquire()
        return self.client.generate(request)


@dataclass(slots=True)
class BudgetedTypeSafeClient:
    """Apply a shared request budget before calling the TypeSafe adapter."""

    client: TypeSafeClient
    budget: ProviderCallBudget
    version: str

    def __post_init__(self) -> None:
        if not callable(getattr(self.client, "evaluate", None)):
            raise WorkflowError("client must implement evaluate")
        if not isinstance(self.budget, ProviderCallBudget):
            raise WorkflowError("budget must be a ProviderCallBudget value")
        _identifier(self.version, "version")

    def evaluate(self, request: TypeSafeRequest) -> TypeSafeResponse:
        """Evaluate a question after reserving one provider request."""
        self.budget.acquire()
        return self.client.evaluate(request)


@dataclass(slots=True)
class BudgetedDecisionClient:
    """Reserve one shared request before invoking a typed decision service."""

    client: DecisionClient
    budget: ProviderCallBudget
    version: str

    def __post_init__(self) -> None:
        if not callable(getattr(self.client, "evaluate", None)):
            raise WorkflowError("decision client must implement evaluate")
        if not isinstance(self.budget, ProviderCallBudget):
            raise WorkflowError("budget must be a ProviderCallBudget value")
        _identifier(self.version, "version")

    def evaluate(self, request: DecisionRequest) -> DecisionResponse:
        """Evaluate the request after acquiring its sole budget reservation."""
        self.budget.acquire()
        return self.client.evaluate(request)


@dataclass(slots=True)
class LiveProviderClients:
    """Create per-run live adapters while sharing pricing and call limits."""

    budget: ProviderCallBudget
    gemini_config: GeminiClientConfig | None = field(default=None, repr=False)
    typesafe_config: TypeSafeClientConfig | None = field(default=None, repr=False)
    llm_cost_model: LlmCostModel = field(default_factory=LlmCostModel)
    typesafe_cost_model: TypeSafeCostModel = field(default_factory=TypeSafeCostModel)
    model_client_override: Callable[[ExperimentInput], ModelClient] | None = field(
        default=None, repr=False,
    )
    typesafe_client_override: Callable[[ExperimentInput], TypeSafeClient] | None = field(
        default=None, repr=False,
    )

    canonical_decision_context: bool = field(default=False, kw_only=True)
    gemini_decision_config: GeminiDecisionConfig | None = field(
        default=None, repr=False, kw_only=True,
    )
    decision_cost_model: DecisionCostModel = field(
        default_factory=DecisionCostModel, kw_only=True,
    )
    decision_client_override: Callable[[ExperimentInput], DecisionClient] | None = field(
        default=None, repr=False, kw_only=True,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.budget, ProviderCallBudget):
            raise WorkflowError("budget must be a ProviderCallBudget value")
        if self.gemini_config is not None and not isinstance(
            self.gemini_config, GeminiClientConfig
        ):
            raise WorkflowError("gemini_config must be a GeminiClientConfig value")
        if self.typesafe_config is not None and not isinstance(
            self.typesafe_config, TypeSafeClientConfig
        ):
            raise WorkflowError("typesafe_config must be a TypeSafeClientConfig value")
        if not isinstance(self.llm_cost_model, LlmCostModel):
            raise WorkflowError("llm_cost_model must be an LlmCostModel value")
        if not isinstance(self.typesafe_cost_model, TypeSafeCostModel):
            raise WorkflowError("typesafe_cost_model must be a TypeSafeCostModel value")
        if self.gemini_decision_config is not None and not isinstance(
            self.gemini_decision_config, GeminiDecisionConfig
        ):
            raise WorkflowError("gemini_decision_config must be a GeminiDecisionConfig")
        if not isinstance(self.decision_cost_model, DecisionCostModel):
            raise WorkflowError("decision_cost_model must be a DecisionCostModel")
        for name in ("model_client_override", "typesafe_client_override", "decision_client_override"):
            value = getattr(self, name)
            if value is not None and not callable(value):
                raise WorkflowError(f"{name} must be callable")

    @property
    def llm_model_reference(self) -> ModelReference | None:
        """Return the configured Gemini model identity, if enabled."""
        if self.gemini_config is None:
            return None
        return ModelReference("google", self.gemini_config.model, self.gemini_config.model)

    @property
    def typesafe_model_reference(self) -> ModelReference | None:
        """Return the configured TypeSafe model identity, if enabled."""
        if self.typesafe_config is None:
            return None
        return ModelReference(
            "typesafe", self.typesafe_config.model, self.typesafe_config.model,
        )

    @property
    def gemini_decision_model_reference(self) -> ModelReference | None:
        """Return the requested Decision identity separately from generation."""
        if self.gemini_decision_config is None:
            return None
        model = self.gemini_decision_config.model
        return ModelReference("google", model, model)

    @property
    def decision_model_binding(self) -> dict[str, str] | None:
        """Return the requested Google Decisions treatment, without secrets."""
        if self.gemini_decision_config is None:
            return None
        return {
            "provider": "google", "service": "google_decisions",
            "model": self.gemini_decision_config.model,
            "api_revision": self.gemini_decision_config.api_version,
        }

    @property
    def settings(self) -> dict[str, Any]:
        """Return the non-secret provider controls pinned in each live run."""
        settings: dict[str, Any] = {
            "provider_call_budget": self.budget.maximum_calls,
            "llm_rate_card_usd_per_1k": _rate_settings(self.llm_cost_model),
            "typesafe_rate_card_usd_per_1k": _rate_settings(self.typesafe_cost_model),
        }
        if self.gemini_config is not None:
            settings["gemini"] = {
                "model": self.gemini_config.model,
                "max_output_tokens": self.gemini_config.max_output_tokens,
                "timeout_seconds": self.gemini_config.timeout_seconds,
            }
        if self.typesafe_config is not None:
            settings["typesafe"] = {
                "model": self.typesafe_config.model,
                "timeout_seconds": self.typesafe_config.timeout_seconds,
            }
        if self.gemini_decision_config is not None:
            settings["gemini_decision"] = {
                **self.decision_model_binding,
                "timeout_seconds": self.gemini_decision_config.timeout_seconds,
            }
            settings["gemini_decision_rate_card_usd_per_1k"] = _rate_settings(
                self.decision_cost_model,
            )
        if self.canonical_decision_context:
            settings["decision_context"] = "stable-evidence-v1"
        return settings

    def supports(self, arms: Iterable[ExperimentArm]) -> bool:
        """Check that every selected arm has its required provider configuration."""
        selected = tuple(arms)
        if any(not isinstance(arm, ExperimentArm) for arm in selected):
            raise WorkflowError("arms must contain ExperimentArm values")
        needs_llm = bool(LLM_ARMS.intersection(selected))
        needs_typesafe = bool(TYPESAFE_ARMS.intersection(selected))
        needs_decision = bool(GOOGLE_DECISION_ARMS.intersection(selected))
        return (
            (not needs_llm or self.gemini_config is not None
             or self.model_client_override is not None)
            and (not needs_typesafe or self.typesafe_config is not None
                 or self.typesafe_client_override is not None)
            and (not needs_decision or self.gemini_decision_config is not None
                 or self.decision_client_override is not None)
        )

    def model_for(self, experiment_input: ExperimentInput) -> BudgetedModelClient:
        """Create a Gemini client isolated to one experiment run."""
        if self.model_client_override is not None:
            client = self.model_client_override(experiment_input)
        elif self.gemini_config is not None:
            client = GeminiInteractionClient(self.gemini_config, UrllibJsonTransport())
        else:
            raise WorkflowError("Gemini is not configured for this live run")
        model = self.gemini_config.model if self.gemini_config is not None else "injected"
        return BudgetedModelClient(client, self.budget, f"gemini-interactions-{model}")

    def typesafe_for(self, experiment_input: ExperimentInput) -> BudgetedTypeSafeClient:
        """Create a TypeSafe client isolated to one experiment run."""
        if self.typesafe_client_override is not None:
            client = self.typesafe_client_override(experiment_input)
        elif self.typesafe_config is not None:
            client = TypeSafeSystemOneClient(self.typesafe_config, UrllibJsonTransport())
        else:
            raise WorkflowError("TypeSafe is not configured for this live run")
        model = self.typesafe_config.model if self.typesafe_config is not None else "injected"
        return BudgetedTypeSafeClient(client, self.budget, f"typesafe-systemone-{model}")


    def decision_for(self, experiment_input: ExperimentInput) -> BudgetedDecisionClient:
        """Create a Decisions client with the invocation's shared budget."""
        if self.decision_client_override is not None:
            client = self.decision_client_override(experiment_input)
        elif self.gemini_decision_config is not None:
            client = GeminiDecisionClient(self.gemini_decision_config, UrllibJsonTransport())
        else:
            raise WorkflowError("Google Decisions is not configured for this live run")
        return BudgetedDecisionClient(client, self.budget, "google-decisions-v1beta")


def create_live_provider_clients(
    arms: Iterable[ExperimentArm],
    maximum_provider_calls: int,
    environ: Mapping[str, str] | None = None,
) -> LiveProviderClients:
    """Read only the credentials required by the selected experiment arms."""
    selected = tuple(arms)
    if not selected or any(not isinstance(arm, ExperimentArm) for arm in selected):
        raise WorkflowError("arms must contain at least one ExperimentArm value")
    if len(set(selected)) != len(selected):
        raise WorkflowError("arms must not contain duplicates")
    values = os.environ if environ is None else environ
    gemini_config = (
        GeminiClientConfig.from_env(values) if LLM_ARMS.intersection(selected) else None
    )
    typesafe_config = (
        TypeSafeClientConfig.from_env(values) if TYPESAFE_ARMS.intersection(selected) else None
    )
    llm_cost_model = (
        LlmCostModel(
            _optional_rate(values, "GEMINI_INPUT_COST_PER_1K_USD"),
            _optional_rate(values, "GEMINI_OUTPUT_COST_PER_1K_USD"),
        ) if LLM_ARMS.intersection(selected) else LlmCostModel()
    )
    typesafe_cost_model = (
        TypeSafeCostModel(
            _optional_rate(values, "TYPESAFE_INPUT_COST_PER_1K_USD"),
            _optional_rate(values, "TYPESAFE_OUTPUT_COST_PER_1K_USD"),
        ) if TYPESAFE_ARMS.intersection(selected) else TypeSafeCostModel()
    )
    decision_config = (
        GeminiDecisionConfig.from_env(values) if GOOGLE_DECISION_ARMS.intersection(selected)
        else None
    )
    default_decision_input = (
        {"gemini-decision-eap": "0", "gemini-decision-1": "0.0001"}.get(decision_config.model)
        if decision_config is not None else None
    )
    decision_cost = (
        DecisionCostModel(
            _optional_rate(values, "GEMINI_DECISION_INPUT_COST_PER_1K_USD")
            if values.get("GEMINI_DECISION_INPUT_COST_PER_1K_USD", "").strip()
            else default_decision_input,
            _optional_rate(values, "GEMINI_DECISION_OUTPUT_COST_PER_1K_USD")
            if values.get("GEMINI_DECISION_OUTPUT_COST_PER_1K_USD", "").strip() else "0",
        ) if decision_config is not None else DecisionCostModel()
    )
    return LiveProviderClients(
        ProviderCallBudget(maximum_provider_calls),
        gemini_config,
        typesafe_config,
        llm_cost_model,
        typesafe_cost_model,
        gemini_decision_config=decision_config,
        decision_cost_model=decision_cost,
    )


def maximum_provider_calls(
    arms: Iterable[ExperimentArm], scenario_count: int, max_mcp_tool_calls: int,
) -> int:
    """Return a conservative provider-request limit for selected live runs."""
    selected = tuple(arms)
    if not selected or any(not isinstance(arm, ExperimentArm) for arm in selected):
        raise WorkflowError("arms must contain at least one ExperimentArm value")
    if len(set(selected)) != len(selected):
        raise WorkflowError("arms must not contain duplicates")
    for name, value in (
        ("scenario_count", scenario_count), ("max_mcp_tool_calls", max_mcp_tool_calls),
    ):
        if type(value) is not int or value < 0:
            raise WorkflowError(f"{name} must be a non-negative integer")
    per_scenario = 0
    for arm in selected:
        if arm is ExperimentArm.LLM_ONLY:
            per_scenario += min(
                max_mcp_tool_calls, DEFAULT_MAX_TOOL_ROUNDS,
            ) + 1
        elif arm is ExperimentArm.API_LLM:
            per_scenario += 1
        elif arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_GEMINI_DECISION}:
            per_scenario += 1
        elif arm in {ExperimentArm.API_LLM_TYPESAFE, ExperimentArm.API_LLM_GEMINI_DECISION}:
            per_scenario += 2
    return per_scenario * scenario_count


def _optional_rate(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name, "").strip()
    if not value:
        return None
    try:
        rate = Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as error:
        raise WorkflowError(f"{name} must be a finite non-negative decimal") from error
    if not rate.is_finite() or rate < 0:
        raise WorkflowError(f"{name} must be a finite non-negative decimal")
    return value


def _rate_settings(cost_model: LlmCostModel | TypeSafeCostModel | DecisionCostModel) -> dict[str, str | None]:
    return {
        "input": _decimal_text(cost_model.input_cost_per_1k_usd),
        "output": _decimal_text(cost_model.output_cost_per_1k_usd),
    }


def _decimal_text(value: Decimal | int | float | str | None) -> str | None:
    if value is None:
        return None
    text = format(Decimal(str(value)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty identifier")
