"""Assign shared decision questions to primary and comparison executors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .decision_contracts import DecisionContract
from .errors import WorkflowError


class TaskRoutingError(WorkflowError):
    """Raised when a task routing plan is invalid."""


class DecisionExecutor(str, Enum):
    """Identify an executor that can assess a decision question."""

    API_AUTOMATION = "api_automation"
    LLM = "llm"
    TYPESAFE = "typesafe"


@dataclass(frozen=True, slots=True)
class DecisionTaskRoute:
    """Declare the authoritative executor and any comparison executors."""

    question_id: str
    primary_executor: DecisionExecutor
    comparison_executors: tuple[DecisionExecutor, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.question_id, str) or not self.question_id.strip():
            raise TaskRoutingError("question_id must be a non-empty string")
        if not isinstance(self.primary_executor, DecisionExecutor):
            raise TaskRoutingError("primary_executor must be a DecisionExecutor value")
        try:
            comparisons = tuple(self.comparison_executors)
        except TypeError as error:
            raise TaskRoutingError("comparison_executors must be iterable") from error
        if any(not isinstance(item, DecisionExecutor) for item in comparisons):
            raise TaskRoutingError("comparison_executors must contain executor values")
        if self.primary_executor in comparisons:
            raise TaskRoutingError("primary executor must not be repeated as a comparison")
        if len(comparisons) != len(set(comparisons)):
            raise TaskRoutingError("comparison executors must be unique")
        object.__setattr__(self, "comparison_executors", comparisons)


@dataclass(frozen=True, slots=True)
class TaskRoutingPlan:
    """Define question assignments independently of scenario and SOP content."""

    version: str
    routes: tuple[DecisionTaskRoute, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise TaskRoutingError("version must be a non-empty string")
        try:
            routes = tuple(self.routes)
        except TypeError as error:
            raise TaskRoutingError("routes must be iterable") from error
        if not routes or any(not isinstance(item, DecisionTaskRoute) for item in routes):
            raise TaskRoutingError("routes must contain DecisionTaskRoute values")
        question_ids = tuple(route.question_id for route in routes)
        if len(question_ids) != len(set(question_ids)):
            raise TaskRoutingError("question IDs must be unique")
        object.__setattr__(self, "routes", routes)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TaskRoutingPlan:
        """Parse a versioned route plan from profile data."""
        if not isinstance(value, Mapping) or set(value) != {"version", "routes"}:
            raise TaskRoutingError("routing plan must contain version and routes")
        if not isinstance(value["routes"], Sequence) or isinstance(
            value["routes"], (str, bytes)
        ):
            raise TaskRoutingError("routes must be a sequence")
        routes = []
        for item in value["routes"]:
            if not isinstance(item, Mapping) or set(item) != {
                "question_id", "primary_executor", "comparison_executors",
            }:
                raise TaskRoutingError("each route must define question and executor fields")
            comparisons = item["comparison_executors"]
            if not isinstance(comparisons, Sequence) or isinstance(comparisons, (str, bytes)):
                raise TaskRoutingError("comparison_executors must be a sequence")
            try:
                routes.append(DecisionTaskRoute(
                    item["question_id"],
                    DecisionExecutor(item["primary_executor"]),
                    tuple(DecisionExecutor(executor) for executor in comparisons),
                ))
            except (TypeError, ValueError) as error:
                raise TaskRoutingError("route contains an unsupported executor") from error
        return cls(value["version"], tuple(routes))

    def validate_contract(self, contract: DecisionContract) -> None:
        """Require one primary assignment for every question in the contract."""
        if not isinstance(contract, DecisionContract):
            raise TaskRoutingError("contract must be a DecisionContract value")
        expected = {question.question_id for question in contract.questions}
        actual = {route.question_id for route in self.routes}
        if actual != expected:
            raise TaskRoutingError(
                "routing plan must assign each contract question exactly once"
            )

    def question_ids_for(
        self,
        executor: DecisionExecutor,
        *,
        include_comparisons: bool = False,
    ) -> tuple[str, ...]:
        """Return questions assigned to an executor, in plan order."""
        if not isinstance(executor, DecisionExecutor):
            raise TaskRoutingError("executor must be a DecisionExecutor value")
        return tuple(
            route.question_id for route in self.routes
            if route.primary_executor is executor
            or (include_comparisons and executor in route.comparison_executors)
        )

    def as_input(self) -> dict[str, Any]:
        """Return a serializable route description for run configuration."""
        return {
            "version": self.version,
            "routes": [
                {
                    "question_id": route.question_id,
                    "primary_executor": route.primary_executor.value,
                    "comparison_executors": [item.value for item in route.comparison_executors],
                }
                for route in self.routes
            ],
        }
