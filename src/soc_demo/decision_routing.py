"""Assign shared decision questions to primary and comparison executors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .decision_contracts import DecisionContract
from .domain import DecisionRecord, Judgment
from .errors import WorkflowError


class TaskRoutingError(WorkflowError):
    """Raised when a task routing plan is invalid."""


class DecisionExecutor(str, Enum):
    """Identify an executor that can assess a decision question."""

    API_AUTOMATION = "api_automation"
    LLM = "llm"
    TYPESAFE = "typesafe"
    DECISION_MODEL = "decision_model"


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

    def validate_executor_coverage(
        self, executors: Sequence[DecisionExecutor],
    ) -> None:
        """Require route assignments to match the configured executors exactly."""
        if not isinstance(executors, Sequence) or isinstance(executors, (str, bytes)):
            raise TaskRoutingError("executors must be a sequence of executor values")
        if not executors or any(not isinstance(item, DecisionExecutor) for item in executors):
            raise TaskRoutingError("executors must contain DecisionExecutor values")
        if len(executors) != len(set(executors)):
            raise TaskRoutingError("executors must be unique")
        for executor in executors:
            if not self.question_ids_for(executor, include_comparisons=True):
                raise TaskRoutingError(
                    f"routed hybrid requires at least one question assigned to {executor.value}"
                )
        assigned = {
            executor for route in self.routes
            for executor in (route.primary_executor, *route.comparison_executors)
        }
        if assigned != set(executors):
            raise TaskRoutingError(
                "routing plan must use exactly the configured decision executors"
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


def merge_routed_judgments(
    contract: DecisionContract,
    plan: TaskRoutingPlan,
    outputs: Mapping[DecisionExecutor, tuple[Judgment, ...]],
    *,
    decision_id: str,
    created_at: str,
) -> DecisionRecord:
    """Build one complete decision from primary and comparison task outputs."""
    if not isinstance(contract, DecisionContract):
        raise TaskRoutingError("contract must be a DecisionContract value")
    if not isinstance(plan, TaskRoutingPlan):
        raise TaskRoutingError("plan must be a TaskRoutingPlan value")
    plan.validate_contract(contract)
    if not isinstance(outputs, Mapping) or any(
        not isinstance(executor, DecisionExecutor) for executor in outputs
    ):
        raise TaskRoutingError("outputs must map decision executors to judgments")

    question_by_id = {question.question_id: question for question in contract.questions}
    judgments_by_executor: dict[DecisionExecutor, dict[str, Judgment]] = {}
    for executor in DecisionExecutor:
        expected = set(plan.question_ids_for(executor, include_comparisons=True))
        try:
            judgments = tuple(outputs.get(executor, ()))
        except TypeError as error:
            raise TaskRoutingError("executor outputs must be iterable") from error
        if any(not isinstance(item, Judgment) for item in judgments):
            raise TaskRoutingError("executor outputs must contain Judgment values")
        question_ids = tuple(item.question_id for item in judgments)
        if len(question_ids) != len(set(question_ids)) or set(question_ids) != expected:
            raise TaskRoutingError("executor must answer exactly its assigned questions")
        for judgment in judgments:
            question = question_by_id[judgment.question_id]
            if judgment.value not in question.choices:
                raise TaskRoutingError("executor answer is not permitted by the shared contract")
        judgments_by_executor[executor] = {
            item.question_id: item for item in judgments
        }

    primary_judgments = tuple(
        judgments_by_executor[route.primary_executor][route.question_id]
        for route in plan.routes
    )
    selected_by_id = {item.question_id: item for item in primary_judgments}
    judgments = tuple(selected_by_id[question.question_id] for question in contract.questions)
    unresolved = any(
        item.value in {question_by_id[item.question_id].uncertain_value, "suspected"}
        or any(finding.value == "unknown" for finding in item.event_findings)
        for item in judgments
    )
    evidence_refs = tuple(dict.fromkeys(
        reference for judgment in judgments for reference in judgment.evidence_refs
    ))
    return DecisionRecord(
        decision_id=decision_id,
        component=f"task-router:{plan.version}",
        created_at=created_at,
        judgments=judgments,
        evidence_refs=evidence_refs,
        abstained=unresolved,
        escalated=unresolved,
    )
