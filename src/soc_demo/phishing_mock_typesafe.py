"""Replay authored phishing TypeSafe choices for primary and routed tasks."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .domain import Case, ExperimentArm
from .llm_decision import timestamp_at
from .lookup_catalog import mcp_tools
from .phishing_decision import phishing_decision_contract
from .typesafe import (
    ChoiceAnswer, TypeSafeError, TypeSafeRequest, TypeSafeResponse, TypeSafeUsage,
)


@dataclass(slots=True)
class PhishingMockTypeSafeClient:
    """Replay authored TypeSafe choices against the requested contract."""

    script: Mapping[str, Any]
    case: Case
    arm: ExperimentArm
    version: str
    latency_ms: int
    usage: TypeSafeUsage
    calls: list[TypeSafeRequest] = field(default_factory=list, init=False)

    def evaluate(self, request: TypeSafeRequest) -> TypeSafeResponse:
        """Return the choices assigned to this TypeSafe task."""
        if not isinstance(request, TypeSafeRequest):
            raise TypeSafeError("request must be TypeSafeRequest")
        if not isinstance(request.state, Mapping) or (
            request.state.get("case", {}).get("case_id") != self.case.case_id
        ):
            raise TypeSafeError("mock TypeSafe request does not match its case")
        self.calls.append(deepcopy(request))
        if self.arm is ExperimentArm.API_TYPESAFE:
            if request.call_id != "typesafe-primary-decision":
                raise TypeSafeError("mock primary decision requires its expected call")
            enrichment = request.state.get("enrichment")
            if not isinstance(enrichment, Mapping):
                raise TypeSafeError("mock primary decision requires enrichment")
            available = tuple(enrichment.values())
            visible_events = {
                item.get("event_id") for item in request.state["case"].get("events", ())
                if isinstance(item, Mapping)
            }
            definitions = {item.name: item for item in mcp_tools()}
            answers = {}
            for question in phishing_decision_contract().questions:
                finding = self.script["api"].get(question.question_id, {})
                if any(event_id not in visible_events
                       for event_id in finding.get("events", ())):
                    raise TypeSafeError("mock primary decision cites an unavailable event")
                for lookup in finding.get("lookups", ()):
                    definition = definitions[lookup["name"]]
                    matches = tuple(item for item in available if (
                        item.get("provider"), item.get("operation"), item.get("target")
                    ) == (definition.provider, definition.operation, lookup["target"]))
                    if len(matches) != 1:
                        raise TypeSafeError("mock primary decision requires one delivered lookup")
                    if (
                        finding.get("value") != question.uncertain_value
                        and (matches[0].get("evidence_status") != "available"
                             or matches[0].get("response") is None)
                    ):
                        raise TypeSafeError("mock primary decision requires an available lookup")
                choice = finding.get("value", question.uncertain_value)
                answers[question.question_id] = ChoiceAnswer(
                    choice, {key: float(key == choice) for key in question.choices}, 1,
                )
        elif self.arm is ExperimentArm.API_LLM_TYPESAFE:
            if request.call_id != "routed-typesafe-assessment":
                raise TypeSafeError("mock TypeSafe assessment requires its routed call ID")
            findings = self.script["hybrid"]["typesafe"]
            answers = {}
            for question_id, question in request.questions.items():
                finding = findings.get(question_id, {})
                choice = finding.get("value", next(iter(question.criteria)))
                if choice not in question.criteria:
                    raise TypeSafeError("mock TypeSafe answer is outside the assigned choices")
                answers[question_id] = ChoiceAnswer(
                    choice,
                    {key: float(key == choice) for key in question.criteria},
                    1,
                )
        else:
            raise TypeSafeError("mock TypeSafe client requires a TypeSafe arm")
        if set(answers) != set(request.questions):
            raise TypeSafeError("mock TypeSafe answers do not match requested questions")
        return TypeSafeResponse(
            request.call_id, f"mock-{self.case.case_id}-{request.call_id}",
            request.model, answers, self.usage,
            timestamp_at(request.requested_at, self.latency_ms),
            simulated_latency_ms=self.latency_ms,
        )
