"""Replay authored model decisions against released case evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .decision_contracts import DecisionContract
from .default_enrichment import DefaultEnrichmentPlanner
from .domain import Case, ExperimentArm
from .llm_decision import timestamp_at
from .lookup_catalog import mcp_tools
from .models import (
    ModelError, ModelRequest, ModelResponse, ModelResponseStatus, ModelUsage,
    NormalizedJsonOutput, ToolCall,
)
from .phishing_decision import phishing_decision_contract


@dataclass(slots=True)
class ScenarioMockModelClient:
    """Replay authored decisions and case-observable MCP selections."""

    script: Mapping[str, Any]
    case: Case
    arm: ExperimentArm
    version: str
    latency_ms: int
    usage: ModelUsage
    decision_contract: DecisionContract = field(
        default_factory=phishing_decision_contract, repr=False,
    )
    calls: list[ModelRequest] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.arm not in {
            ExperimentArm.LLM_ONLY, ExperimentArm.API_LLM, ExperimentArm.API_LLM_TYPESAFE,
        }:
            raise ModelError("mock model requires an LLM arm")
        if not isinstance(self.case, Case):
            raise ModelError("mock model requires a Case")
        if not isinstance(self.decision_contract, DecisionContract):
            raise ModelError("mock model requires a DecisionContract")
        observable = {item.normalized_value for item in self.case.entities}
        observable.update(item.target for item in DefaultEnrichmentPlanner().plan(self.case))
        for event in self.case.events:
            observable.update(_strings(event.payload))
        for call in self.script["tools"]:
            if call["target"] not in observable:
                raise ModelError("mock MCP target is not observable in the case")

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Return scripted tool calls or a decision citing released evidence."""
        if not isinstance(request, ModelRequest):
            raise ModelError("request must be ModelRequest")
        if not isinstance(request.input, Mapping):
            raise ModelError("mock model request requires a case object")
        visible_case = request.input.get("case")
        if (
            not isinstance(visible_case, Mapping)
            or visible_case.get("case_id") != self.case.case_id
        ):
            raise ModelError("mock model request does not match its case")
        self.calls.append(deepcopy(request))
        received_at = timestamp_at(request.requested_at, self.latency_ms)
        response_id = f"mock-{self.case.case_id}-{request.call_id}"
        if self.arm is ExperimentArm.LLM_ONLY and request.call_id == "llm-decision":
            available = {item.name for item in request.tools}
            if any(call["name"] not in available for call in self.script["tools"]):
                raise ModelError("mock MCP call is not declared in the request")
            visible_targets = _visible_targets(visible_case)
            if any(call["target"] not in visible_targets for call in self.script["tools"]):
                raise ModelError("mock MCP target is not visible in this model turn")
            return ModelResponse(
                request.call_id, response_id, request.provider, request.model,
                ModelResponseStatus.REQUIRES_ACTION, None, None,
                tuple(ToolCall(f"mock-tool-{index}", call["name"],
                               {"target": call["target"]})
                      for index, call in enumerate(self.script["tools"])),
                self.usage, received_at, simulated_latency_ms=self.latency_ms,
            )
        if self.arm is ExperimentArm.LLM_ONLY:
            if request.call_id != "llm-decision-round-1":
                raise ModelError("mock LLM-only decision requires the second turn")
            delivered = request.input.get("tool_results", ())
            if len(delivered) != len(self.script["tools"]):
                raise ModelError("mock decision requires every selected MCP result")
            findings = self.script["llm_only"]
            evidence = tuple(item["output"] for item in delivered)
        else:
            if request.call_id != "routed-llm-assessment" or request.tools:
                raise ModelError("routed LLM assessment requires its assigned questions")
            findings = self.script["routed"]["llm"]
            enrichment = request.input.get("enrichment")
            if not isinstance(enrichment, Mapping):
                raise ModelError("routed LLM assessment requires shared enrichment")
            evidence = tuple(enrichment.values())
        judgments = []
        contract = self.decision_contract
        contract_input = request.input.get("decision_contract")
        if isinstance(contract_input, Mapping):
            questions = contract_input.get("questions")
            if not isinstance(questions, list) or not questions:
                raise ModelError("mock model request requires assigned contract questions")
            question_ids = tuple(
                item.get("question_id") for item in questions if isinstance(item, Mapping)
            )
            if len(question_ids) != len(questions):
                raise ModelError("mock model request has invalid contract questions")
            contract = contract.select_questions(question_ids)
        known_events = {
            item.get("event_id") for item in visible_case.get("events", ())
            if isinstance(item, Mapping)
        }
        known_entities = {
            item.get("entity_id") for item in visible_case.get("entities", ())
            if isinstance(item, Mapping)
        }
        definitions = {item.name: item for item in mcp_tools()}
        for question in contract.questions:
            finding = findings.get(question.question_id, {})
            refs = [{"source_type": "event", "reference_id": event_id}
                    for event_id in finding.get("events", ())]
            if any(ref["reference_id"] not in known_events for ref in refs):
                raise ModelError("mock finding cites an event outside the case")
            entity_refs = [
                {"source_type": "entity", "reference_id": entity_id}
                for entity_id in finding.get("entities", ())
            ]
            if any(ref["reference_id"] not in known_entities for ref in entity_refs):
                raise ModelError("mock finding cites an entity outside the case")
            refs.extend(entity_refs)
            for lookup in finding.get("lookups", ()):
                definition = definitions[lookup["name"]]
                matches = tuple(item for item in evidence if (
                    item.get("provider"), item.get("operation"), item.get("target")
                ) == (definition.provider, definition.operation, lookup["target"]))
                if len(matches) != 1:
                    raise ModelError("mock finding requires one delivered lookup result")
                if (
                    finding.get("value") != question.uncertain_value
                    and (matches[0].get("evidence_status") != "available"
                         or matches[0].get("response") is None)
                ):
                    raise ModelError("mock finding requires an available lookup result")
                refs.append({"source_type": "enrichment",
                             "reference_id": matches[0]["attempt_id"]})
            judgments.append({
                "question_id": question.question_id,
                "value": finding.get("value", question.uncertain_value),
                "evidence_refs": refs,
            })
        unresolved = any(
            item["value"] in {
                question.uncertain_value, "suspected",
            }
            for item, question in zip(judgments, contract.questions, strict=True)
        )
        output = {
            "judgments": judgments, "evidence_refs": [], "action_proposals": [],
            "reviews": [], "abstained": unresolved, "escalated": unresolved,
        }
        output_text = json.dumps(output, sort_keys=True)
        return ModelResponse(
            request.call_id, response_id, request.provider, request.model,
            ModelResponseStatus.COMPLETED, output_text,
            NormalizedJsonOutput(output, output_text), (), self.usage,
            received_at, simulated_latency_ms=self.latency_ms,
        )


def _strings(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, Mapping):
        return {item for nested in value.values() for item in _strings(nested)}
    if isinstance(value, (tuple, list)):
        return {item for nested in value for item in _strings(nested)}
    return set()


def _visible_targets(case: Mapping[str, Any]) -> set[str]:
    targets = set()
    for entity in case.get("entities", ()):
        if not isinstance(entity, Mapping):
            continue
        value = entity.get("normalized_value")
        if not isinstance(value, str):
            continue
        targets.add(value)
        if entity.get("entity_type") == "email_address" and "@" in value:
            targets.add(value.rpartition("@")[2])
        elif entity.get("entity_type") == "url":
            try:
                hostname = urlsplit(value).hostname
            except ValueError:
                hostname = None
            if hostname:
                targets.add(hostname)
    for event in case.get("events", ()):
        if isinstance(event, Mapping):
            targets.update(_strings(event.get("payload", {})))
    return targets
