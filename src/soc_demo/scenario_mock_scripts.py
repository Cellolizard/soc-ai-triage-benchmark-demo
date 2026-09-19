"""Provide scripted model and TypeSafe clients for scenario experiments."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .decision_contracts import DecisionContract
from .errors import WorkflowError
from .experiment import ExperimentInput
from .lookup_catalog import mcp_tools
from .models import ModelUsage
from .phishing_decision import phishing_decision_contract
from .scenario_mock_model import ScenarioMockModelClient
from .scenario_mock_typesafe import ScenarioMockTypeSafeClient
from .typesafe import TypeSafeUsage


@dataclass(frozen=True, slots=True)
class ScenarioMockScripts(Mapping[str, Mapping[str, Any]]):
    """Hold case-specific mock decisions independently of scenario ground truth."""

    version: str
    cases: Mapping[str, Mapping[str, Any]]
    decision_contract: DecisionContract | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version.strip():
            raise WorkflowError("mock script version must be a non-empty string")
        if not isinstance(self.cases, Mapping) or not self.cases:
            raise WorkflowError("mock scripts must define cases")
        contract = self.decision_contract or phishing_decision_contract()
        if not isinstance(contract, DecisionContract):
            raise WorkflowError("decision_contract must be a DecisionContract value")
        copied = deepcopy(dict(self.cases))
        questions = {item.question_id: item for item in contract.questions}
        tools = {item.name for item in mcp_tools()}
        for case_id, script in tuple(copied.items()):
            if not isinstance(case_id, str) or not case_id.strip():
                raise WorkflowError("mock script case IDs must be non-empty strings")
            if not isinstance(script, Mapping):
                raise WorkflowError(f"mock script {case_id} has invalid fields")
            if set(script) == {"tools", "llm_only", "api", "hybrid"}:
                script = _normalize_legacy_script(script, questions)
                copied[case_id] = script
            if set(script) != {"tools", "llm_only", "routed"}:
                raise WorkflowError(f"mock script {case_id} has invalid fields")
            calls = script["tools"]
            if not isinstance(calls, list) or not calls:
                raise WorkflowError(f"mock script {case_id} requires MCP calls")
            for call in calls:
                if (not isinstance(call, Mapping) or set(call) != {"name", "target"}
                        or call["name"] not in tools
                        or not isinstance(call["target"], str)
                        or not call["target"].strip()):
                    raise WorkflowError(f"mock script {case_id} has an invalid MCP call")
            if len({(call["name"], call["target"]) for call in calls}) != len(calls):
                raise WorkflowError(f"mock script {case_id} repeats an MCP call")
            for arm in ("llm_only",):
                findings = script[arm]
                if not isinstance(findings, Mapping) or set(findings) - set(questions):
                    raise WorkflowError(f"mock script {case_id} has invalid {arm} findings")
                for question_id, finding in findings.items():
                    if not isinstance(finding, Mapping) or set(finding) - {
                        "value", "entities", "events", "lookups",
                    }:
                        raise WorkflowError(f"mock script {case_id} has an invalid finding")
                    if finding.get("value") not in questions[question_id].choices:
                        raise WorkflowError(f"mock script {case_id} has an invalid answer")
                    events = finding.get("events", [])
                    entities = finding.get("entities", [])
                    lookups = finding.get("lookups", [])
                    if (not isinstance(events, list) or any(
                        not isinstance(item, str) or not item.strip() for item in events
                    ) or not isinstance(entities, list) or any(
                        not isinstance(item, str) or not item.strip() for item in entities
                    ) or not isinstance(lookups, list) or any(
                        not isinstance(item, Mapping) or set(item) != {"name", "target"}
                        or item["name"] not in tools or not isinstance(item["target"], str)
                        or not item["target"].strip() for item in lookups
                    )):
                        raise WorkflowError(f"mock script {case_id} has invalid citations")
                    if arm == "llm_only" and any(item not in calls for item in lookups):
                        raise WorkflowError(f"mock script {case_id} cites an uncalled MCP tool")
            routed = script["routed"]
            if not isinstance(routed, Mapping) or set(routed) != {"llm", "typesafe"}:
                raise WorkflowError(f"mock script {case_id} has invalid routed findings")
            for executor, findings in routed.items():
                if not isinstance(findings, Mapping) or set(findings) - set(questions):
                    raise WorkflowError(
                        f"mock script {case_id} has invalid routed {executor} findings"
                    )
                for question_id, finding in findings.items():
                    allowed_fields = (
                        {"value", "entities", "events", "lookups"}
                        if executor == "llm" else {"value"}
                    )
                    if (
                        not isinstance(finding, Mapping)
                        or "value" not in finding
                        or set(finding) - allowed_fields
                        or finding["value"] not in questions[question_id].choices
                    ):
                        raise WorkflowError(
                            f"mock script {case_id} has an invalid routed answer"
                        )
                    if executor == "llm":
                        events = finding.get("events", [])
                        entities = finding.get("entities", [])
                        lookups = finding.get("lookups", [])
                        if (
                            not isinstance(events, list)
                            or any(not isinstance(item, str) or not item.strip() for item in events)
                            or not isinstance(entities, list)
                            or any(
                                not isinstance(item, str) or not item.strip()
                                for item in entities
                            )
                            or not isinstance(lookups, list)
                            or any(
                                not isinstance(item, Mapping)
                                or set(item) != {"name", "target"}
                                or item["name"] not in tools
                                or not isinstance(item["target"], str)
                                or not item["target"].strip()
                                for item in lookups
                            )
                        ):
                            raise WorkflowError(
                                f"mock script {case_id} has invalid routed citations"
                            )
        object.__setattr__(self, "cases", copied)
        object.__setattr__(self, "decision_contract", contract)

    def __getitem__(self, key: str) -> Mapping[str, Any]:
        return deepcopy(self.cases[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self.cases)

    def __len__(self) -> int:
        return len(self.cases)


def _normalize_legacy_script(script, questions):
    """Translate former provider-specific fixtures to task-routed findings."""
    legacy = script["hybrid"]
    llm_findings = legacy["llm"]
    typesafe_findings = legacy["typesafe"]
    routed = {"llm": {}, "typesafe": {}}
    for question_id, question in questions.items():
        llm_finding = (
            llm_findings.get(question_id)
            or typesafe_findings.get(question_id)
            or script["llm_only"].get(question_id)
            or script["api"].get(question_id)
            or {"value": question.uncertain_value}
        )
        typesafe_finding = (
            typesafe_findings.get(question_id)
            or llm_findings.get(question_id)
            or script["llm_only"].get(question_id)
            or script["api"].get(question_id)
            or {"value": question.uncertain_value}
        )
        routed["llm"][question_id] = deepcopy(llm_finding)
        routed["typesafe"][question_id] = {"value": typesafe_finding["value"]}
    return {
        "tools": deepcopy(script["tools"]),
        "llm_only": deepcopy(script["llm_only"]),
        "routed": routed,
    }


def load_scenario_mock_scripts(
    path: str | Path,
    *,
    decision_contract: DecisionContract | None = None,
) -> ScenarioMockScripts:
    """Read versioned mock inputs for scenarios in one family."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load scenario mock scripts") from error
    if not isinstance(payload, Mapping) or set(payload) != {"version", "cases"}:
        raise WorkflowError("mock script file must contain version and cases")
    return ScenarioMockScripts(payload["version"], payload["cases"], decision_contract)


@dataclass(frozen=True, slots=True)
class ScenarioMockClientFactory:
    """Create per-run mock providers from explicit case scripts and usage controls."""

    scripts: ScenarioMockScripts
    model_latency_ms: int
    typesafe_latency_ms: int
    model_usage: ModelUsage
    typesafe_usage: TypeSafeUsage

    def __post_init__(self) -> None:
        if not isinstance(self.scripts, ScenarioMockScripts):
            raise WorkflowError("scripts must be ScenarioMockScripts")
        for name in ("model_latency_ms", "typesafe_latency_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise WorkflowError(f"{name} must be a non-negative integer")
        if not isinstance(self.model_usage, ModelUsage):
            raise WorkflowError("model_usage must be ModelUsage")
        if not isinstance(self.typesafe_usage, TypeSafeUsage):
            raise WorkflowError("typesafe_usage must be TypeSafeUsage")

    def model_for(self, experiment_input: ExperimentInput) -> ScenarioMockModelClient:
        """Bind a model script to the case and arm, excluding expert labels."""
        scenario = experiment_input.scenario
        return ScenarioMockModelClient(
            self.scripts[scenario.scenario_id], scenario.case,
            experiment_input.spec.configuration.arm,
            self.scripts.version, self.model_latency_ms, self.model_usage,
            decision_contract=self.scripts.decision_contract,
        )

    def typesafe_for(self, experiment_input: ExperimentInput) -> ScenarioMockTypeSafeClient:
        """Bind TypeSafe answers to the case and configured placement."""
        scenario = experiment_input.scenario
        return ScenarioMockTypeSafeClient(
            self.scripts[scenario.scenario_id], scenario.case,
            experiment_input.spec.configuration.arm,
            self.scripts.version, self.typesafe_latency_ms, self.typesafe_usage,
        )
