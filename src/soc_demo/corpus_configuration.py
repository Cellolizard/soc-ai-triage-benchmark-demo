"""Prepare reproducible corpus inputs and scripted analyst responses."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from .api_contracts import WorkflowSpec
from .decision_contracts import DecisionContract
from .domain import (
    AnalystTier,
    ArtifactRef,
    CacheMode,
    EnrichmentAttempt,
    ExperimentArm,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    to_dict,
)
from .errors import WorkflowError
from .experiment import (
    AnalystCostModel,
    ExperimentInput,
    ExperimentSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
)
from .scenario_corpus import ScenarioCorpusEntry
from .scenario_replay import derive_trial_seed


_SETTINGS_KEY = "corpus_execution"


@dataclass(frozen=True, slots=True, kw_only=True)
class CorpusRunFactory:
    """Pin offline execution controls for one arm and scenario trial.

    The configuration seed is the master seed. Trial seeds depend on the scenario
    reference and trial index, not the arm or selection order. Analyst scripts and
    warm-cache seeds are keyed by scenario ID. Missing review responses fail;
    approval is never inferred from a scenario's ground truth.
    """

    run_group: str
    configuration: RunConfiguration
    configuration_version: str
    trial_index: int
    workflow_version: str
    policy_version: str
    analyst_cost_model: AnalystCostModel
    review_timing: tuple[ReviewStep, ...]
    analyst_version: str
    analyst_responses: Mapping[str, Mapping[str, ScriptedResolution]]
    policy_latency_ms: int
    cache_latency_ms: int
    cache_seeds: Mapping[str, tuple[EnrichmentAttempt, ...]] = field(default_factory=dict)
    decision_contract: DecisionContract | None = None

    def __post_init__(self) -> None:
        for name in (
            "run_group", "configuration_version", "workflow_version",
            "policy_version", "analyst_version",
        ):
            _identifier(getattr(self, name), name)
        for name in ("trial_index", "policy_latency_ms", "cache_latency_ms"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise WorkflowError(f"{name} must be a non-negative integer")
        if not isinstance(self.configuration, RunConfiguration):
            raise WorkflowError("configuration must be a RunConfiguration value")
        if not isinstance(self.configuration.arm, ExperimentArm):
            raise WorkflowError("arm must be an ExperimentArm value")
        if (
            not isinstance(self.configuration.mode, RunMode)
            or self.configuration.mode not in {RunMode.MOCK, RunMode.REPLAY, RunMode.LIVE}
        ):
            raise WorkflowError("corpus configuration requires a supported RunMode")
        if not isinstance(self.configuration.cache_mode, CacheMode):
            raise WorkflowError("cache_mode must be a CacheMode value")
        if _SETTINGS_KEY in self.configuration.settings:
            raise WorkflowError(f"settings must not contain the reserved key {_SETTINGS_KEY}")
        if not isinstance(self.analyst_cost_model, AnalystCostModel):
            raise WorkflowError("analyst_cost_model must be an AnalystCostModel value")
        if self.decision_contract is not None:
            if not isinstance(self.decision_contract, DecisionContract):
                raise WorkflowError("decision_contract must be a DecisionContract value")
            object.__setattr__(self, "decision_contract", deepcopy(self.decision_contract))
        try:
            timings = tuple(self.review_timing)
        except TypeError as error:
            raise WorkflowError("review_timing must be iterable") from error
        if (
            len(timings) != len(AnalystTier)
            or any(not isinstance(step, ReviewStep) for step in timings)
            or {step.tier for step in timings} != set(AnalystTier)
        ):
            raise WorkflowError("review_timing must define every analyst tier exactly once")
        if not isinstance(self.analyst_responses, Mapping):
            raise WorkflowError("analyst_responses must be a mapping keyed by scenario ID")
        responses = {}
        for scenario_id, script in self.analyst_responses.items():
            _identifier(scenario_id, "analyst scenario ID")
            if not isinstance(script, Mapping):
                raise WorkflowError("each analyst script must be a mapping")
            responses[scenario_id] = ScriptedAnalyst(script, self.analyst_version).responses
        if not isinstance(self.cache_seeds, Mapping):
            raise WorkflowError("cache_seeds must be a mapping keyed by scenario ID")
        seeds = {}
        for scenario_id, attempts in self.cache_seeds.items():
            _identifier(scenario_id, "cache scenario ID")
            try:
                attempts = tuple(attempts)
            except TypeError as error:
                raise WorkflowError("cache seeds must be iterable") from error
            if not attempts or any(not isinstance(item, EnrichmentAttempt) for item in attempts):
                raise WorkflowError("cache seeds must contain EnrichmentAttempt values")
            seeds[scenario_id] = attempts
        if self.configuration.cache_mode is CacheMode.COLD and seeds:
            raise WorkflowError("COLD cache mode must not include cache seeds")
        object.__setattr__(self, "configuration", deepcopy(self.configuration))
        object.__setattr__(self, "analyst_cost_model", replace(
            self.analyst_cost_model,
            rates=tuple(sorted(self.analyst_cost_model.rates, key=lambda rate: rate.tier.value)),
        ))
        object.__setattr__(
            self, "review_timing", tuple(sorted(timings, key=lambda step: step.tier.value))
        )
        object.__setattr__(self, "analyst_responses", deepcopy(responses))
        object.__setattr__(self, "cache_seeds", deepcopy(seeds))
        _fingerprint(self.configuration.settings)

    def __call__(self, entry: ScenarioCorpusEntry) -> ExperimentInput:
        """Build an isolated input with a content-derived run ID."""
        if not isinstance(entry, ScenarioCorpusEntry):
            raise WorkflowError("entry must be a ScenarioCorpusEntry value")
        scenario_id = entry.scenario.scenario_id
        if scenario_id not in self.analyst_responses:
            raise WorkflowError(f"no analyst script exists for {scenario_id}")
        cache_seed = deepcopy(self.cache_seeds.get(scenario_id, ()))
        if self.configuration.cache_mode is CacheMode.WARM and not cache_seed:
            raise WorkflowError(f"no warm-cache seed exists for {scenario_id}")
        configuration = replace(
            self.configuration,
            seed=derive_trial_seed(entry.scenario_ref, self.configuration.seed, self.trial_index),
            settings={
                **deepcopy(self.configuration.settings),
                _SETTINGS_KEY: {
                    "schema_version": 1,
                    "master_seed": self.configuration.seed,
                    "analyst_version": self.analyst_version,
                    "analyst_responses": {
                        key: {
                            request_id: to_dict(response) for request_id, response in script.items()
                        }
                        for key, script in self.analyst_responses.items()
                    },
                },
            },
        )
        controls = {
            "configuration": to_dict(configuration),
            "workflow_version": self.workflow_version,
            "policy_version": self.policy_version,
            "cache_latency_ms": self.cache_latency_ms,
            "cache_seed": [to_dict(attempt) for attempt in cache_seed],
            "review_timing": [to_dict(step) for step in self.review_timing],
            "analyst_cost_model": {
                "version": self.analyst_cost_model.version,
                "rates": [
                    {
                        "tier": rate.tier.value,
                        "annual_loaded_cost_usd": str(rate.annual_loaded_cost_usd),
                        "annual_workable_hours": str(rate.annual_workable_hours),
                    }
                    for rate in self.analyst_cost_model.rates
                ],
            },
        }
        if configuration.arm is ExperimentArm.API_ONLY:
            controls["policy_latency_ms"] = self.policy_latency_ms
        if self.decision_contract is not None:
            controls["decision_contract"] = self.decision_contract.as_input()
        configuration_ref = ArtifactRef(
            configuration.configuration_id, self.configuration_version, _fingerprint(controls)
        )
        identity = {
            "schema_version": 1,
            "run_group": self.run_group,
            "trial_index": self.trial_index,
            "scenario_ref": to_dict(entry.scenario_ref),
            "sop_bundle_ref": to_dict(entry.scenario.sop_bundle_ref),
            "configuration_ref": to_dict(configuration_ref),
        }
        run_id = (
            f"{self.run_group}-{configuration.arm.value}-trial-{self.trial_index}"
            f"-{_fingerprint(identity)}"
        )
        spec_type = WorkflowSpec if configuration.arm is ExperimentArm.API_ONLY else ExperimentSpec
        arm_fields = (
            {"policy_latency_ms": self.policy_latency_ms} if spec_type is WorkflowSpec else {}
        )
        spec = spec_type(
            run_id=run_id,
            scenario_ref=entry.scenario_ref,
            sop_bundle_ref=entry.scenario.sop_bundle_ref,
            configuration_ref=configuration_ref,
            configuration=configuration,
            workflow_version=self.workflow_version,
            policy_version=self.policy_version,
            started_at=entry.scenario.case.opened_at,
            analyst_cost_model=deepcopy(self.analyst_cost_model),
            cache_latency_ms=self.cache_latency_ms,
            cache_seed=cache_seed,
            review_timing=self.review_timing,
            **arm_fields,
        )
        return ExperimentInput(
            spec, deepcopy(entry.scenario), decision_contract=self.decision_contract
        )

    @staticmethod
    def analyst_for(experiment_input: ExperimentInput) -> ScriptedAnalyst:
        """Create an analyst from the responses recorded in the input."""
        if not isinstance(experiment_input, ExperimentInput):
            raise WorkflowError("experiment_input must be an ExperimentInput value")
        try:
            settings = experiment_input.spec.configuration.settings[_SETTINGS_KEY]
            if type(settings["schema_version"]) is not int or settings["schema_version"] != 1:
                raise WorkflowError("unsupported corpus execution settings version")
            responses = settings["analyst_responses"][experiment_input.scenario.scenario_id]
            return ScriptedAnalyst(
                {
                    request_id: ScriptedResolution(
                        ReviewOutcome(value["outcome"]), value["response"]
                    )
                    for request_id, value in responses.items()
                },
                version=settings["analyst_version"],
            )
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise WorkflowError("input must contain a recorded corpus analyst script") from error


def _fingerprint(value: Any) -> str:
    _validate_keys(value)
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise WorkflowError("corpus configuration must contain finite JSON values") from error
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise WorkflowError("corpus configuration mappings must use string keys")
        for item in value.values():
            _validate_keys(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _validate_keys(item)


def _identifier(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty string without whitespace")
