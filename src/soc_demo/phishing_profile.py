"""Build versioned offline experiment profiles for the phishing corpus."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .approval_profile import load_approval_simulation_plans
from .corpus_configuration import CorpusRunFactory
from .domain import (
    AnalystTier,
    CacheMode,
    DecisionAccessPolicy,
    EnrichmentAccess,
    ExperimentArm,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    ScenarioFamily,
    TypeSafePlacement,
)
from .decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
from .errors import WorkflowError
from .experiment import (
    AnalystCostModel,
    AnalystRate,
    ReviewStep,
    ScriptedResolution,
)
from .llm_decision import LlmCostModel
from .live_providers import LiveProviderClients
from .phishing_corpus import PhishingCorpusAssembly
from .phishing_decision import phishing_decision_contract
from .phishing_mock_scripts import PhishingMockClientFactory, load_phishing_mock_scripts
from .phishing_response import PHISHING_RESPONSE_PLANNER_VERSION
from .models import ModelUsage
from .scenario_corpus import ScenarioCorpusEntry, load_scenario_corpus
from .scenario_execution import CorpusRun
from .sop_markdown import load_sop_markdown_bundle_file
from .sops import SopBundleCatalog
from .typesafe import TypeSafeUsage
from .typesafe_decision import TypeSafeCostModel


_LLM_ARMS = {
    ExperimentArm.LLM_ONLY,
    ExperimentArm.API_LLM,
    ExperimentArm.API_LLM_TYPESAFE,
}
_TYPESAFE_ARMS = {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}


@dataclass(frozen=True, slots=True)
class PhishingExperimentProfile:
    """Contain the loaded inputs and controls for one phishing experiment profile."""

    profile_id: str
    version: str
    entries: tuple[ScenarioCorpusEntry, ...]
    factories: Mapping[ExperimentArm, CorpusRunFactory]
    assembly: PhishingCorpusAssembly

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise WorkflowError("profile_id must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise WorkflowError("version must be a non-empty string")
        entries = tuple(self.entries)
        if not entries or any(not isinstance(item, ScenarioCorpusEntry) for item in entries):
            raise WorkflowError("entries must contain ScenarioCorpusEntry values")
        if not isinstance(self.factories, Mapping) or set(self.factories) != set(ExperimentArm):
            raise WorkflowError("factories must define every experiment arm")
        if not isinstance(self.assembly, PhishingCorpusAssembly):
            raise WorkflowError("assembly must be a PhishingCorpusAssembly value")
        object.__setattr__(self, "entries", entries)
        object.__setattr__(self, "factories", dict(self.factories))

    def run(
        self,
        *,
        scenario_ids: Iterable[str] | None = None,
        arms: Iterable[ExperimentArm] | None = None,
        mode: RunMode = RunMode.MOCK,
        run_group: str | None = None,
    ) -> tuple[CorpusRun, ...]:
        """Run selected phishing cases through the selected experiment arms."""
        if not isinstance(mode, RunMode) or mode not in {RunMode.MOCK, RunMode.LIVE}:
            raise WorkflowError("phishing profiles support MOCK and LIVE modes")
        if arms is None:
            selected_arms = tuple(ExperimentArm)
        else:
            try:
                requested_arms = tuple(arms)
            except TypeError as error:
                raise WorkflowError("arms must be iterable") from error
            if not requested_arms or any(
                not isinstance(item, ExperimentArm) for item in requested_arms
            ):
                raise WorkflowError("arms must contain ExperimentArm values")
            if len(set(requested_arms)) != len(requested_arms):
                raise WorkflowError("arms must not contain duplicates")
            selected_arm_set = set(requested_arms)
            selected_arms = tuple(
                arm for arm in ExperimentArm if arm in selected_arm_set
            )
        if scenario_ids is None:
            selected = self.entries
        else:
            try:
                requested = tuple(scenario_ids)
            except TypeError as error:
                raise WorkflowError("scenario_ids must be iterable") from error
            if not requested:
                raise WorkflowError("scenario_ids must not be empty")
            if any(not isinstance(item, str) or not item.strip() for item in requested):
                raise WorkflowError("scenario_ids must contain non-empty strings")
            if len(set(requested)) != len(requested):
                raise WorkflowError("scenario_ids must not contain duplicates")
            by_id = {entry.scenario.scenario_id: entry for entry in self.entries}
            unknown = set(requested) - set(by_id)
            if unknown:
                raise WorkflowError("unknown scenario ID: " + ", ".join(sorted(unknown)))
            selected_ids = set(requested)
            selected = tuple(
                entry for entry in self.entries if entry.scenario.scenario_id in selected_ids
            )
        if run_group is not None:
            _identifier(run_group, "run_group")
        if mode is RunMode.LIVE and run_group is None:
            raise WorkflowError("live profiles require an explicit run_group")

        live_clients = self.assembly.live_provider_clients
        if mode is RunMode.LIVE:
            if live_clients is not None and not live_clients.supports(selected_arms):
                raise WorkflowError("live provider clients do not support the selected arms")
            if any(arm in _LLM_ARMS for arm in selected_arms) and (
                live_clients is None or live_clients.llm_model_reference is None
            ):
                raise WorkflowError("Gemini is required for the selected live arms")
            if any(arm in _TYPESAFE_ARMS for arm in selected_arms) and (
                live_clients is None or live_clients.typesafe_model_reference is None
            ):
                raise WorkflowError("TypeSafe is required for the selected live arms")

        profile_run_group = run_group or self.factories[selected_arms[0]].run_group
        factories = {}
        for arm in selected_arms:
            factory = self.factories[arm]
            configuration = factory.configuration
            if mode is RunMode.LIVE:
                live_settings = (
                    live_clients.settings if live_clients is not None else {
                        "provider_call_budget": 0,
                        "llm_rate_card_usd_per_1k": {"input": None, "output": None},
                        "typesafe_rate_card_usd_per_1k": {"input": None, "output": None},
                    }
                )
                configuration = replace(
                    configuration,
                    mode=mode,
                    llm_model=(
                        live_clients.llm_model_reference
                        if arm in _LLM_ARMS and live_clients is not None else None
                    ),
                    typesafe_model=(
                        live_clients.typesafe_model_reference
                        if arm in _TYPESAFE_ARMS and live_clients is not None else None
                    ),
                    settings={**configuration.settings, "live_provider": live_settings},
                )
            factories[arm] = replace(
                factory,
                run_group=profile_run_group,
                configuration=configuration,
            )
        return self.assembly.run(selected, factories)


def load_phishing_experiment_profile(
    path: str | Path,
) -> PhishingExperimentProfile:
    """Load a fully pinned mock profile and its synthetic research inputs."""
    profile_path = Path(path).resolve()
    try:
        document = json.loads(
            profile_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load phishing experiment profile") from error
    schema_one_fields = {
        "schema_version", "profile_id", "version", "run_group", "seed", "trial_index",
        "workflow_version", "policy_version", "configuration_version", "analyst_version",
        "scenario_directory", "sop_catalog", "mock_scripts", "payment_max_age_ms",
        "max_mcp_tool_calls", "policy_latency_ms", "cache_latency_ms", "provider_calls",
        "analyst_rates", "review_timing", "analyst_responses",
    }
    if not isinstance(document, Mapping) or type(document.get("schema_version")) is not int:
        raise WorkflowError("phishing profile must declare an integer schema_version")
    schema_version = document["schema_version"]
    required = schema_one_fields
    if schema_version >= 2:
        required |= {"approval_simulation_scripts"}
    if schema_version >= 3:
        required |= {"decision_routing"}
    if set(document) != required:
        raise WorkflowError(f"phishing profile fields do not match schema version {schema_version}")
    if schema_version not in {1, 2, 3, 4}:
        raise WorkflowError("unsupported phishing profile schema version")

    profile_id = _identifier(document["profile_id"], "profile_id")
    version = _identifier(document["version"], "version")
    run_group = _identifier(document["run_group"], "run_group")
    workflow_version = _identifier(document["workflow_version"], "workflow_version")
    policy_version = _identifier(document["policy_version"], "policy_version")
    configuration_version = _identifier(
        document["configuration_version"], "configuration_version",
    )
    analyst_version = _identifier(document["analyst_version"], "analyst_version")
    seed = _nonnegative_integer(document["seed"], "seed")
    trial_index = _nonnegative_integer(document["trial_index"], "trial_index")
    profile_hash = _fingerprint(document)

    def resolve_path(key: str) -> Path:
        value = document[key]
        if not isinstance(value, str) or not value.strip():
            raise WorkflowError(f"{key} must be a non-empty relative path")
        relative = Path(value)
        if relative.is_absolute():
            raise WorkflowError(f"{key} must be relative to the profile file")
        return (profile_path.parent / relative).resolve()

    sop_file = load_sop_markdown_bundle_file(resolve_path("sop_catalog"))
    catalog = SopBundleCatalog((sop_file,))
    entries = load_scenario_corpus(resolve_path("scenario_directory"), sop_catalog=catalog).entries
    if any(entry.scenario.family is not ScenarioFamily.PHISHING for entry in entries):
        raise WorkflowError("phishing profile scenario_directory must contain only phishing cases")
    scripts = load_phishing_mock_scripts(resolve_path("mock_scripts"))
    scenario_ids = {entry.scenario.scenario_id for entry in entries}
    if set(scripts) != scenario_ids:
        raise WorkflowError("mock scripts must define exactly the profile scenarios")
    approval_simulations = (
        load_approval_simulation_plans(resolve_path("approval_simulation_scripts"))
        if schema_version >= 2 else {}
    )
    if not set(approval_simulations).issubset(scenario_ids):
        raise WorkflowError("approval simulation scripts reference an unknown scenario")
    contract = phishing_decision_contract()
    if schema_version >= 4:
        routing_documents = document["decision_routing"]
        expected_arms = {
            ExperimentArm.API_LLM.value,
            ExperimentArm.API_TYPESAFE.value,
            ExperimentArm.API_LLM_TYPESAFE.value,
        }
        if not isinstance(routing_documents, Mapping) or set(routing_documents) != expected_arms:
            raise WorkflowError("decision_routing must define each API-backed model arm")
        decision_routing = {
            ExperimentArm(arm): TaskRoutingPlan.from_mapping(value)
            for arm, value in routing_documents.items()
        }
        for plan in decision_routing.values():
            plan.validate_contract(contract)
    else:
        hybrid_routing = (
            TaskRoutingPlan.from_mapping(document["decision_routing"])
            if schema_version == 3 else None
        )
        decision_routing = _default_routing_plans(contract, hybrid_routing)

    cost_model = _analyst_cost_model(document["analyst_rates"], analyst_version)
    review_timing = _review_timing(document["review_timing"])
    analyst_responses = _analyst_responses(document["analyst_responses"], scenario_ids)
    calls = _provider_calls(document["provider_calls"])
    policy_latency_ms = _nonnegative_integer(
        document["policy_latency_ms"], "policy_latency_ms",
    )
    client_factory = PhishingMockClientFactory(
        scripts,
        calls["model_latency_ms"],
        calls["typesafe_latency_ms"],
        ModelUsage(calls["model_input_tokens"], calls["model_output_tokens"]),
        TypeSafeUsage(calls["typesafe_input_tokens"], calls["typesafe_output_tokens"]),
    )
    llm_cost = LlmCostModel(
        calls["model_input_cost_per_1k_usd"], calls["model_output_cost_per_1k_usd"],
    )
    typesafe_cost = TypeSafeCostModel(
        calls["typesafe_input_cost_per_1k_usd"], calls["typesafe_output_cost_per_1k_usd"],
    )
    settings = {
        "profile": {
            "profile_id": profile_id,
            "version": version,
            "content_hash": profile_hash,
        },
        "mock_script_version": scripts.version,
        "mock_provider_assumptions": calls,
        "payment_max_age_ms": _nonnegative_integer(
            document["payment_max_age_ms"], "payment_max_age_ms",
        ),
        "max_mcp_tool_calls": _positive_integer(
            document["max_mcp_tool_calls"], "max_mcp_tool_calls",
        ),
        "policy_latency_ms": policy_latency_ms,
        "decision_postprocessors": [PHISHING_RESPONSE_PLANNER_VERSION],
    }
    factories = {
        arm: CorpusRunFactory(
            run_group=run_group,
            configuration=_configuration(
                arm,
                profile_id,
                version,
                seed,
                {
                    **settings,
                    **({"decision_routing": decision_routing[arm].as_input()}
                       if arm in decision_routing else {}),
                },
            ),
            configuration_version=configuration_version,
            trial_index=trial_index,
            workflow_version=workflow_version,
            policy_version=policy_version,
            analyst_cost_model=cost_model,
            review_timing=review_timing,
            analyst_version=analyst_version,
            analyst_responses=analyst_responses,
            policy_latency_ms=policy_latency_ms,
            cache_latency_ms=_nonnegative_integer(
                document["cache_latency_ms"], "cache_latency_ms",
            ),
            decision_contract=phishing_decision_contract(),
        )
        for arm in ExperimentArm
    }
    tier_two_step = next(item for item in review_timing if item.tier is AnalystTier.TIER_2)
    assembly = PhishingCorpusAssembly(
        catalog=catalog,
        model_client_for=client_factory.model_for,
        typesafe_client_for=client_factory.typesafe_for,
        review_step=tier_two_step,
        payment_max_age_ms=settings["payment_max_age_ms"],
        max_mcp_tool_calls=settings["max_mcp_tool_calls"],
        llm_cost_model=llm_cost,
        typesafe_cost_model=typesafe_cost,
        approval_simulations=approval_simulations,
    )
    return PhishingExperimentProfile(profile_id, version, entries, factories, assembly)


def _configuration(
    arm: ExperimentArm,
    profile_id: str,
    version: str,
    seed: int,
    settings: Mapping[str, Any],
) -> RunConfiguration:
    llm_only = arm is ExperimentArm.LLM_ONLY
    placements = ()
    if arm in {ExperimentArm.API_TYPESAFE, ExperimentArm.API_LLM_TYPESAFE}:
        placements = (TypeSafePlacement.ROUTING,)
    return RunConfiguration(
        configuration_id=f"{profile_id}-{arm.value}",
        arm=arm,
        mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD,
        seed=seed,
        decision_access=DecisionAccessPolicy(
            initial_context=(
                InitialContext.ALERT_AND_CASE
                if llm_only else InitialContext.STRUCTURED_ENRICHMENT
            ),
            enrichment_access=(
                EnrichmentAccess.MCP_TOOLS if llm_only else EnrichmentAccess.PRECOMPUTED
            ),
            mcp_tools_enabled=llm_only,
        ),
        llm_model=(
            ModelReference("google", "gemini-scripted", version) if arm in _LLM_ARMS else None
        ),
        typesafe_model=(
            ModelReference("typesafe", "jev-scripted", version)
            if arm in _TYPESAFE_ARMS else None
        ),
        typesafe_placements=placements,
        settings=settings,
    )


def _default_routing_plans(contract, hybrid: TaskRoutingPlan | None):
    """Create task routes for each API-backed model arm."""
    api_questions = {
        "credential_exposure",
        "payload_execution",
        "financial_exposure",
        "instruction_verification",
    }
    llm_routes = tuple(
        DecisionTaskRoute(
            question.question_id,
            (DecisionExecutor.API_AUTOMATION if question.question_id in api_questions
             else DecisionExecutor.LLM),
        )
        for question in contract.questions
    )
    typesafe_routes = tuple(
        DecisionTaskRoute(
            question.question_id,
            (DecisionExecutor.API_AUTOMATION if question.question_id in api_questions
             else DecisionExecutor.TYPESAFE),
        )
        for question in contract.questions
    )
    if hybrid is None:
        hybrid = TaskRoutingPlan(
            "phishing-api-llm-typesafe-routing-v1",
            tuple(
                DecisionTaskRoute(
                    question.question_id,
                    DecisionExecutor.API_AUTOMATION
                    if question.question_id in api_questions else (
                        DecisionExecutor.LLM
                        if question.question_id == "message_assessment"
                        else DecisionExecutor.TYPESAFE
                    ),
                    (DecisionExecutor.LLM,)
                    if question.question_id == "privileged_access_exposure" else (),
                )
                for question in contract.questions
            ),
        )
    return {
        ExperimentArm.API_LLM: TaskRoutingPlan(
            "phishing-api-llm-routing-v1", llm_routes,
        ),
        ExperimentArm.API_TYPESAFE: TaskRoutingPlan(
            "phishing-api-typesafe-routing-v1", typesafe_routes,
        ),
        ExperimentArm.API_LLM_TYPESAFE: hybrid,
    }


def _analyst_cost_model(value: object, version: str) -> AnalystCostModel:
    records = _records(value, "analyst_rates")
    rates = []
    for record in records:
        if set(record) != {"tier", "annual_loaded_cost_usd", "annual_workable_hours"}:
            raise WorkflowError("analyst rate fields are invalid")
        try:
            tier = AnalystTier(record["tier"])
            rates.append(AnalystRate(
                tier, record["annual_loaded_cost_usd"], record["annual_workable_hours"],
            ))
        except (TypeError, ValueError) as error:
            raise WorkflowError("analyst rate entry is invalid") from error
    return AnalystCostModel(tuple(rates), version=version)


def _review_timing(value: object) -> tuple[ReviewStep, ...]:
    records = _records(value, "review_timing")
    steps = []
    for record in records:
        if set(record) != {"tier", "queue_delay_ms", "active_handling_time_ms"}:
            raise WorkflowError("review timing fields are invalid")
        try:
            steps.append(ReviewStep(
                AnalystTier(record["tier"]),
                _nonnegative_integer(record["queue_delay_ms"], "queue_delay_ms"),
                _nonnegative_integer(
                    record["active_handling_time_ms"], "active_handling_time_ms",
                ),
            ))
        except ValueError as error:
            raise WorkflowError("review timing entry is invalid") from error
    if {item.tier for item in steps} != set(AnalystTier) or len(steps) != len(AnalystTier):
        raise WorkflowError("review_timing must define every analyst tier exactly once")
    return tuple(steps)


def _analyst_responses(
    value: object,
    scenario_ids: set[str],
) -> dict[str, dict[str, ScriptedResolution]]:
    if not isinstance(value, Mapping) or set(value) != scenario_ids:
        raise WorkflowError("analyst_responses must define exactly the profile scenarios")
    parsed = {}
    for scenario_id, script in value.items():
        if not isinstance(script, Mapping):
            raise WorkflowError("each analyst response script must be an object")
        parsed_script = {}
        for request_id, response in script.items():
            if not isinstance(response, Mapping) or set(response) != {"outcome", "response"}:
                raise WorkflowError("analyst response fields are invalid")
            try:
                parsed_script[request_id] = ScriptedResolution(
                    ReviewOutcome(response["outcome"]), response["response"],
                )
            except (TypeError, ValueError) as error:
                raise WorkflowError("analyst response is invalid") from error
        parsed[scenario_id] = parsed_script
    return parsed


def _provider_calls(value: object) -> dict[str, Any]:
    fields = {
        "model_latency_ms", "model_input_tokens", "model_output_tokens",
        "model_input_cost_per_1k_usd", "model_output_cost_per_1k_usd",
        "typesafe_latency_ms", "typesafe_input_tokens", "typesafe_output_tokens",
        "typesafe_input_cost_per_1k_usd", "typesafe_output_cost_per_1k_usd",
    }
    if not isinstance(value, Mapping) or set(value) != fields:
        raise WorkflowError("provider_calls fields are invalid")
    result = dict(value)
    for key in (
        "model_latency_ms", "model_input_tokens", "model_output_tokens",
        "typesafe_latency_ms", "typesafe_input_tokens", "typesafe_output_tokens",
    ):
        result[key] = _nonnegative_integer(result[key], key)
    for key in (
        "model_input_cost_per_1k_usd", "model_output_cost_per_1k_usd",
        "typesafe_input_cost_per_1k_usd", "typesafe_output_cost_per_1k_usd",
    ):
        if not isinstance(result[key], (str, int, float)) or isinstance(result[key], bool):
            raise WorkflowError(f"{key} must be a decimal value")
    return result


def _records(value: object, name: str) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise WorkflowError(f"{name} must be a list of objects")
    return tuple(value)


def _fingerprint(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("profile JSON must not contain duplicate keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"profile JSON contains invalid value: {value}")


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(char.isspace() for char in value):
        raise WorkflowError(f"{name} must be a non-empty identifier")
    return value


def _nonnegative_integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise WorkflowError(f"{name} must be a non-negative integer")
    return value


def _positive_integer(value: object, name: str) -> int:
    result = _nonnegative_integer(value, name)
    if result == 0:
        raise WorkflowError(f"{name} must be a positive integer")
    return result
