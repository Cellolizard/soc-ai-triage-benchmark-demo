"""Load versioned insider-risk and DLP experiment profiles."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .arm_capabilities import LEGACY_ARMS
from .data_handling_corpus import DataHandlingCorpusAssembly
from .data_handling_decision import DATA_HANDLING_FAMILIES, data_handling_contract
from .approval_profile import load_approval_simulation_plans
from .data_handling_response import DATA_HANDLING_RESPONSE_VERSION
from .corpus_configuration import CorpusRunFactory
from .corpus_profile import CorpusExperimentProfile
from .default_enrichment import DEFAULT_ENRICHMENT_VERSION
from .decision_routing import TaskRoutingPlan
from .domain import AnalystTier, ExperimentArm, ScenarioFamily
from .errors import WorkflowError
from .llm_decision import LlmCostModel
from .lookup_catalog import LOOKUP_CATALOG_VERSION
from .models import ModelUsage
from .profile_support import (
    analyst_cost_model,
    analyst_responses,
    build_run_configuration,
    fingerprint,
    identifier,
    nonnegative_integer,
    positive_integer,
    provider_calls,
    reject_constant,
    review_timing,
    unique_object,
)
from .scenario_corpus import load_scenario_corpus
from .scenario_mock_scripts import ScenarioMockClientFactory, load_scenario_mock_scripts
from .sop_markdown import load_sop_markdown_bundle_file
from .sops import SopBundleCatalog
from .typesafe import TypeSafeUsage
from .typesafe_decision import TypeSafeCostModel


_PROFILE_FIELDS = {
    "schema_version", "scenario_family", "profile_id", "version", "run_group",
    "seed", "trial_index", "workflow_version", "policy_version",
    "configuration_version", "analyst_version", "scenario_directory", "sop_catalog",
    "mock_scripts", "decision_routing", "max_mcp_tool_calls", "policy_latency_ms",
    "cache_latency_ms", "provider_calls", "analyst_rates", "review_timing",
    "analyst_responses", "approval_simulation_scripts",
}
_ROUTED_ARMS = {
    ExperimentArm.API_LLM.value,
    ExperimentArm.API_TYPESAFE.value,
    ExperimentArm.API_LLM_TYPESAFE.value,
}


def load_data_handling_experiment_profile(
    path: str | Path,
) -> CorpusExperimentProfile:
    """Load one data-handling profile and its synthetic experiment inputs."""
    profile_path = Path(path).resolve()
    try:
        document = json.loads(
            profile_path.read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load data-handling experiment profile") from error
    if (
        not isinstance(document, Mapping)
        or set(document) - _PROFILE_FIELDS
        or _PROFILE_FIELDS - {"approval_simulation_scripts"} - set(document)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != 1
        or document.get("scenario_family") not in {family.value for family in DATA_HANDLING_FAMILIES}
    ):
        raise WorkflowError("data-handling profile fields do not match schema version 1")

    family = ScenarioFamily(document["scenario_family"])
    profile_id = identifier(document["profile_id"], "profile_id")
    version = identifier(document["version"], "version")
    run_group = identifier(document["run_group"], "run_group")
    workflow_version = identifier(document["workflow_version"], "workflow_version")
    policy_version = identifier(document["policy_version"], "policy_version")
    configuration_version = identifier(
        document["configuration_version"], "configuration_version",
    )
    analyst_version = identifier(document["analyst_version"], "analyst_version")
    seed = nonnegative_integer(document["seed"], "seed")
    trial_index = nonnegative_integer(document["trial_index"], "trial_index")
    profile_hash = fingerprint(document)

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
    entries = load_scenario_corpus(
        resolve_path("scenario_directory"), sop_catalog=catalog,
    ).entries
    if any(
        entry.scenario.family is not family
        for entry in entries
    ):
        raise WorkflowError("data-handling profile must contain only data-handling cases")
    contract = data_handling_contract(family)
    scripts = load_scenario_mock_scripts(
        resolve_path("mock_scripts"), decision_contract=contract,
    )
    scenario_ids = {entry.scenario.scenario_id for entry in entries}
    if set(scripts) != scenario_ids:
        raise WorkflowError("mock scripts must define exactly the profile scenarios")

    approval_plans = (load_approval_simulation_plans(resolve_path("approval_simulation_scripts"))
                      if "approval_simulation_scripts" in document else {})
    if set(approval_plans) - scenario_ids:
        raise WorkflowError("approval plans reference unknown scenarios")

    routing_documents = document["decision_routing"]
    if not isinstance(routing_documents, Mapping) or set(routing_documents) != _ROUTED_ARMS:
        raise WorkflowError("decision_routing must define each API-backed model arm")
    routing = {
        ExperimentArm(arm): TaskRoutingPlan.from_mapping(value)
        for arm, value in routing_documents.items()
    }
    for plan in routing.values():
        plan.validate_contract(contract)

    costs = analyst_cost_model(document["analyst_rates"], analyst_version)
    timings = review_timing(document["review_timing"])
    responses = analyst_responses(document["analyst_responses"], scenario_ids)
    calls = provider_calls(document["provider_calls"])
    policy_latency_ms = nonnegative_integer(document["policy_latency_ms"], "policy_latency_ms")
    settings = {
        "profile": {
            "profile_id": profile_id,
            "version": version,
            "content_hash": profile_hash,
        },
        "mock_script_version": scripts.version,
        "mock_provider_assumptions": calls,
        "default_enrichment_version": DEFAULT_ENRICHMENT_VERSION,
        "lookup_catalog_version": LOOKUP_CATALOG_VERSION,
        "max_mcp_tool_calls": positive_integer(
            document["max_mcp_tool_calls"], "max_mcp_tool_calls",
        ),
        "policy_latency_ms": policy_latency_ms,
        "decision_postprocessors": [DATA_HANDLING_RESPONSE_VERSION],
    }
    factories = {
        arm: CorpusRunFactory(
            run_group=run_group,
            configuration=build_run_configuration(
                arm,
                profile_id,
                seed,
                {
                    **settings,
                    **({"decision_routing": routing[arm].as_input()}
                       if arm in routing else {}),
                },
            ),
            configuration_version=configuration_version,
            trial_index=trial_index,
            workflow_version=workflow_version,
            policy_version=policy_version,
            analyst_cost_model=costs,
            review_timing=timings,
            analyst_version=analyst_version,
            analyst_responses=responses,
            policy_latency_ms=policy_latency_ms,
            cache_latency_ms=nonnegative_integer(
                document["cache_latency_ms"], "cache_latency_ms",
            ),
            decision_contract=contract,
        )
        for arm in LEGACY_ARMS
    }
    review_step = next(step for step in timings if step.tier is AnalystTier.TIER_2)
    clients = ScenarioMockClientFactory(
        scripts,
        calls["model_latency_ms"],
        calls["typesafe_latency_ms"],
        ModelUsage(calls["model_input_tokens"], calls["model_output_tokens"]),
        TypeSafeUsage(calls["typesafe_input_tokens"], calls["typesafe_output_tokens"]),
    )
    assembly = DataHandlingCorpusAssembly(
        family=family,
        catalog=catalog,
        approval_simulations=approval_plans,
        model_client_for=clients.model_for,
        typesafe_client_for=clients.typesafe_for,
        review_step=review_step,
        max_mcp_tool_calls=settings["max_mcp_tool_calls"],
        llm_cost_model=LlmCostModel(
            calls["model_input_cost_per_1k_usd"],
            calls["model_output_cost_per_1k_usd"],
        ),
        typesafe_cost_model=TypeSafeCostModel(
            calls["typesafe_input_cost_per_1k_usd"],
            calls["typesafe_output_cost_per_1k_usd"],
        ),
    )
    return CorpusExperimentProfile(profile_id, version, entries, factories, assembly)
