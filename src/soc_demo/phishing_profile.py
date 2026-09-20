"""Build versioned offline experiment profiles for the phishing corpus."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from .arm_capabilities import LLM_ARMS, TYPESAFE_ARMS
from .approval_profile import load_approval_simulation_plans
from .corpus_configuration import CorpusRunFactory
from .corpus_profile import CorpusExperimentProfile
from .default_enrichment import DEFAULT_ENRICHMENT_VERSION
from .domain import AnalystTier, ExperimentArm, ScenarioFamily
from .decision_routing import DecisionExecutor, DecisionTaskRoute, TaskRoutingPlan
from .errors import WorkflowError
from .llm_decision import LlmCostModel
from .lookup_catalog import LOOKUP_CATALOG_VERSION
from .phishing_corpus import PhishingCorpusAssembly
from .phishing_decision import phishing_decision_contract
from .phishing_response import PHISHING_RESPONSE_PLANNER_VERSION
from .models import ModelUsage
from .scenario_mock_scripts import ScenarioMockClientFactory, load_scenario_mock_scripts
from .profile_support import (
    analyst_cost_model as _analyst_cost_model,
    analyst_responses as _analyst_responses,
    build_run_configuration as _configuration,
    fingerprint as _fingerprint,
    identifier as _identifier,
    nonnegative_integer as _nonnegative_integer,
    positive_integer as _positive_integer,
    provider_calls as _provider_calls,
    reject_constant as _reject_constant,
    review_timing as _review_timing,
    unique_object as _unique_object,
)
from .scenario_corpus import load_scenario_corpus
from .sop_markdown import load_sop_markdown_bundle_file
from .sops import SopBundleCatalog
from .typesafe import TypeSafeUsage
from .typesafe_decision import TypeSafeCostModel


PhishingExperimentProfile = CorpusExperimentProfile


def load_phishing_experiment_profile(
    path: str | Path,
) -> CorpusExperimentProfile:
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
    if schema_version >= 5:
        required |= {"scenario_family"}
    if set(document) != required:
        raise WorkflowError(f"phishing profile fields do not match schema version {schema_version}")
    if schema_version not in {1, 2, 3, 4, 5}:
        raise WorkflowError("unsupported phishing profile schema version")
    if schema_version >= 5 and document["scenario_family"] != ScenarioFamily.PHISHING.value:
        raise WorkflowError("phishing profile scenario_family must be phishing")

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
    contract = phishing_decision_contract()
    scripts = load_scenario_mock_scripts(
        resolve_path("mock_scripts"), decision_contract=contract,
    )
    scenario_ids = {entry.scenario.scenario_id for entry in entries}
    if set(scripts) != scenario_ids:
        raise WorkflowError("mock scripts must define exactly the profile scenarios")
    approval_simulations = (
        load_approval_simulation_plans(resolve_path("approval_simulation_scripts"))
        if schema_version >= 2 else {}
    )
    if not set(approval_simulations).issubset(scenario_ids):
        raise WorkflowError("approval simulation scripts reference an unknown scenario")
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
    client_factory = ScenarioMockClientFactory(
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
        "default_enrichment_version": DEFAULT_ENRICHMENT_VERSION,
        "lookup_catalog_version": LOOKUP_CATALOG_VERSION,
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
    return CorpusExperimentProfile(profile_id, version, entries, factories, assembly)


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
