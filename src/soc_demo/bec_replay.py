"""Run the pending-payment BEC corpus case through simulated evidence acquisition."""

from pathlib import Path

from .api_investigation import ApiOnlyInvestigationComponent
from .bec_profile import (
    ANALYST_COST_MODEL, BEC_PROFILE_VERSION, BEC_SCENARIO_ID, BEC_SUBJECT,
    INVESTIGATION_LAYER_LATENCY_MS, PAYMENT_MAX_AGE_MS, POLICY_LATENCY_MS, REVIEW_TIMING,
    VERIFICATION_REQUESTER, VERIFICATION_TIMEOUT_MS, bec_investigation, bec_verification_policy,
)
from .corpus_configuration import CorpusRunFactory
from .default_enrichment import DEFAULT_ENRICHMENT_VERSION
from .domain import (
    CacheMode, DecisionAccessPolicy, EnrichmentAccess, ExperimentArm, InitialContext,
    ReviewOutcome, RunConfiguration, RunMode, to_dict,
)
from .enrichment_plan import InvestigationLayer
from .errors import WorkflowError
from .experiment import ScriptedResolution
from .human_tasks import subject_from_event
from .investigation import InvestigationConfig
from .lookup_catalog import LOOKUP_CATALOG_VERSION
from .metrics import calculate_run_metrics, trace_from_triage
from .phishing_acquisition import PhishingInstructionPlanner
from .phishing_assessment import PhishingAssessmentPolicy
from .phishing_decision import phishing_decision_contract
from .phishing_investigation import PhishingInvestigationPlanner
from .scenario_corpus import load_scenario_corpus
from .scenario_execution import CorpusExperimentRunner, CorpusRun
from .sop_markdown import load_sop_markdown_bundle_file
from .sops import SopBundleCatalog


def run_bec_replay(
    corpus_root: str | Path, sop_manifest: str | Path, *,
    run_group: str = BEC_PROFILE_VERSION, investigation: InvestigationConfig | None = None,
) -> CorpusRun:
    """Execute one mock run without saving a snapshot or invoking response actions."""
    catalog = SopBundleCatalog((load_sop_markdown_bundle_file(sop_manifest),))
    entry, = load_scenario_corpus(corpus_root, sop_catalog=catalog).select(
        scenario_ids=(BEC_SCENARIO_ID,),
    )
    if BEC_SUBJECT not in {subject_from_event(event) for event in entry.scenario.case.events}:
        raise WorkflowError("BEC profile subject does not match the authored instruction")
    investigation = bec_investigation() if investigation is None else investigation
    if not isinstance(investigation, InvestigationConfig):
        raise WorkflowError("investigation must be an InvestigationConfig value")
    resolved = catalog.resolve(entry.scenario.sop_bundle_ref)
    verification = bec_verification_policy()
    policy = PhishingAssessmentPolicy(
        resolved, review_step=REVIEW_TIMING[1], payment_max_age_ms=PAYMENT_MAX_AGE_MS,
        instruction_verification=verification,
    )
    planner = PhishingInstructionPlanner(
        resolved, requester_id=VERIFICATION_REQUESTER, timeout_ms=VERIFICATION_TIMEOUT_MS,
    )
    layer = InvestigationLayer("phishing", PhishingInvestigationPlanner(),
                               INVESTIGATION_LAYER_LATENCY_MS)
    configuration = RunConfiguration(
        configuration_id="bec-pending-api-only", arm=ExperimentArm.API_ONLY, mode=RunMode.MOCK,
        cache_mode=CacheMode.COLD, seed=42,
        decision_access=DecisionAccessPolicy(
            initial_context=InitialContext.STRUCTURED_ENRICHMENT,
            enrichment_access=EnrichmentAccess.PRECOMPUTED,
        ),
        settings={
            "profile_version": BEC_PROFILE_VERSION,
            "default_enrichment_version": DEFAULT_ENRICHMENT_VERSION,
            "lookup_catalog_version": LOOKUP_CATALOG_VERSION,
            "instruction_verification": to_dict(verification),
            "investigation": to_dict(investigation),
            "payment_max_age_ms": PAYMENT_MAX_AGE_MS,
            "human_planner": {
                "version": planner.version, "requester_id": VERIFICATION_REQUESTER,
                "timeout_ms": VERIFICATION_TIMEOUT_MS,
            },
            "investigation_layers": [{
                "layer_id": layer.layer_id, "version": layer.planner.version,
                "planning_latency_ms": INVESTIGATION_LAYER_LATENCY_MS,
            }],
        },
    )
    factory = CorpusRunFactory(
        run_group=run_group, configuration=configuration, configuration_version="1",
        trial_index=0, workflow_version=BEC_PROFILE_VERSION, policy_version=policy.version,
        analyst_cost_model=ANALYST_COST_MODEL, review_timing=REVIEW_TIMING,
        analyst_version="bec-review-v1", analyst_responses={BEC_SCENARIO_ID: {
            "phishing-assessment-review-tier_2": ScriptedResolution(
                ReviewOutcome.ESCALATED, "continue_investigation",
            ),
        }}, policy_latency_ms=POLICY_LATENCY_MS, cache_latency_ms=0,
        decision_contract=phishing_decision_contract(),
    )
    run, = CorpusExperimentRunner(sop_catalog=catalog).run(
        (entry,), factory,
        lambda inputs: ApiOnlyInvestigationComponent(
            inputs, policy, planner, investigation_layers=(layer,),
        ), factory.analyst_for, investigation_factory=lambda _: investigation,
    )
    return run


def bec_replay_report(run: CorpusRun) -> dict[str, object]:
    """Summarize observed findings and modeled work without disclosing private scripts."""
    result = run.triage_result
    experiment = result.experiment_run
    judgments = tuple(item for decision in experiment.decisions for item in decision.judgments)
    investigation = result.investigation
    return {
        "run_id": experiment.run_id,
        "mode": experiment.mode.value,
        "status": result.status,
        "scenario_ref": to_dict(experiment.scenario_ref),
        "configuration_ref": to_dict(run.experiment_input.spec.configuration_ref),
        "investigation_ref": to_dict(investigation.configuration_ref) if investigation else None,
        "findings": {item.question_id: item.value for item in judgments},
        "judgments": [to_dict(item) for item in judgments],
        "tasks": [to_dict(item) for item in investigation.task_results] if investigation else [],
        "reviews": [to_dict(item) for item in experiment.review_requests],
        "metrics": to_dict(calculate_run_metrics(trace_from_triage(
            result, run.experiment_input.scenario,
        ))),
        "failure": to_dict(result.failure) if result.failure else None,
        "saved": False,
        "limitations": [
            "Timing and labor rates are illustrative; unknown charges remain unknown.",
            "Scope-review work predates case opening and is outside the measured response.",
            "This serial investigation does not perform urgent financial referral "
            "or response actions.",
            "Findings do not measure full SOP compliance or provider performance.",
            "Investigation snapshots cannot be saved or inspected in the dashboard.",
        ],
    }
