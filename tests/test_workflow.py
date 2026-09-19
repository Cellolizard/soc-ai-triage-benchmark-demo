import unittest
from decimal import Decimal

from soc_demo.domain import (
    ActionRisk,
    ActionProposal,
    AnalystTier,
    Alert,
    ArtifactRef,
    CacheMode,
    Case,
    CaseStatus,
    DecisionAccessPolicy,
    DecisionRecord,
    EnrichmentAccess,
    EnrichmentAttempt,
    EnrichmentFixture,
    Entity,
    EntityType,
    Event,
    EvidenceRef,
    EvidenceStatus,
    ExperimentArm,
    InitialContext,
    ModelReference,
    ReviewOutcome,
    RunConfiguration,
    RunMode,
    Scenario,
    ScenarioFamily,
    Severity,
    SyntheticEnvironment,
)
from soc_demo.workflow import (
    AnalystCostModel,
    AnalystRate,
    EnrichmentStep,
    PolicyContext,
    PolicyResult,
    ReviewSpec,
    ReviewStep,
    ScriptedAnalyst,
    ScriptedResolution,
    StageSpan,
    WorkflowError,
    WorkflowSpec,
    WorkflowStatus,
    run_api_only,
)


TIMESTAMP = "2026-09-16T12:00:00+00:00"
SOP_REF = ArtifactRef("sop-phishing", "1.0", "hash-sop-phishing")


def make_scenario() -> Scenario:
    entity = Entity(
        entity_id="entity-url-1",
        source_namespace="google-workspace-lab",
        entity_type=EntityType.URL,
        value="https://example.invalid/login",
        normalized_value="https://example.invalid/login",
    )
    event = Event(
        event_id="event-1",
        source_namespace="google-workspace-lab",
        event_type="email_report",
        occurred_at=TIMESTAMP,
    )
    alert = Alert(
        alert_id="alert-1",
        source_namespace="google-workspace-lab",
        source_product="Google Workspace",
        alert_type="user_reported_phishing",
        severity=Severity.HIGH,
        created_at=TIMESTAMP,
        event_ids=(event.event_id,),
        entity_ids=(entity.entity_id,),
    )
    case = Case(
        case_id="case-1",
        status=CaseStatus.OPEN,
        opened_at=TIMESTAMP,
        alerts=(alert,),
        events=(event,),
        entities=(entity,),
    )
    fixture = EnrichmentFixture(
        fixture_id="fixture-url-1",
        provider="VirusTotal",
        operation="url_lookup",
        target=entity.normalized_value,
        observed_at=TIMESTAMP,
        evidence_status=EvidenceStatus.AVAILABLE,
        modeled_latency_ms=75,
        response={"reputation": "malicious"},
        usage_units=1,
        cost_usd=0.01,
    )

    return Scenario(
        scenario_id="scenario-phishing-1",
        version="1.0",
        title="Synthetic phishing report",
        family=ScenarioFamily.PHISHING,
        severity=Severity.HIGH,
        environment=SyntheticEnvironment(
            environment_id="frontier-lab",
            enterprise_name="Frontier Bank",
            jurisdictions=("US", "UK", "CH", "UAE"),
            security_executive="CISO",
            it_executive="CIO",
            teams=("Security Operations", "Cloud Platform"),
            technology_systems=("Google Cloud", "CrowdStrike", "Google SecOps"),
            sensitive_enclaves=("payments",),
        ),
        case=case,
        sop_bundle_ref=SOP_REF,
        enrichment_fixtures=(fixture,),
    )


def make_configuration(
    *, arm: ExperimentArm = ExperimentArm.API_ONLY, mode: RunMode = RunMode.MOCK
) -> RunConfiguration:
    llm_model = ModelReference("google", "gemini-test") if arm is ExperimentArm.API_LLM else None
    return RunConfiguration(
        configuration_id="config-api-only",
        arm=arm,
        mode=mode,
        cache_mode=CacheMode.COLD,
        seed=7,
        decision_access=DecisionAccessPolicy(
            initial_context=InitialContext.STRUCTURED_ENRICHMENT,
            enrichment_access=EnrichmentAccess.PRECOMPUTED,
        ),
        llm_model=llm_model,
    )


def make_cost_model() -> AnalystCostModel:
    return AnalystCostModel(
        rates=(
            AnalystRate(AnalystTier.TIER_1, Decimal("104000"), Decimal("2080")),
            AnalystRate(AnalystTier.TIER_2, Decimal("156000"), Decimal("2080")),
            AnalystRate(AnalystTier.TIER_3, Decimal("208000"), Decimal("2080")),
        )
    )


def make_spec(
    scenario: Scenario,
    *,
    configuration: RunConfiguration | None = None,
    cache_seed: tuple[EnrichmentAttempt, ...] = (),
) -> WorkflowSpec:
    from soc_demo.scenarios import scenario_fingerprint

    configuration = configuration or make_configuration()
    return WorkflowSpec(
        run_id="run-api-only-1",
        scenario_ref=ArtifactRef(
            scenario.scenario_id,
            scenario.version,
            scenario_fingerprint(scenario),
        ),
        sop_bundle_ref=scenario.sop_bundle_ref,
        configuration_ref=ArtifactRef(
            configuration.configuration_id,
            "1.0",
            "hash-config-api-only",
        ),
        configuration=configuration,
        workflow_version="workflow-v1",
        policy_version="policy-v1",
        started_at=TIMESTAMP,
        analyst_cost_model=make_cost_model(),
        policy_latency_ms=20,
        cache_latency_ms=5,
        cache_seed=cache_seed,
    )


class MaliciousUrlPolicy:
    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        return (
            EnrichmentStep(
                step_id="url-reputation",
                provider="VirusTotal",
                operation="url_lookup",
                target="https://example.invalid/login",
                fixture_id="fixture-url-1",
            ),
        )

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        attempt = context.evidence_by_step["url-reputation"]
        proposal = ActionProposal(
            proposal_id="proposal-block-url",
            action_name="block_url",
            target="https://example.invalid/login",
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by="api_policy",
            created_at=TIMESTAMP,
            evidence_refs=(EvidenceRef("enrichment", attempt.attempt_id),),
        )
        decision = DecisionRecord(
            decision_id="decision-phishing-1",
            component="api_policy",
            created_at=TIMESTAMP,
            proposed_action_ids=(proposal.proposal_id,),
            evidence_refs=(EvidenceRef("enrichment", attempt.attempt_id),),
        )
        return PolicyResult(
            decision=decision,
            action_proposals=(proposal,),
            review_specs=(
                ReviewSpec(
                    review_id="review-block-url",
                    reason="Blocking a URL requires analyst approval.",
                    permitted_responses=("approve", "reject", "escalate"),
                    steps=(
                        ReviewStep(AnalystTier.TIER_1, 100, 200),
                        ReviewStep(AnalystTier.TIER_2, 300, 400),
                    ),
                    proposal_ids=(proposal.proposal_id,),
                    requirement_refs=(ArtifactRef("req-block-url", "1.0", "hash-req"),),
                ),
            ),
            matched_rule_ids=("rule-malicious-url",),
            sop_requirement_refs=(ArtifactRef("req-block-url", "1.0", "hash-req"),),
        )


class NoMatchPolicy:
    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        return ()

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        return PolicyResult(
            decision=DecisionRecord(
                decision_id="decision-no-match",
                component="api_policy",
                created_at=TIMESTAMP,
                abstained=True,
            )
        )


class InvalidEvidencePolicy(NoMatchPolicy):
    def evaluate(self, context: PolicyContext) -> PolicyResult:
        return PolicyResult(
            decision=DecisionRecord(
                decision_id="decision-invalid-evidence",
                component="api_policy",
                created_at=TIMESTAMP,
                evidence_refs=(EvidenceRef("enrichment", "missing-attempt"),),
            )
        )


class WorkflowTest(unittest.TestCase):
    def test_api_only_workflow_completes_enrichment_before_policy(self) -> None:
        scenario = make_scenario()
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "escalate"
                ),
                "review-block-url-tier_2": ScriptedResolution(
                    ReviewOutcome.APPROVED, "approve"
                ),
            }
        )

        result = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)

        self.assertEqual(result.status, WorkflowStatus.READY_FOR_ACTION)
        self.assertEqual(len(result.experiment_run.enrichment_attempts), 1)
        self.assertEqual(len(result.experiment_run.action_attempts), 0)
        self.assertEqual(
            result.stage_spans[0].end_offset_ms,
            result.stage_spans[1].start_offset_ms,
        )
        self.assertEqual(result.experiment_run.ended_at, "2026-09-16T12:00:01.095000+00:00")

    def test_escalation_records_each_review_and_charges_active_time_only(self) -> None:
        scenario = make_scenario()
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.ESCALATED, "escalate"
                ),
                "review-block-url-tier_2": ScriptedResolution(
                    ReviewOutcome.APPROVED, "approve"
                ),
            }
        )

        result = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)

        self.assertEqual(len(result.experiment_run.review_requests), 2)
        self.assertEqual(
            result.experiment_run.review_requests[0].resolution.outcome,
            ReviewOutcome.ESCALATED,
        )
        self.assertEqual(
            result.experiment_run.review_requests[1].resolution.outcome,
            ReviewOutcome.APPROVED,
        )
        self.assertEqual(result.cost.enrichment_cost_usd, "0.01")
        self.assertEqual(result.cost.analyst_cost_usd, "0.01111111111111111111111111111")
        self.assertEqual(result.cost.total_known_cost_usd, "0.02111111111111111111111111111")

    def test_rejected_review_does_not_ready_action(self) -> None:
        scenario = make_scenario()
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.REJECTED, "reject"
                )
            }
        )

        result = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)

        self.assertEqual(result.status, WorkflowStatus.TRIAGE_COMPLETE)
        self.assertEqual(len(result.experiment_run.action_attempts), 0)

    def test_no_match_is_triage_complete(self) -> None:
        scenario = make_scenario()

        result = run_api_only(
            make_spec(scenario),
            scenario,
            NoMatchPolicy(),
            ScriptedAnalyst({}),
        )

        self.assertEqual(result.status, WorkflowStatus.TRIAGE_COMPLETE)
        self.assertTrue(result.experiment_run.decisions[0].abstained)

    def test_invalid_evidence_reference_is_rejected(self) -> None:
        scenario = make_scenario()

        with self.assertRaisesRegex(WorkflowError, "does not exist"):
            run_api_only(
                make_spec(scenario),
                scenario,
                InvalidEvidencePolicy(),
                ScriptedAnalyst({}),
            )

    def test_non_api_arm_is_rejected(self) -> None:
        with self.assertRaisesRegex(WorkflowError, "API_ONLY"):
            make_spec(
                make_scenario(),
                configuration=make_configuration(arm=ExperimentArm.API_LLM),
            )

    def test_api_only_run_can_be_marked_live_without_a_model_provider(self) -> None:
        spec = make_spec(
            make_scenario(), configuration=make_configuration(mode=RunMode.LIVE),
        )

        self.assertIs(spec.configuration.mode, RunMode.LIVE)

    def test_warm_cache_is_replayed_with_no_enrichment_charge(self) -> None:
        scenario = make_scenario()
        seed = EnrichmentAttempt(
            attempt_id="seed-attempt",
            fixture_id="fixture-url-1",
            provider="VirusTotal",
            operation="url_lookup",
            target="https://example.invalid/login",
            attempted_at=TIMESTAMP,
            observed_at=TIMESTAMP,
            evidence_status=EvidenceStatus.AVAILABLE,
            attempt_number=1,
            simulated_latency_ms=75,
            response={"reputation": "seeded"},
            usage_units=1,
            cost_usd=0.01,
        )
        configuration = make_configuration()
        configuration = RunConfiguration(
            configuration_id=configuration.configuration_id,
            arm=configuration.arm,
            mode=configuration.mode,
            cache_mode=CacheMode.WARM,
            seed=configuration.seed,
            decision_access=configuration.decision_access,
        )
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.REJECTED, "reject"
                )
            }
        )

        result = run_api_only(
            make_spec(scenario, configuration=configuration, cache_seed=(seed,)),
            scenario,
            MaliciousUrlPolicy(),
            analyst,
        )

        attempt = result.experiment_run.enrichment_attempts[0]
        self.assertTrue(attempt.cache_hit)
        self.assertEqual(attempt.response, {"reputation": "seeded"})
        self.assertEqual(result.cost.enrichment_cost_usd, "0")

    def test_equivalent_runs_are_identical(self) -> None:
        scenario = make_scenario()
        analyst = ScriptedAnalyst(
            {
                "review-block-url-tier_1": ScriptedResolution(
                    ReviewOutcome.REJECTED, "reject"
                )
            }
        )

        first = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)
        second = run_api_only(make_spec(scenario), scenario, MaliciousUrlPolicy(), analyst)

        self.assertEqual(first, second)

    def test_analyst_cost_uses_loaded_rate_and_workable_hours(self) -> None:
        cost_model = make_cost_model()

        cost = cost_model.cost_for(AnalystTier.TIER_1, 3_600_000)

        self.assertEqual(cost, Decimal("50"))

    def test_stage_span_rejects_duplicate_record_ids(self) -> None:
        with self.assertRaisesRegex(WorkflowError, "record_ids"):
            StageSpan("stage-1", "policy", 0, 1, ("record-1", "record-1"))


if __name__ == "__main__":
    unittest.main()
