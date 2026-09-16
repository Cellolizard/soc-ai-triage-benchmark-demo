import json
import unittest

from soc_demo.domain import (
    ActionAttempt,
    ActionAttemptStatus,
    ActionProposal,
    ActionRisk,
    Alert,
    ArtifactRef,
    CacheMode,
    Case,
    CaseStatus,
    DecisionAccessPolicy,
    EnrichmentAccess,
    Entity,
    EntityType,
    Event,
    ExperimentArm,
    ExperimentRun,
    InitialContext,
    ModelReference,
    RunConfiguration,
    RunMode,
    ScenarioFamily,
    SchemaError,
    Severity,
    SopBundle,
    SopDocument,
    SopRequirement,
    RequirementKind,
    SyntheticEnvironment,
    TypeSafePlacement,
    to_dict,
    to_json,
)


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def make_case() -> Case:
    entity = Entity(
        entity_id="entity-host-1",
        source_namespace="crowdstrike-lab",
        entity_type=EntityType.HOST,
        value="host-1.frontier.example",
        normalized_value="host-1.frontier.example",
    )
    alert = Alert(
        alert_id="alert-1",
        source_namespace="crowdstrike-lab",
        source_product="CrowdStrike",
        alert_type="malware_detection",
        severity=Severity.HIGH,
        created_at=TIMESTAMP,
        event_ids=("event-1",),
        entity_ids=(entity.entity_id,),
        raw_payload={"synthetic": True},
    )
    return Case(
        case_id="case-1",
        status=CaseStatus.OPEN,
        opened_at=TIMESTAMP,
        alerts=(alert,),
        events=(Event("event-1", "crowdstrike-lab", "detection", TIMESTAMP),),
        entities=(entity,),
    )


class DomainSchemaTest(unittest.TestCase):
    def test_case_rejects_unknown_alert_references(self) -> None:
        case = make_case()
        alert = case.alerts[0]
        broken_alert = Alert(
            alert_id=alert.alert_id,
            source_namespace=alert.source_namespace,
            source_product=alert.source_product,
            alert_type=alert.alert_type,
            severity=alert.severity,
            created_at=alert.created_at,
            event_ids=("event-missing",),
            entity_ids=alert.entity_ids,
        )

        with self.assertRaisesRegex(SchemaError, "unknown event"):
            Case(
                case_id=case.case_id,
                status=case.status,
                opened_at=case.opened_at,
                alerts=(broken_alert,),
                events=case.events,
                entities=case.entities,
            )

    def test_sop_override_requires_parent_and_reason(self) -> None:
        document = SopDocument("sop-root", "Root SOP", "1.0", "hash-root", "# Root")

        with self.assertRaisesRegex(SchemaError, "exception_reason"):
            SopRequirement(
                requirement_id="req-child",
                document_id=document.document_id,
                kind=RequirementKind.ACTION,
                statement="Use the approved response.",
                override_of=ArtifactRef("req-parent", "1.0", "hash-parent"),
            )

    def test_sop_override_requires_parent_bundle(self) -> None:
        document = SopDocument("sop-root", "Root SOP", "1.0", "hash-root", "# Root")
        requirement = SopRequirement(
            requirement_id="req-child",
            document_id=document.document_id,
            kind=RequirementKind.ACTION,
            statement="Use the approved response.",
            override_of=ArtifactRef("req-parent", "1.0", "hash-parent"),
            exception_reason="The asset is in a regulated enclave.",
        )

        with self.assertRaisesRegex(SchemaError, "parent_bundle_ref"):
            SopBundle(
                bundle_id="bundle-child",
                version="1.0",
                content_hash="hash-bundle",
                root_document_id=document.document_id,
                documents=(document,),
                requirements=(requirement,),
            )

    def test_llm_only_requires_mcp_enrichment(self) -> None:
        with self.assertRaisesRegex(SchemaError, "MCP tool enrichment"):
            RunConfiguration(
                configuration_id="config-llm-only",
                arm=ExperimentArm.LLM_ONLY,
                mode=RunMode.MOCK,
                cache_mode=CacheMode.COLD,
                seed=1,
                decision_access=DecisionAccessPolicy(
                    initial_context=InitialContext.ALERT_AND_CASE,
                    enrichment_access=EnrichmentAccess.PRECOMPUTED,
                ),
                llm_model=ModelReference("google", "gemini-test"),
            )

    def test_api_llm_requires_structured_enrichment(self) -> None:
        with self.assertRaisesRegex(SchemaError, "structured enrichment"):
            RunConfiguration(
                configuration_id="config-api-llm",
                arm=ExperimentArm.API_LLM,
                mode=RunMode.MOCK,
                cache_mode=CacheMode.COLD,
                seed=1,
                decision_access=DecisionAccessPolicy(
                    initial_context=InitialContext.ALERT_AND_CASE,
                    enrichment_access=EnrichmentAccess.MCP_TOOLS,
                    mcp_tools_enabled=True,
                ),
                llm_model=ModelReference("google", "gemini-test"),
            )

    def test_api_llm_rejects_mcp_enrichment(self) -> None:
        with self.assertRaisesRegex(SchemaError, "without MCP tools"):
            RunConfiguration(
                configuration_id="config-api-llm",
                arm=ExperimentArm.API_LLM,
                mode=RunMode.MOCK,
                cache_mode=CacheMode.COLD,
                seed=1,
                decision_access=DecisionAccessPolicy(
                    initial_context=InitialContext.STRUCTURED_ENRICHMENT,
                    enrichment_access=EnrichmentAccess.PRECOMPUTED,
                    mcp_tools_enabled=True,
                ),
                llm_model=ModelReference("google", "gemini-test"),
            )

    def test_experiment_run_keeps_proposals_separate_from_attempts(self) -> None:
        proposal = ActionProposal(
            proposal_id="proposal-1",
            action_name="isolate_host",
            target="host-1.frontier.example",
            risk=ActionRisk.HIGH,
            requires_approval=True,
            proposed_by="llm",
            created_at=TIMESTAMP,
        )
        attempt = ActionAttempt(
            attempt_id="attempt-1",
            proposal_id=proposal.proposal_id,
            status=ActionAttemptStatus.BLOCKED,
            attempted_at=TIMESTAMP,
            simulated=True,
            simulated_latency_ms=250,
        )
        run = ExperimentRun(
            run_id="run-1",
            scenario_ref=ArtifactRef("scenario-1", "1.0", "hash-scenario"),
            sop_bundle_ref=ArtifactRef("bundle-1", "1.0", "hash-bundle"),
            configuration_ref=ArtifactRef("config-1", "1.0", "hash-config"),
            arm=ExperimentArm.API_ONLY,
            mode=RunMode.MOCK,
            cache_mode=CacheMode.COLD,
            seed=1,
            started_at=TIMESTAMP,
            action_proposals=(proposal,),
            action_attempts=(attempt,),
        )

        serialized = to_dict(run)
        self.assertEqual(serialized["action_proposals"][0]["risk"], "high")
        self.assertEqual(serialized["action_attempts"][0]["status"], "blocked")

    def test_serialization_is_stable_json(self) -> None:
        environment = SyntheticEnvironment(
            environment_id="frontier-lab",
            enterprise_name="Frontier Bank",
            jurisdictions=("US", "UK", "CH", "UAE"),
            security_executive="CISO",
            it_executive="CIO",
            teams=("Security Operations", "Cloud Platform"),
            technology_systems=("Google Cloud", "CrowdStrike", "Google SecOps"),
            sensitive_enclaves=("payments",),
        )
        value = to_json(environment)

        self.assertEqual(json.loads(value)["enterprise_name"], "Frontier Bank")
        self.assertEqual(value, to_json(environment))


if __name__ == "__main__":
    unittest.main()
