"""Verify phishing lookup selection and evidence delivery to API-backed arms."""

import unittest
from dataclasses import replace
from pathlib import Path

from fault_support import ReviewQuestions, make_harness
from soc_demo.api_llm import ApiLlmDecisionComponent
from soc_demo.api_only import ApiOnlyDecisionComponent
from soc_demo.api_typesafe import ApiTypeSafeDecisionComponent
from soc_demo.default_enrichment import DefaultEnrichmentPlanner
from soc_demo.domain import EvidenceStatus, ExperimentArm
from soc_demo.enrichment_plan import (
    InvestigationContext,
    InvestigationLayer,
    run_precomputed_enrichment,
)
from soc_demo.experiment import ExperimentInput
from soc_demo.phishing_investigation import PhishingInvestigationPlanner
from soc_demo.scenario_corpus import load_scenario_corpus
from test_workflow import make_spec


CORPUS_ROOT = Path(__file__).parents[1] / "scenarios/frontier-bank/phishing"
EXPECTED_INVESTIGATION = {
    "frontier-phishing-bec-pending-001": {
        ("payment_lookup", "payment-bec-pending-001"),
        ("supplier_lookup", "northstar-clearing.example.invalid"),
    },
    "frontier-phishing-bec-sent-001": {
        ("payment_lookup", "payment-bec-sent-001"), ("supplier_lookup", "example.invalid"),
    },
    "frontier-phishing-credential-001": {
        ("mailbox_profile_lookup", "user-credential-001"),
        ("message_containment_scope_lookup", "message-credential-001"),
    },
    "frontier-phishing-malware-001": set(),
    "frontier-phishing-legitimate-001": {
        ("supplier_lookup", "trusted-clearing.example.invalid"),
        ("mailbox_profile_lookup", "user-legitimate-001"),
        ("message_containment_scope_lookup", "message-legitimate-001"),
    },
    "frontier-phishing-undetermined-001": set(),
    "frontier-phishing-multibranch-001": {("payment_lookup", "payment-multi-001")},
    "frontier-phishing-cloud-privileged-001": {
        ("audit_log_lookup", "user-cloud-001"),
        ("mailbox_profile_lookup", "user-cloud-001"),
        ("message_containment_scope_lookup", "message-cloud-001"),
    },
}


class PhishingInvestigationTest(unittest.TestCase):
    def test_mailbox_profile_lookup_uses_only_an_explicit_message_recipient(self):
        scenario = load_scenario_corpus(CORPUS_ROOT).select(
            scenario_ids=("frontier-phishing-credential-001",)
        )[0].scenario
        message = next(event for event in scenario.case.events
                       if event.event_type == "message_received")
        case = replace(
            scenario.case,
            events=(replace(
                message, payload={"message_id": "message-exact-001",
                                  "recipient": "mailbox-explicit-001"},
            ),),
            alerts=tuple(replace(alert, event_ids=()) for alert in scenario.case.alerts),
        )

        steps = PhishingInvestigationPlanner().plan(InvestigationContext(case, {}))

        self.assertEqual(
            [(step.operation, step.target) for step in steps],
            [
                ("mailbox_profile_lookup", "mailbox-explicit-001"),
                ("message_containment_scope_lookup", "message-exact-001"),
            ],
        )

        without_recipient = replace(
            case,
            events=(replace(message, payload={"message_id": "message-exact-001"}),),
        )
        self.assertEqual(
            PhishingInvestigationPlanner().plan(InvestigationContext(without_recipient, {})),
            (),
        )

    def test_corpus_investigation_preserves_defaults_and_precedes_each_api_decision(self):
        defaults = DefaultEnrichmentPlanner()
        layers = (InvestigationLayer("phishing", PhishingInvestigationPlanner(), 12),)
        for entry in load_scenario_corpus(CORPUS_ROOT).entries:
            scenario = entry.scenario
            default_steps = defaults.plan(scenario.case)
            default_keys = {(step.operation, step.target) for step in default_steps}
            deeper_keys = EXPECTED_INVESTIGATION[scenario.scenario_id]
            for arm in ExperimentArm:
                if arm is ExperimentArm.LLM_ONLY:
                    continue
                with self.subTest(scenario=scenario.scenario_id, arm=arm):
                    harness = make_harness(arm, scenario)
                    harness.policy.plan = defaults.plan
                    if arm is ExperimentArm.API_ONLY:
                        harness.component = ApiOnlyDecisionComponent(
                            harness.policy, investigation_layers=layers
                        )
                    elif arm is ExperimentArm.API_TYPESAFE:
                        harness.component = ApiTypeSafeDecisionComponent(
                            harness.typesafe, defaults, ReviewQuestions(), harness.policy,
                            harness.component.stage.cost_model, investigation_layers=layers,
                        )
                    else:
                        previous = (harness.component.llm_component
                                    if arm is ExperimentArm.API_LLM_TYPESAFE
                                    else harness.component)
                        component = ApiLlmDecisionComponent(
                            harness.model, defaults, previous.cost_model,
                            investigation_layers=layers,
                        )
                        if arm is ExperimentArm.API_LLM_TYPESAFE:
                            harness.component.llm_component = component
                        else:
                            harness.component = component

                    result = harness.run()

                    self.assertIsNone(result.failure)
                    attempts = result.experiment_run.enrichment_attempts
                    mailbox_attempts = [item for item in attempts
                                        if item.operation == "mailbox_profile_lookup"]
                    self.assertEqual(
                        {(item.operation, item.target) for item in mailbox_attempts},
                        {item for item in deeper_keys
                         if item[0] == "mailbox_profile_lookup"},
                    )
                    for attempt in mailbox_attempts:
                        self.assertIs(attempt.evidence_status, EvidenceStatus.AVAILABLE)
                        self.assertEqual(attempt.response["mailbox_id"], attempt.target)
                        self.assertIn(attempt.response["mailbox_type"], {
                            "user", "shared", "group", "resource", "service", "unknown",
                        })
                        self.assertIn(attempt.response["vip_status"], {
                            "vip", "not_vip", "unknown",
                        })
                        self.assertIn(attempt.response["protection_status"], {
                            "restricted", "unrestricted", "unknown",
                        })
                        self.assertEqual(attempt.response["business_function"],
                                         "ordinary_workforce")
                        expected_privilege = (
                            "privileged"
                            if scenario.scenario_id == "frontier-phishing-cloud-privileged-001"
                            else "not_privileged"
                        )
                        self.assertEqual(
                            attempt.response["privilege_status"], expected_privilege,
                        )
                        self.assertIsInstance(attempt.response["handling_restrictions"], list)
                        self.assertTrue(attempt.response["accountable_owner_id"])
                        self.assertTrue(attempt.response["record_id"])
                    scope_attempts = [item for item in attempts
                                      if item.operation == "message_containment_scope_lookup"]
                    expected_scope_targets = {
                        target for operation, target in deeper_keys
                        if operation == "message_containment_scope_lookup"
                    }
                    self.assertEqual(
                        {item.target for item in scope_attempts}, expected_scope_targets,
                    )
                    for attempt in scope_attempts:
                        self.assertIs(attempt.evidence_status, EvidenceStatus.AVAILABLE)
                        self.assertIs(attempt.response["preview_performed"], True)
                        self.assertEqual(attempt.response["match_count"], 1)
                        self.assertEqual(len(attempt.response["matched_targets"]), 1)
                        self.assertTrue(attempt.response["preservation_record_id"])
                        self.assertTrue(attempt.response["restoration_method"])
                        self.assertTrue(attempt.response["incident_owner_id"])
                        self.assertTrue(attempt.response["verification_method"])
                    self.assertEqual([(item.operation, item.target)
                                      for item in attempts[:len(default_steps)]],
                                     [(step.operation, step.target) for step in default_steps])
                    self.assertEqual({(item.operation, item.target)
                                      for item in attempts[len(default_steps):]}, deeper_keys)
                    self.assertEqual(len(attempts), len(default_keys | deeper_keys))
                    self.assertEqual(result.cost.unknown_charge_count,
                                     sum(item.cost_usd is None for item in attempts))
                    spans = result.stage_spans
                    planning = spans[len(default_steps)]
                    self.assertEqual((planning.kind, planning.duration_ms),
                                     ("enrichment_planning", 12))
                    enrichment_end = sum(item.simulated_latency_ms for item in attempts) + 12
                    self.assertEqual(spans[len(attempts) + 1].start_offset_ms, enrichment_end)
                    states = ([request.input for request in harness.model.calls]
                              + [request.state for request in harness.typesafe.calls])
                    for state in states:
                        self.assertEqual(
                            {item["attempt_id"] for item in state["enrichment"].values()},
                            {item.attempt_id for item in attempts},
                        )
                        self.assertNotIn("ground_truth", state)
                    if arm is ExperimentArm.API_ONLY:
                        self.assertEqual(set(harness.policy.calls[0].evidence_by_step),
                                         {span.stage_id.removeprefix("enrichment-")
                                          for span in spans if span.kind == "enrichment"})

    def test_evidence_routes_require_available_results_from_the_expected_provider(self):
        corpus = load_scenario_corpus(CORPUS_ROOT)
        planner = PhishingInvestigationPlanner()
        for scenario_id, operation, expected in (
            ("frontier-phishing-bec-pending-001", "domain_lookup",
             {("supplier_lookup", "northstar-clearing.example.invalid")}),
            ("frontier-phishing-cloud-privileged-001", "user_lookup",
             {("audit_log_lookup", "user-cloud-001")}),
        ):
            scenario = corpus.select(scenario_ids=(scenario_id,))[0].scenario
            result = run_precomputed_enrichment(
                ExperimentInput(make_spec(scenario), scenario),
                DefaultEnrichmentPlanner().plan(scenario.case),
            )
            evidence = next(item for item in result.attempts if item.operation == operation)
            case = replace(
                scenario.case, events=(),
                alerts=tuple(replace(alert, event_ids=(), alert_type="unrelated", tags=())
                             for alert in scenario.case.alerts),
            )
            for status in EvidenceStatus:
                with self.subTest(scenario=scenario_id, status=status):
                    steps = planner.plan(InvestigationContext(
                        case, {"evidence": replace(evidence, evidence_status=status)}
                    ))
                    self.assertEqual({(step.operation, step.target) for step in steps},
                                     expected if status is EvidenceStatus.AVAILABLE else set())
            self.assertEqual(planner.plan(InvestigationContext(
                case, {"evidence": replace(evidence, provider="unrelated-provider")}
            )), ())


if __name__ == "__main__":
    unittest.main()
