"""Verify evidence handoff, lookup reuse, and accounting across layers."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from soc_demo.domain import CacheMode, EvidenceStatus
from soc_demo.enrichment_plan import (
    EnrichmentStep,
    InvestigationLayer,
    run_precomputed_enrichment,
)
from soc_demo.errors import WorkflowError
from soc_demo.experiment import ExperimentInput
from test_workflow import TIMESTAMP, make_configuration, make_scenario, make_spec


class InvestigationLayersTest(unittest.TestCase):
    def test_layers_share_evidence_clock_and_cost_without_requerying_existing_results(self):
        scenario = make_scenario()
        base = scenario.enrichment_fixtures[0]
        fixtures = (
            base,
            replace(base, fixture_id="missing", target="missing", response=None,
                    evidence_status=EvidenceStatus.MISSING, modeled_latency_ms=45, cost_usd=None),
            replace(base, fixture_id="first", target="first", response={"next_target": "second"},
                    modeled_latency_ms=35, cost_usd=0.02),
            replace(base, fixture_id="second", target="second", modeled_latency_ms=15,
                    cost_usd=0.03),
        )
        scenario = replace(scenario, enrichment_fixtures=fixtures)
        initial, missing, first, second = (
            EnrichmentStep(item.fixture_id, item.provider, item.operation, item.target)
            for item in fixtures
        )
        seed = run_precomputed_enrichment(
            ExperimentInput(make_spec(scenario), scenario), (initial,)
        ).attempts
        for warm in (False, True):
            with self.subTest(warm=warm):
                contexts = []

                def first_plan(context):
                    contexts.append(context)
                    self.assertEqual(set(context.evidence_by_step), {initial.step_id, "missing"})
                    context.case.events[0].payload["changed"] = True
                    context.evidence_by_step[initial.step_id].response["reputation"] = "changed"
                    return initial, replace(initial, step_id="alias"), missing, first

                def second_plan(context):
                    contexts.append(context)
                    self.assertNotIn("changed", context.case.events[0].payload)
                    self.assertEqual(context.evidence_by_step[initial.step_id].response,
                                     base.response)
                    target = context.evidence_by_step["first"].response["next_target"]
                    self.assertEqual(target, second.target)
                    return replace(second, target=target), missing

                configuration = replace(
                    make_configuration(), cache_mode=CacheMode.WARM if warm else CacheMode.COLD
                )
                spec = make_spec(scenario, configuration=configuration,
                                 cache_seed=seed if warm else ())
                result = run_precomputed_enrichment(
                    ExperimentInput(spec, scenario), (initial, missing), investigation_layers=(
                        InvestigationLayer("first", Mock(plan=first_plan), 7),
                        InvestigationLayer("second", Mock(plan=second_plan), 11),
                    ),
                )

                self.assertEqual(len(contexts), 2)
                self.assertEqual(len(result.attempts), 4)
                self.assertEqual(result.evidence_by_step["alias"], result.attempts[0])
                self.assertEqual(result.evidence_by_step["missing"], result.attempts[1])
                self.assertEqual(result.attempts[0].cache_hit, warm)
                self.assertEqual(result.cost.enrichment_cost_usd, "0.05" if warm else "0.06")
                self.assertEqual(result.cost.unknown_charge_count, 1)
                self.assertEqual(result.completion_offset_ms, 118 if warm else 188)
                self.assertEqual([span.kind for span in result.stage_spans], [
                    "enrichment", "enrichment", "enrichment_planning", "enrichment",
                    "enrichment_planning", "enrichment",
                ])
                for previous, span in zip(result.stage_spans, result.stage_spans[1:]):
                    self.assertEqual(span.start_offset_ms, previous.end_offset_ms)
                for span in result.stage_spans:
                    if span.kind == "enrichment":
                        attempt = next(item for item in result.attempts
                                       if item.attempt_id in span.record_ids)
                        self.assertEqual(datetime.fromisoformat(attempt.attempted_at),
                                         datetime.fromisoformat(TIMESTAMP)
                                         + timedelta(milliseconds=span.start_offset_ms))
                self.assertNotIn("changed", scenario.case.events[0].payload)

    def test_conflicting_identifiers_cannot_replace_evidence_or_bypass_fixture_matching(self):
        scenario = make_scenario()
        fixture = scenario.enrichment_fixtures[0]
        step = EnrichmentStep("initial", fixture.provider, fixture.operation, fixture.target)
        experiment_input = ExperimentInput(make_spec(scenario), scenario)
        for invalid, message in (
            (replace(step, target="other-target"), "step ID conflicts"),
            (replace(step, step_id="alias", fixture_id="wrong-fixture"), "fixture ID conflicts"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(WorkflowError, message):
                run_precomputed_enrichment(experiment_input, (step,), investigation_layers=(
                    InvestigationLayer("conflict", Mock(plan=Mock(return_value=(invalid,))), 1),
                ))
        layer = InvestigationLayer("duplicate", Mock(plan=Mock(return_value=())), 1)
        with patch("soc_demo.enrichment_plan.MockEnrichmentProvider") as provider:
            with self.assertRaisesRegex(WorkflowError, "layers must have unique IDs"):
                run_precomputed_enrichment(experiment_input, (step,),
                                           investigation_layers=(layer, layer))
            provider.assert_not_called()


if __name__ == "__main__":
    unittest.main()
