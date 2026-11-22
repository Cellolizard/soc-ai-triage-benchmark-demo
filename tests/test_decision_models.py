import unittest
from dataclasses import replace

from soc_demo import decision_models as dm


class DecisionRecordTest(unittest.TestCase):
    def setUp(self):
        self.request = dm.DecisionRequest(
            run_id="run",
            call_id="local",
            requested_at="2026-11-06T00:00:00Z",
            service=dm.DecisionService.TYPESAFE_SYSTEMONE,
            requested_model="alias",
            state={"evidence": ["original"]},
            questions={"route": dm.ChoiceQuestion("Route?", {"a": "First", "b": "Second"})},
        )
        self.response = dm.DecisionResponse(
            call_id="local",
            service=self.request.service,
            requested_model="alias",
            received_at=self.request.requested_at,
            reported_model="resolved",
            answers={"route": dm.ChoiceAnswer("a", {"a": 0.8, "b": 0.2}, 0.6)},
        )

    def test_correlates_local_binding_and_exact_question_and_option_sets(self):
        dm.validate_decision_response(self.response, self.request)
        for changes in (
            {"call_id": "other"},
            {"requested_model": "resolved"},
            {"service": dm.DecisionService.GOOGLE_DECISIONS},
            {"answers": {"other": self.response.answers["route"]}},
            {"answers": {"route": dm.NoulAnswer(0.8)}},
            {"answers": {"route": dm.ChoiceAnswer("a", {"a": 0.8, "c": 0.2}, 0.6)}},
        ):
            with self.subTest(changes=changes), self.assertRaises(dm.DecisionError):
                dm.validate_decision_response(replace(self.response, **changes), self.request)

    def test_rejects_untyped_arguments_before_reading_binding_fields(self):
        for invalid in (None, {"call_id": "local"}, object()):
            for response, request in ((invalid, self.request), (self.response, invalid)):
                with (
                    self.subTest(response=response, request=request),
                    self.assertRaises(dm.DecisionError),
                ):
                    dm.validate_decision_response(response, request)

    def test_google_output_token_contract_applies_to_injected_client_results(self):
        request = replace(self.request, service=dm.DecisionService.GOOGLE_DECISIONS)
        base = replace(
            self.response,
            service=request.service,
            answers={
                "route": dm.ChoiceAnswer("a", {"a": 0.8, "b": 0.2}, 0.8),
            },
        )
        for count in (None, 0):
            response = replace(base, usage=dm.DecisionUsage(output_tokens=count))
            dm.validate_decision_response(response, request)
            self.assertEqual(response.usage.output_tokens, count)
        response = replace(base, usage=dm.DecisionUsage(output_tokens=1))
        with self.assertRaises(dm.DecisionError):
            dm.validate_decision_response(response, request)

    def test_snapshots_inputs_at_construction(self):
        state = {"evidence": ["original"]}
        options = {"a": "First", "b": "Second"}
        questions = {"q": dm.ChoiceQuestion("?", options)}
        request = replace(self.request, state=state, questions=questions)
        state["evidence"].clear()
        options.clear()
        self.assertEqual(request.state, {"evidence": ["original"]})
        self.assertEqual(set(request.questions["q"].criteria), {"a", "b"})

    def test_rejects_invalid_distribution_and_usage(self):
        for probabilities in ({"a": 0.5}, {"a": True, "b": 0}, {"a": float("nan"), "b": 1}):
            with self.subTest(probabilities=probabilities), self.assertRaises(dm.DecisionError):
                dm.ChoiceAnswer("a", probabilities, 0.5)
        for usage in (
            {"input_tokens": -1},
            {"output_tokens": False},
            {"input_tokens_by_modality": {"text": 0.5}},
        ):
            with self.subTest(usage=usage), self.assertRaises(dm.DecisionError):
                dm.DecisionUsage(**usage)
