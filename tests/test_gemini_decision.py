import json
import traceback
import unittest
from dataclasses import replace

from soc_demo import decision_models as dm
from soc_demo.domain import to_dict
from soc_demo.gemini_decision import GeminiDecisionClient, GeminiDecisionConfig
from soc_demo.models import HttpJsonResponse
from soc_demo.typesafe import TypeSafeClientConfig, TypeSafeSystemOneClient
from soc_demo.typesafe_decision_adapter import TypeSafeDecisionAdapter


class Transport:
    def __init__(self, body=None, status=200, error=None):
        self.calls = []
        self.body, self.status, self.error = body, status, error

    def post(self, url, headers, payload, timeout_seconds):
        self.calls.append((url, headers, payload, timeout_seconds))
        if self.error:
            raise self.error
        return HttpJsonResponse(self.status, self.body)


def request():
    return dm.DecisionRequest(
        run_id="run",
        call_id="local-7",
        requested_at="2026-11-06T00:00:00Z",
        service=dm.DecisionService.GOOGLE_DECISIONS,
        requested_model="gemini-decision-eap",
        state={"sop": {"markdown": "α\n" * 2400, "references": ["policy §2"]}},
        questions={
            "scope": dm.NoulQuestion("In scope?", true_description="Covered"),
            "route": dm.ChoiceQuestion("Which queue?", {"soc": "", "ops": "Operations"}),
            "risk": dm.ScoreQuestion("Grade impact.", ("Low", "High")),
        },
    )


def answers():
    return {
        "risk": {
            "type": "score",
            "score": 0.25,
            "confidence": 0.75,
            "probabilities": {"0": 0.75, "1": 0.25},
            "legend": {"0": "Low", "1": "High"},
        },
        "route": {
            "type": "choice",
            "choice": "soc",
            "confidence": 0.8,
            "probabilities": {"soc": 0.8, "ops": 0.2},
        },
        "scope": {"type": "noul", "noul": 0.02, "confidence": 0.98},
    }


class GeminiDecisionTest(unittest.TestCase):
    def setUp(self):
        self.config = GeminiDecisionConfig.from_env(
            {
                "GEMINI_API_KEY": "fixture-secret",
                "GEMINI_MODEL": "generation-only",
            }
        )
        self.request = request()

    def test_native_wire_keeps_full_state_and_actual_metadata(self):
        wire = Transport(
            {
                "answers": answers(),
                "usage": {
                    "total_input_tokens": 83,
                    "total_output_tokens": 0,
                    "total_tokens": 83,
                    "input_tokens_by_modality": [{"modality": "text", "tokens": 83}],
                },
            }
        )
        response = GeminiDecisionClient(self.config, wire).evaluate(self.request)
        ((url, headers, payload, timeout),) = wire.calls
        self.assertEqual(url, "https://generativelanguage.googleapis.com/v1beta/decisions")
        self.assertEqual(headers["x-goog-api-key"], "fixture-secret")
        self.assertNotIn("Authorization", headers)
        self.assertEqual(timeout, self.config.timeout_seconds)
        self.assertEqual(set(payload), {"model", "input", "questions"})
        self.assertEqual(payload["model"], self.request.requested_model)
        self.assertEqual(json.loads(payload["input"]), self.request.state)
        self.assertEqual(
            payload["questions"],
            {
                "scope": {
                    "type": "noul",
                    "instructions": "In scope?",
                    "criteria": {"true_description": "Covered"},
                },
                "route": {
                    "type": "choice",
                    "instructions": "Which queue?",
                    "criteria": {"soc": "", "ops": "Operations"},
                },
                "risk": {
                    "type": "score",
                    "instructions": "Grade impact.",
                    "criteria": ["Low", "High"],
                },
            },
        )
        self.assertEqual(response.call_id, "local-7")
        self.assertIsNone(response.provider_response_id)
        self.assertIsNone(response.reported_model)
        self.assertEqual(response.answers["scope"], dm.NoulAnswer(0.02, 0.98))
        self.assertEqual(response.answers["risk"].score, 0.25)
        self.assertEqual(response.usage, dm.DecisionUsage(83, 0, 83, {"text": 83}))

    def test_snapshot_contains_typed_fields_only(self):
        body = {"answers": answers(), "private_debug": "sensitive-provider-body"}
        response = GeminiDecisionClient(self.config, Transport(body)).evaluate(self.request)
        snapshot = to_dict(response)
        self.assertEqual(snapshot["service"], "google_decisions")
        self.assertEqual(snapshot["answers"]["scope"]["type"], "noul")
        self.assertEqual(snapshot["answers"]["scope"]["confidence"], 0.98)
        serialized = json.dumps(snapshot)
        for private in ("fixture-secret", "sensitive-provider-body", "raw_response", "headers"):
            self.assertNotIn(private, serialized)

    def test_preserves_rounded_rubric_as_reported(self):
        req = replace(
            self.request,
            questions={
                "impact": dm.ScoreQuestion("Grade impact.", ("Low", "Medium", "High")),
            },
        )
        reported = {
            "type": "score",
            "score": 1.12,
            "confidence": 0.83,
            "legend": {"0": "Low", "1": "Medium", "2": "High"},
            "probabilities": {"0": 0.03, "1": 0.83, "2": 0.15},
        }
        result = GeminiDecisionClient(
            self.config, Transport({"answers": {"impact": reported}})
        ).evaluate(req)
        self.assertEqual(to_dict(result.answers["impact"]), reported)

    def test_missing_and_partial_metadata(self):
        for extra, expected in (
            ({}, None),
            ({"usage": {"total_input_tokens": 0}}, dm.DecisionUsage(input_tokens=0)),
        ):
            response = GeminiDecisionClient(
                self.config,
                Transport(
                    {
                        "answers": answers(),
                        "id": "remote",
                        "model": "reported",
                        **extra,
                    }
                ),
            ).evaluate(self.request)
            self.assertEqual(response.usage, expected)
            self.assertEqual(
                (response.provider_response_id, response.reported_model), ("remote", "reported")
            )

    def test_invalid_binding_or_google_question_is_rejected_before_post(self):
        wire = Transport()
        client = GeminiDecisionClient(self.config, wire)
        for changes in (
            {"requested_model": "generation-only"},
            {"service": dm.DecisionService.TYPESAFE_SYSTEMONE},
            {"questions": {"bad.key": dm.NoulQuestion("Q?")}},
            {"questions": {"q": dm.ChoiceQuestion("Q?", {"a": "", " b": ""})}},
        ):
            with self.subTest(changes=changes), self.assertRaises(dm.DecisionError):
                client.evaluate(replace(self.request, **changes))
        self.assertEqual(wire.calls, [])

    def test_invalid_native_answers_and_usage(self):
        for key, change in (
            ("scope", {"noul": 0}),
            ("scope", {"confidence": None}),
            ("scope", {"confidence": 0.02}),
            ("route", {"choice": "ops"}),
            ("risk", {"legend": {"0": "X", "1": "Y"}}),
            ("risk", {"score": 0.75}),
        ):
            body = answers()
            body[key].update(change)
            with self.subTest(change=change), self.assertRaises(dm.DecisionError):
                client = GeminiDecisionClient(self.config, Transport({"answers": body}))
                client.evaluate(self.request)
        for usage in (
            {"total_output_tokens": 1},
            {"input_tokens_by_modality": [{"modality": "text"}]},
        ):
            with self.subTest(usage=usage), self.assertRaises(dm.DecisionError):
                GeminiDecisionClient(
                    self.config,
                    Transport(
                        {
                            "answers": answers(),
                            "usage": usage,
                        }
                    ),
                ).evaluate(self.request)

    def test_failures_are_terminal_and_sanitized(self):
        for wire, code in (
            (
                Transport({"error": {"code": "safety", "message": "fixture-secret"}}, 400),
                "provider_input_blocked",
            ),
            (Transport({"error": {"code": "fixture-secret"}}, 429), "provider_http_error"),
            (
                Transport({"prompt_feedback": {"block_reason": "blocklist"}}),
                "provider_input_blocked",
            ),
            (Transport(error=TimeoutError("fixture-secret")), "provider_transport_error"),
        ):
            with self.subTest(code=code), self.assertRaises(dm.DecisionError) as caught:
                GeminiDecisionClient(self.config, wire).evaluate(self.request)
            self.assertEqual(len(wire.calls), 1)
            self.assertEqual(caught.exception.failure_code, code)
            formatted = "".join(traceback.format_exception(caught.exception))
            self.assertNotIn("fixture-secret", formatted)

    def test_decision_config_uses_independent_model_and_timeout(self):
        config = GeminiDecisionConfig.from_env(
            {
                "GEMINI_API_KEY": "fixture-secret",
                "GEMINI_DECISION_MODEL": "public-model",
                "GEMINI_DECISION_TIMEOUT_SECONDS": "13",
            }
        )
        self.assertEqual(config.model, "public-model")
        self.assertEqual(config.timeout_seconds, 13)
        self.assertNotIn("fixture-secret", repr(config))


class JevBridgeTest(unittest.TestCase):
    def adapter(self, wire):
        client = TypeSafeSystemOneClient(TypeSafeClientConfig("fake"), wire)
        return TypeSafeDecisionAdapter(client)

    def test_legacy_wire_and_alias_preserve_provider_provenance(self):
        req = replace(
            request(), service=dm.DecisionService.TYPESAFE_SYSTEMONE, requested_model="jev-latest"
        )
        reply = answers()
        reply["route"]["confidence"] = 0.6
        del reply["scope"]["confidence"]
        body = {
            "answers": reply,
            "usage": {"input_tokens": 105, "output_tokens": 4},
            "model": "jev-1.14.0",
        }
        wire = Transport(body)
        adapter = self.adapter(wire)
        result = adapter.evaluate(req)
        ((url, headers, payload, _),) = wire.calls
        self.assertTrue(url.endswith("/v1/systemone"))
        self.assertEqual(headers, {"Authorization": "Bearer fake"})
        self.assertEqual(payload["state"], req.state)
        self.assertEqual(payload["questions"]["scope"]["criteria"], {"true": "Covered"})
        self.assertIsNone(payload["questions"]["route"]["criteria"]["soc"])
        self.assertEqual(result.usage, dm.DecisionUsage(105, 4))
        self.assertEqual(result.requested_model, "jev-latest")
        self.assertEqual(result.reported_model, "jev-1.14.0")
        self.assertIsNone(result.provider_response_id)
        self.assertIsNone(result.answers["scope"].confidence)
        self.assertEqual(result.answers["route"].confidence, 0.6)
        body["id"] = "real-id"
        reply["scope"]["confidence"] = 0.84
        second = adapter.evaluate(req)
        self.assertEqual(second.provider_response_id, "real-id")
        self.assertEqual(second.answers["scope"].confidence, 0.84)

    def test_missing_jev_metadata_preserves_available_counters(self):
        req = replace(
            request(), service=dm.DecisionService.TYPESAFE_SYSTEMONE, requested_model="jev-latest"
        )
        for extra, usage in (
            ({}, None),
            ({"usage": {"input_tokens": 0}}, dm.DecisionUsage(input_tokens=0)),
        ):
            wire = Transport({"answers": answers(), **extra})
            adapter = self.adapter(wire)
            response = adapter.evaluate(req)
            self.assertIsNone(response.reported_model)
            self.assertIsNone(response.provider_response_id)
            self.assertEqual(response.usage, usage)
            self.assertEqual(len(wire.calls), 1)

    def test_full_state_rejection_preserves_only_status_and_known_failure_code(self):
        req = replace(
            request(), service=dm.DecisionService.TYPESAFE_SYSTEMONE, requested_model="jev-latest"
        )
        detail = {"code": "max_tokens_exceeded", "message": "fixture-secret"}
        wire = Transport({"detail": detail}, 400)
        adapter = self.adapter(wire)
        with self.assertRaises(dm.DecisionProviderError) as caught:
            adapter.evaluate(req)
        self.assertEqual(caught.exception.status_code, 400)
        self.assertEqual(caught.exception.failure_code, "provider_max_tokens_exceeded")
        self.assertIsNone(caught.exception.__context__)
        self.assertEqual(len(wire.calls), 1)
        self.assertEqual(wire.calls[0][2]["state"], req.state)
