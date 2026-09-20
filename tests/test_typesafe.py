import unittest
from dataclasses import replace

from soc_demo.domain import RunMode
from soc_demo.llm_decision import timestamp_at
from soc_demo.models import HttpJsonResponse
from soc_demo.typesafe import (
    ChoiceAnswer,
    ChoiceQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    ScriptedTypeSafeClient,
    TypeSafeClientConfig,
    TypeSafeError,
    TypeSafeRequest,
    TypeSafeResponse,
    TypeSafeSystemOneClient,
    TypeSafeProviderError,
    TypeSafeUsage,
)
from soc_demo.provider_calls import record_provider_call


TIMESTAMP = "2026-09-18T12:00:00+00:00"


class RecordingTransport:
    def __init__(self, response: HttpJsonResponse) -> None:
        self.response = response
        self.calls = []

    def post(self, url, headers, payload, timeout_seconds):
        self.calls.append((url, dict(headers), payload, timeout_seconds))
        return self.response


def make_request() -> TypeSafeRequest:
    return TypeSafeRequest(
        run_id="run-1",
        call_id="typesafe-1",
        model="jev-latest",
        state={"case_id": "case-1", "alert": "synthetic"},
        questions={
            "is_malicious": NoulQuestion(
                "Does the evidence indicate malicious activity?"
            ),
            "route": ChoiceQuestion(
                "Which team should handle this case?",
                {"soc": "Security operations", "cloud": "Cloud security"},
            ),
            "risk": ScoreQuestion(
                "How risky is the proposed response?",
                ("Low", "Medium", "High"),
            ),
        },
        requested_at=TIMESTAMP,
    )


def make_response() -> TypeSafeResponse:
    return TypeSafeResponse(
        call_id="typesafe-1",
        response_id="typesafe-response-1",
        model="jev-latest",
        answers={
            "is_malicious": NoulAnswer(0.92),
            "route": ChoiceAnswer(
                "soc",
                {"soc": 0.85, "cloud": 0.15},
                0.7,
            ),
            "risk": ScoreAnswer(
                1.8,
                {"0": "Low", "1": "Medium", "2": "High"},
                {"0": 0.05, "1": 0.1, "2": 0.85},
                0.8,
            ),
        },
        usage=TypeSafeUsage(input_tokens=100, output_tokens=25),
        received_at=TIMESTAMP,
    )


class TypeSafeTest(unittest.TestCase):
    def test_http_client_serializes_questions_and_normalizes_answers(self) -> None:
        transport = RecordingTransport(
            HttpJsonResponse(
                200,
                {
                    "id": "typesafe-response-1",
                    "model": "jev-latest",
                    "answers": {
                        "is_malicious": {"type": "noul", "noul": 0.92},
                        "route": {
                            "type": "choice",
                            "choice": "soc",
                            "probabilities": {"soc": 0.85, "cloud": 0.15},
                            "confidence": 0.7,
                        },
                        "risk": {
                            "type": "score",
                            "score": 1.8,
                            "legend": {"0": "Low", "1": "Medium", "2": "High"},
                            "probabilities": {"0": 0.05, "1": 0.1, "2": 0.85},
                            "confidence": 0.8,
                        },
                    },
                    "usage": {"input_tokens": 100, "output_tokens": 25},
                },
            )
        )
        client = TypeSafeSystemOneClient(
            TypeSafeClientConfig(api_key="secret"),
            transport,
        )

        response = client.evaluate(make_request())

        self.assertEqual(response.response_id, "typesafe-response-1")
        self.assertIsInstance(response.answers["is_malicious"], NoulAnswer)
        self.assertIsInstance(response.answers["route"], ChoiceAnswer)
        self.assertIsInstance(response.answers["risk"], ScoreAnswer)
        self.assertEqual(response.usage.input_tokens, 100)
        self.assertIsNotNone(response.actual_latency_ms)
        url, headers, payload, timeout_seconds = transport.calls[0]
        self.assertEqual(url, "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(headers["Authorization"], "Bearer secret")
        self.assertEqual(payload["model"], "jev-latest")
        self.assertEqual(payload["questions"]["route"]["type"], "choice")
        self.assertEqual(payload["questions"]["risk"]["criteria"], ["Low", "Medium", "High"])
        self.assertEqual(timeout_seconds, 60.0)

    def test_response_questions_must_match_request(self) -> None:
        transport = RecordingTransport(
            HttpJsonResponse(
                200,
                {
                    "model": "jev-latest",
                    "answers": {"unexpected": {"type": "noul", "noul": 0.5}},
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
        )

        with self.assertRaisesRegex(TypeSafeError, "must match"):
            TypeSafeSystemOneClient(
                TypeSafeClientConfig(api_key="secret"),
                transport,
            ).evaluate(make_request())

    def test_http_errors_do_not_echo_the_api_key(self) -> None:
        transport = RecordingTransport(HttpJsonResponse(429, {"error": "rate limited"}))

        with self.assertRaisesRegex(TypeSafeError, "HTTP 429") as error:
            TypeSafeSystemOneClient(
                TypeSafeClientConfig(api_key="secret"),
                transport,
            ).evaluate(make_request())

        self.assertNotIn("secret", str(error.exception))

    def test_token_limit_error_is_recorded_without_provider_payload(self) -> None:
        transport = RecordingTransport(
            HttpJsonResponse(
                400,
                {
                    "detail": (
                        '{"error_type":"max_tokens_exceeded",'
                        '"message":"private provider response"}'
                    ),
                },
            )
        )
        client = TypeSafeSystemOneClient(
            TypeSafeClientConfig(api_key="secret"),
            transport,
        )
        request = make_request()

        result = record_provider_call(
            request,
            client.evaluate,
            lambda response: (0, False),
            lambda response: None,
            RunMode.LIVE,
            0,
        )

        self.assertIsNone(result.response)
        self.assertEqual(result.failure.code, "provider_max_tokens_exceeded")
        self.assertEqual(result.failure.exception_type, "TypeSafeProviderError")
        self.assertNotIn("private provider response", str(result.failure))
        self.assertNotIn("secret", str(result.failure))

    def test_live_recording_maps_wall_clock_response_to_request_timeline(self) -> None:
        request = make_request()
        wall_clock_response = replace(
            make_response(),
            received_at="2040-01-01T00:00:00+00:00",
            actual_latency_ms=17,
        )
        client = ScriptedTypeSafeClient({request.call_id: wall_clock_response})

        result = record_provider_call(
            request,
            client.evaluate,
            lambda response: (0, False),
            lambda response: None,
            RunMode.LIVE,
            0,
        )

        self.assertEqual(
            result.response.received_at,
            timestamp_at(request.requested_at, 17),
        )
        self.assertEqual(result.response.actual_latency_ms, 17)
        self.assertEqual(result.stage_span.duration_ms, 17)

    def test_scripted_client_returns_copies(self) -> None:
        response = make_response()
        client = ScriptedTypeSafeClient({"typesafe-1": response})
        request = make_request()

        first = client.evaluate(request)
        request.state["case_id"] = "changed"
        second = client.evaluate(request)

        self.assertEqual(first, second)
        self.assertEqual(len(client.calls), 2)

    def test_environment_configuration_uses_jev_default(self) -> None:
        config = TypeSafeClientConfig.from_env({"TYPESAFE_API_KEY": "secret"})

        self.assertEqual(config.model, "jev-latest")
        with self.assertRaisesRegex(TypeSafeError, "TYPESAFE_API_KEY"):
            TypeSafeClientConfig.from_env({})

    def test_questions_require_typed_criteria(self) -> None:
        with self.assertRaisesRegex(TypeSafeError, "at least two"):
            ScoreQuestion("Rate the case.", ("Low",))


if __name__ == "__main__":
    unittest.main()
