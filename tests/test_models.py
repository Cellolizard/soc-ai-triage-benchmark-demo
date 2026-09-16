import unittest

from soc_demo.gemini import (
    GeminiClientConfig,
    GeminiInteractionClient,
)
from soc_demo.models import (
    HttpJsonResponse,
    ModelError,
    ModelRequest,
    ModelResponse,
    ModelResponseStatus,
    ModelUsage,
    ToolCall,
    ToolDefinition,
    normalize_json_output,
)
from soc_demo.scripted import ScriptedModelClient


TIMESTAMP = "2026-09-17T12:00:00+00:00"
SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["allow", "block"]},
        "confidence": {"type": "number"},
    },
    "required": ["decision", "confidence"],
    "additionalProperties": False,
}


class RecordingTransport:
    def __init__(self, response: HttpJsonResponse) -> None:
        self.response = response
        self.calls = []

    def post(self, url, headers, payload, timeout_seconds):
        self.calls.append((url, dict(headers), payload, timeout_seconds))
        return self.response


def make_request() -> ModelRequest:
    return ModelRequest(
        run_id="run-1",
        call_id="call-1",
        provider="google",
        model="gemini-test",
        input={"case_id": "case-1", "alert": "synthetic"},
        requested_at=TIMESTAMP,
        system_instruction="Return only the requested decision.",
        response_schema=SCHEMA,
        tools=(
            ToolDefinition(
                name="lookup_identity",
                description="Look up a synthetic identity.",
                parameters={
                    "type": "object",
                    "properties": {"user": {"type": "string"}},
                    "required": ["user"],
                },
            ),
        ),
    )


class ModelsTest(unittest.TestCase):
    def test_gemini_interactions_payload_and_response_are_normalized(self) -> None:
        transport = RecordingTransport(
            HttpJsonResponse(
                200,
                {
                    "id": "interaction-1",
                    "model": "gemini-test",
                    "status": "completed",
                    "steps": [
                        {
                            "type": "model_output",
                            "content": [
                                {
                                    "type": "text",
                                    "text": '{"decision":"block","confidence":0.9}',
                                }
                            ],
                        }
                    ],
                    "usage": {
                        "total_input_tokens": 10,
                        "total_output_tokens": 5,
                        "total_thought_tokens": 2,
                        "total_tool_use_tokens": 0,
                        "total_cached_tokens": 1,
                        "total_tokens": 18,
                    },
                },
            )
        )
        client = GeminiInteractionClient(
            GeminiClientConfig(api_key="secret", model="gemini-test"),
            transport,
        )

        response = client.generate(make_request())

        self.assertEqual(response.status, ModelResponseStatus.COMPLETED)
        self.assertEqual(response.response_id, "interaction-1")
        self.assertEqual(response.normalized_output.value["decision"], "block")
        self.assertEqual(response.usage.total_tokens, 18)
        self.assertIsNotNone(response.actual_latency_ms)
        self.assertEqual(len(transport.calls), 1)
        url, headers, payload, timeout_seconds = transport.calls[0]
        self.assertEqual(url, "https://generativelanguage.googleapis.com/v1beta/interactions")
        self.assertEqual(headers["x-goog-api-key"], "secret")
        self.assertEqual(payload["model"], "gemini-test")
        self.assertFalse(payload["store"])
        self.assertEqual(payload["response_format"]["mime_type"], "application/json")
        self.assertEqual(payload["tools"][0]["name"], "lookup_identity")
        self.assertEqual(timeout_seconds, 60.0)

    def test_function_call_response_is_preserved_without_structured_output(self) -> None:
        transport = RecordingTransport(
            HttpJsonResponse(
                200,
                {
                    "id": "interaction-2",
                    "model": "gemini-test",
                    "status": "requires_action",
                    "steps": [
                        {
                            "type": "function_call",
                            "id": "tool-call-1",
                            "name": "lookup_identity",
                            "arguments": {"user": "alice"},
                        }
                    ],
                    "usage": {},
                },
            )
        )
        request = make_request()
        request = ModelRequest(
            run_id=request.run_id,
            call_id=request.call_id,
            provider=request.provider,
            model=request.model,
            input=request.input,
            requested_at=request.requested_at,
            tools=request.tools,
        )

        response = GeminiInteractionClient(
            GeminiClientConfig(api_key="secret"), transport
        ).generate(request)

        self.assertEqual(response.status, ModelResponseStatus.REQUIRES_ACTION)
        self.assertEqual(
            response.tool_calls,
            (ToolCall("tool-call-1", "lookup_identity", {"user": "alice"}),),
        )
        self.assertIsNone(response.normalized_output)

    def test_invalid_structured_output_fails_closed(self) -> None:
        with self.assertRaisesRegex(ModelError, "unknown fields"):
            normalize_json_output(
                '{"decision":"block","confidence":0.9,"extra":true}',
                SCHEMA,
            )

    def test_http_errors_do_not_echo_the_api_key(self) -> None:
        transport = RecordingTransport(HttpJsonResponse(429, {"error": "rate limited"}))
        client = GeminiInteractionClient(GeminiClientConfig(api_key="secret"), transport)

        with self.assertRaisesRegex(ModelError, "HTTP 429") as error:
            client.generate(make_request())

        self.assertNotIn("secret", str(error.exception))

    def test_scripted_client_is_deterministic_and_copies_requests(self) -> None:
        response = ModelResponse(
            call_id="call-1",
            response_id="response-1",
            provider="google",
            model="gemini-test",
            status=ModelResponseStatus.COMPLETED,
            output_text='{"decision":"block"}',
            normalized_output=None,
            tool_calls=(),
            usage=ModelUsage(total_tokens=3),
            received_at=TIMESTAMP,
            simulated_latency_ms=25,
        )
        client = ScriptedModelClient({"call-1": response})
        request = make_request()

        first = client.generate(request)
        request.input["case_id"] = "mutated-after-call"
        second = client.generate(request)

        self.assertEqual(first, second)
        self.assertEqual(len(client.calls), 2)
        with self.assertRaisesRegex(ModelError, "no scripted response"):
            client.generate(
                ModelRequest(
                    run_id="run-1",
                    call_id="missing",
                    provider="google",
                    model="gemini-test",
                    input="test",
                    requested_at=TIMESTAMP,
                )
            )

    def test_environment_configuration_requires_key_and_model(self) -> None:
        config = GeminiClientConfig.from_env(
            {
                "GEMINI_API_KEY": "secret",
                "GEMINI_MODEL": "gemini-test",
            }
        )

        self.assertEqual(config.model, "gemini-test")
        with self.assertRaisesRegex(ModelError, "GEMINI_MODEL"):
            GeminiClientConfig.from_env({"GEMINI_API_KEY": "secret"})


if __name__ == "__main__":
    unittest.main()
