"""Provide a standard-library JSON HTTP transport."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from typing import Any

from .models import HttpJsonResponse, JsonTransport, ModelError


@dataclass(slots=True)
class UrllibJsonTransport:
    """Send JSON requests with Python's standard library."""

    user_agent: str = "soc-ai-triage-benchmark-demo/0.1"

    def post(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout_seconds: float,
    ) -> HttpJsonResponse:
        """Send a JSON POST request and decode its JSON response."""
        encoded_payload = json.dumps(
            payload,
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        request_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
            **dict(headers),
        }
        request = Request(url, data=encoded_payload, headers=request_headers, method="POST")
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                body = _decode_json_response(response.read())
                return HttpJsonResponse(response.status, body)
        except HTTPError as error:
            body = _decode_json_response(error.read())
            return HttpJsonResponse(error.code, body)
        except URLError as error:
            raise ModelError("JSON request could not reach the provider") from error


def _decode_json_response(body: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelError("provider response was not valid JSON") from error
    if not isinstance(decoded, Mapping):
        raise ModelError("provider response must be a JSON object")
    return dict(decoded)
