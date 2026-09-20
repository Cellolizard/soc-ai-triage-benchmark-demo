"""Match Google Cloud resource identifiers across supported API surfaces."""

from __future__ import annotations

import re


_COMPUTE_ENGINE_PATH = re.compile(r"projects/([^/]+)/zones/([^/]+)/instances/([^/]+)\Z")
_CLOUD_ASSET_PREFIX = "//compute.googleapis.com/"
_COMPUTE_ENGINE_LOOKUPS = {"instance_lookup", "network_policy_lookup"}


def cloud_lookup_target_matches(
    provider: str,
    operation: str,
    observed_target: str,
    expected_target: str,
) -> bool:
    """Match exact targets, allowing supported Compute Engine name forms."""
    if provider == "Google Cloud" and operation in _COMPUTE_ENGINE_LOOKUPS:
        return same_compute_engine_instance(observed_target, expected_target)
    return observed_target == expected_target


def same_compute_engine_instance(left: str, right: str) -> bool:
    """Return whether two supported names identify the same Compute Engine VM."""
    left_identity = _compute_engine_identity(left)
    return left_identity is not None and left_identity == _compute_engine_identity(right)


def _compute_engine_identity(value: str) -> tuple[str, str, str] | None:
    if not isinstance(value, str) or not value:
        return None
    path = value[len(_CLOUD_ASSET_PREFIX):] if value.startswith(_CLOUD_ASSET_PREFIX) else value
    match = _COMPUTE_ENGINE_PATH.fullmatch(path)
    if match is None or any(character.isspace() for character in path):
        return None
    return match.groups()
