"""Define stable identity for cloud workload network proposals."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping


CLOUD_WORKLOAD_RESPONSE_VERSION = "cloud-workload-response-planner-v1"


def cloud_network_plan_digest(payload: Mapping[str, object]) -> str:
    """Return the canonical content digest for a reviewed network plan."""
    content = {key: value for key, value in payload.items() if key != "plan_digest"}
    serialized = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def cloud_workload_proposal_id(
    case_id: str,
    target: str,
    instance_id: str,
    plan_payload: Mapping[str, object] | None,
) -> str:
    """Return a deterministic identifier bound to a VM incarnation and plan."""
    plan_digest = (
        cloud_network_plan_digest(plan_payload) if plan_payload is not None else "unplanned"
    )
    digest = hashlib.sha256(
        f"{case_id}\0{target}\0{instance_id}\0{plan_digest}".encode("utf-8")
    ).hexdigest()[:20]
    return f"proposal-restrict-cloud-network-{digest}"
