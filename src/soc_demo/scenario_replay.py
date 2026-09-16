"""Derive reproducible scenario trial seeds."""

from __future__ import annotations

import hashlib
import json
import random

from .domain import ArtifactRef


def derive_seed(
    base_seed: int,
    scenario_ref: ArtifactRef,
    *,
    replicate: int,
    stream: str,
) -> int:
    """Derive a stable seed for a named scenario stream."""
    if not isinstance(base_seed, int) or isinstance(base_seed, bool) or base_seed < 0:
        raise ValueError("base_seed must be a non-negative integer")
    if not isinstance(replicate, int) or isinstance(replicate, bool) or replicate < 0:
        raise ValueError("replicate must be a non-negative integer")
    if not isinstance(stream, str) or not stream.strip():
        raise ValueError("stream must be a non-empty string")
    material = json.dumps(
        [
            "sha256-json-v1",
            base_seed,
            scenario_ref.artifact_id,
            scenario_ref.version,
            scenario_ref.content_hash,
            replicate,
            stream,
        ],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest(), "big")


def derive_trial_seed(scenario_ref: ArtifactRef, master_seed: int, trial_index: int) -> int:
    """Derive a stable seed for one scenario trial."""
    return derive_seed(
        master_seed,
        scenario_ref,
        replicate=trial_index,
        stream="scenario",
    )


def trial_seeds(scenario_ref: ArtifactRef, master_seed: int, repetitions: int) -> tuple[int, ...]:
    """Return stable seeds for a sequence of scenario trials."""
    if not isinstance(repetitions, int) or isinstance(repetitions, bool) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    return tuple(
        derive_trial_seed(scenario_ref, master_seed, trial_index)
        for trial_index in range(repetitions)
    )


def random_stream(
    base_seed: int,
    scenario_ref: ArtifactRef,
    *,
    replicate: int,
    stream: str,
) -> random.Random:
    """Create an isolated random stream for a scenario trial."""
    return random.Random(
        derive_seed(
            base_seed,
            scenario_ref,
            replicate=replicate,
            stream=stream,
        )
    )
