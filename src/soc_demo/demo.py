"""Run and compare the pinned mock phishing profile."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .comparison import compare_runs
from .comparison_records import ComparisonPair, ComparisonReport
from .domain import ExperimentArm, SchemaError
from .phishing_profile import load_phishing_experiment_profile
from .run_capture import capture_run
from .sqlite_runs import SqliteRunStore


DEMO_VERSION = "frontier-phishing-demo-v3"
DEMO_SCENARIO_ID = "frontier-phishing-credential-001"
PROFILE_PATH = (
    Path(__file__).resolve().parents[2]
    / "profiles/frontier-bank/phishing-mock-v3.json"
)


@dataclass(frozen=True, slots=True)
class DemoReport:
    """Identify the profile inputs and paired comparison for one demo run."""

    run_group: str
    assumptions: dict[str, Any]
    comparison: ComparisonReport
    demo_version: str = DEMO_VERSION
    measurement_basis: str = "scripted_mock"
    limitations: tuple[str, ...] = (
        "Provider responses, usage, latency, prices, and analyst activity are scripted.",
        "The demo does not measure model accuracy or real-world performance.",
        "A new run group repeats the same synthetic case and provider scripts.",
    )


def run_demo(store: SqliteRunStore, *, run_group: str = DEMO_VERSION) -> DemoReport:
    """Save one pinned synthetic case per arm and compare each with API-only."""
    if not isinstance(run_group, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_group
    ):
        raise SchemaError("Run group must use 1 to 64 letters, digits, hyphens, or underscores")
    profile = load_phishing_experiment_profile(PROFILE_PATH)
    runs = profile.run(
        scenario_ids=(DEMO_SCENARIO_ID,),
        run_group=run_group,
    )
    snapshots = tuple(
        capture_run(
            run.experiment_input,
            run.triage_result,
            run.action_result,
            investigation_config=run.investigation_config,
        )
        for run in runs
    )
    store.save_many(snapshots)
    pair = ComparisonPair(
        run_group,
        tuple(snapshot.summary.run_id for snapshot in snapshots),
    )
    comparison = compare_runs(
        store,
        (pair,),
        baseline_arm=ExperimentArm.API_ONLY,
    )
    assumptions = {
        "profile_id": profile.profile_id,
        "profile_version": profile.version,
        "scenario_id": DEMO_SCENARIO_ID,
        "route_versions": {
            arm.value: profile.factories[arm].configuration.settings["decision_routing"][
                "version"
            ]
            for arm in (
                ExperimentArm.API_LLM,
                ExperimentArm.API_TYPESAFE,
                ExperimentArm.API_LLM_TYPESAFE,
            )
        },
    }
    return DemoReport(run_group, assumptions, comparison)
