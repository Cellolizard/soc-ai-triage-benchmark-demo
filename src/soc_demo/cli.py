"""Run synthetic experiments or open the saved-run dashboard."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .bec_profile import BEC_PROFILE_VERSION, bec_investigation
from .bec_replay import bec_replay_report, run_bec_replay
from .comparison import compare_runs
from .comparison_records import ComparisonPair
from .demo import DEMO_VERSION, run_demo
from .domain import ExperimentArm, SchemaError, to_dict
from .phishing_profile import load_phishing_experiment_profile
from .run_capture import capture_run
from .run_records import RunConflictError, RunStoreError
from .sqlite_runs import SqliteRunStore


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a local experiment or dashboard command and return its exit code."""
    parser = argparse.ArgumentParser(description="Run and inspect synthetic SOC experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run one scripted phishing case across all five arms")
    demo.add_argument(
        "--database", type=Path, default=Path("data/soc_demo.sqlite3"),
        help="SQLite file for saved runs (default: data/soc_demo.sqlite3)",
    )
    demo.add_argument(
        "--run-group", default=DEMO_VERSION,
        help="Stable prefix for the five run IDs (default: %(default)s)",
    )
    bec = commands.add_parser(
        "bec-replay", help="Replay the pending-payment BEC case with mocked sign-off collection",
    )
    bec.add_argument("--corpus", type=Path, default=Path("scenarios/frontier-bank/phishing"))
    bec.add_argument("--sop", type=Path, default=Path("sops/frontier-bank/requirements.json"))
    bec.add_argument("--run-group", default=BEC_PROFILE_VERSION)
    bec.add_argument(
        "--database", type=Path,
        help="Save the investigation to this SQLite file (default: report only)",
    )
    corpus = commands.add_parser(
        "phishing-corpus", help="Run selected phishing cases through all five mock arms",
    )
    corpus.add_argument(
        "--profile", type=Path,
        default=Path("profiles/frontier-bank/phishing-mock-v1.json"),
    )
    corpus.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    corpus.add_argument(
        "--scenario", action="append", dest="scenario_ids",
        help="Scenario ID to run; repeat to select multiple cases (default: all)",
    )
    dashboard = commands.add_parser("dashboard", help="Inspect saved runs without executing them")
    dashboard.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    dashboard.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        return _launch_dashboard(args.database, args.port)
    try:
        if args.command == "bec-replay":
            investigation = bec_investigation()
            run = run_bec_replay(args.corpus, args.sop, run_group=args.run_group,
                                 investigation=investigation)
            report = bec_replay_report(run)
            if args.database is not None:
                snapshot = capture_run(run.experiment_input, run.triage_result,
                                       investigation_config=investigation)
                with SqliteRunStore(args.database) as store:
                    store.save(snapshot)
                report.update(saved=True, database=str(args.database),
                              snapshot_hash=snapshot.content_hash)
            exit_code = int(run.triage_result.failure is not None)
        elif args.command == "phishing-corpus":
            profile = load_phishing_experiment_profile(args.profile)
            runs = profile.run(scenario_ids=args.scenario_ids)
            snapshots = tuple(capture_run(
                run.experiment_input,
                run.triage_result,
                investigation_config=run.investigation_config,
            ) for run in runs)
            run_ids_by_scenario = {}
            for snapshot in snapshots:
                scenario_id = snapshot.summary.scenario_id
                run_ids_by_scenario.setdefault(scenario_id, {})[
                    snapshot.summary.arm
                ] = snapshot.summary.run_id
            pairs = tuple(
                ComparisonPair(
                    scenario_id,
                    tuple(run_ids_by_scenario[scenario_id][arm] for arm in ExperimentArm),
                )
                for scenario_id in sorted(run_ids_by_scenario)
            )
            with SqliteRunStore(args.database) as store:
                store.save_many(snapshots)
                comparison = compare_runs(
                    store, pairs, baseline_arm=ExperimentArm.API_ONLY,
                )
            report = {
                "profile_id": profile.profile_id,
                "profile_version": profile.version,
                "run_group": next(iter(profile.factories.values())).run_group,
                "scenario_count": len(run_ids_by_scenario),
                "run_count": len(snapshots),
                "saved": True,
                "database": str(args.database),
                "snapshot_hashes": {
                    snapshot.summary.run_id: snapshot.content_hash for snapshot in snapshots
                },
                "comparison": to_dict(comparison),
            }
            exit_code = int(any(run.triage_result.failure is not None for run in runs))
        else:
            with SqliteRunStore(args.database) as store:
                demo_report = run_demo(store, run_group=args.run_group)
            report = to_dict(demo_report)
            exit_code = int(any(
                item.metrics.terminal_outcome == "failed"
                for item in demo_report.comparison.comparisons
            ))
    except RunConflictError:
        print(
            "Error: The run group identifies different saved content. "
            "Choose a new --run-group; existing runs were not changed.",
            file=sys.stderr,
        )
        return 1
    except (RunStoreError, SchemaError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    json.dump(report, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")
    return exit_code


def _launch_dashboard(database: Path, port: int) -> int:
    if importlib.util.find_spec("streamlit") is None:
        print(
            "Error: Install the dashboard extra with pip install -e '.[dashboard]'.",
            file=sys.stderr,
        )
        return 1
    command = [
        sys.executable, "-m", "streamlit", "run", str(Path(__file__).with_name("dashboard.py")),
        "--server.address=127.0.0.1", f"--server.port={port}", "--server.headless=true",
        "--browser.gatherUsageStats=false", "--server.fileWatcherType=none",
        "--", "--database", str(database),
    ]
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 130
    except OSError:
        print("Error: Could not start the dashboard server.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
