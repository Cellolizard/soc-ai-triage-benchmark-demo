"""Run synthetic experiments or open the saved-run dashboard."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .bec_profile import BEC_PROFILE_VERSION
from .bec_replay import bec_replay_report, run_bec_replay
from .demo import DEMO_VERSION, run_demo
from .domain import SchemaError, to_dict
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
    dashboard = commands.add_parser("dashboard", help="Inspect saved runs without executing them")
    dashboard.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    dashboard.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        return _launch_dashboard(args.database, args.port)
    if args.command == "bec-replay":
        try:
            run = run_bec_replay(args.corpus, args.sop, run_group=args.run_group)
            report = bec_replay_report(run)
        except SchemaError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        json.dump(report, sys.stdout, indent=2, sort_keys=True, allow_nan=False)
        sys.stdout.write("\n")
        return int(run.triage_result.failure is not None)
    try:
        with SqliteRunStore(args.database) as store:
            report = run_demo(store, run_group=args.run_group)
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
    json.dump(to_dict(report), sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    sys.stdout.write("\n")
    return int(any(
        item.metrics.terminal_outcome == "failed" for item in report.comparison.comparisons
    ))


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
