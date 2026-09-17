"""Run the offline demo and print its comparison report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .demo import DEMO_VERSION, run_demo
from .domain import SchemaError, to_dict
from .run_records import RunConflictError, RunStoreError
from .sqlite_runs import SqliteRunStore


def main(argv: Sequence[str] | None = None) -> int:
    """Return a process exit code after writing JSON or an error message."""
    parser = argparse.ArgumentParser(description="Run synthetic SOC triage without network calls.")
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
    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
