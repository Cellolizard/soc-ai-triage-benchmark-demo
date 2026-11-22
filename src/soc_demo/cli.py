"""Run synthetic experiments or open the saved-run dashboard."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .arm_capabilities import GOOGLE_DECISION_ARMS, LEGACY_ARMS, LLM_ARMS, TYPESAFE_ARMS
from .bec_profile import BEC_PROFILE_VERSION, bec_investigation
from .bec_replay import bec_replay_report, run_bec_replay
from .comparison import compare_runs
from .comparison_records import ComparisonPair
from .demo import DEMO_VERSION, run_demo
from .domain import ExperimentArm, RunMode, SchemaError, to_dict
from .evaluation_reporting import evaluate_corpus_runs, summarize_corpus_evaluations
from .experiment_execution import execute_experiment_profiles
from .experiment_manifest import load_experiment_manifest
from .failure_messages import failure_message
from .live_providers import create_live_provider_clients, maximum_provider_calls
from .phishing_profile import load_phishing_experiment_profile
from .provider_environment import load_provider_environment
from .run_capture import capture_run
from .run_records import RunConflictError, RunStoreError
from .scenario_profiles import load_corpus_profile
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
        "corpus", help="Run a scenario-family profile through selected experiment arms",
    )
    _add_corpus_arguments(corpus)
    phishing_corpus = commands.add_parser(
        "phishing-corpus", help="Run a phishing profile through selected experiment arms",
    )
    _add_corpus_arguments(phishing_corpus)
    experiment = commands.add_parser(
        "experiment", help="Run a pinned experiment across multiple scenario profiles",
    )
    _add_experiment_arguments(experiment)
    dashboard = commands.add_parser("dashboard", help="Inspect saved runs without executing them")
    dashboard.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    dashboard.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
        return _launch_dashboard(args.database, args.port)
    try:
        if args.command == "experiment":
            report, exit_code = _run_experiment_command(args, parser)
        elif args.command == "bec-replay":
            investigation = bec_investigation()
            run = run_bec_replay(args.corpus, args.sop, run_group=args.run_group,
                                 investigation=investigation)
            report = bec_replay_report(run)
            if args.database is not None:
                snapshot = capture_run(run.experiment_input, run.triage_result,
                                       investigation_config=investigation)
                with SqliteRunStore(args.database) as store:
                    store.save(snapshot)
                report.update(saved=True, database=str(args.database.absolute()),
                              snapshot_hash=snapshot.content_hash)
            exit_code = int(run.triage_result.failure is not None)
        elif args.command in {"corpus", "phishing-corpus"}:
            profile = (
                load_corpus_profile(args.profile)
                if args.command == "corpus"
                else load_phishing_experiment_profile(args.profile)
            )
            profile_factory = next(iter(profile.factories.values()))
            run_group = args.run_group or profile_factory.run_group
            trial_index = profile_factory.trial_index
            mode = RunMode(args.mode)
            selected_arms = tuple(
                ExperimentArm(value) for value in args.arm
            ) if args.arm else LEGACY_ARMS
            live_clients = None
            if mode is RunMode.LIVE:
                if not args.confirm_live_provider_calls:
                    parser.error("--mode live requires --confirm-live-provider-calls")
                if not args.scenario_ids:
                    parser.error("--mode live requires at least one --scenario")
                if not args.arm:
                    parser.error("--mode live requires at least one --arm")
                if not args.run_group:
                    parser.error("--mode live requires an explicit --run-group")
                if args.max_provider_calls is None or args.max_provider_calls < 0:
                    parser.error("--mode live requires a non-negative --max-provider-calls")
                by_id = {entry.scenario.scenario_id: entry for entry in profile.entries}
                unknown_scenarios = set(args.scenario_ids) - set(by_id)
                if unknown_scenarios:
                    parser.error(
                        "unknown scenario ID: " + ", ".join(sorted(unknown_scenarios))
                    )
                expected_calls = maximum_provider_calls(
                    selected_arms, len(set(args.scenario_ids)),
                    profile.assembly.max_mcp_tool_calls,
                )
                if args.max_provider_calls != expected_calls:
                    parser.error(
                        f"--max-provider-calls must equal the calculated upper bound "
                        f"of {expected_calls} for the selected cases and arms"
                    )
                existing_pairs = _saved_live_run_pairs(
                    args.database, args.run_group, trial_index,
                )
                selected_pairs = {
                    (scenario_id, arm)
                    for scenario_id in set(args.scenario_ids)
                    for arm in selected_arms
                }
                if existing_pairs & selected_pairs:
                    parser.error(
                        "this run group already contains a selected live case and arm; "
                        "choose a new --run-group before making provider calls"
                    )
                print(
                    f"Live preflight: at most {expected_calls} provider requests; "
                    "enrichment and MCP calls remain mocked.",
                    file=sys.stderr,
                )
                missing_settings = _load_live_provider_environment(selected_arms)
                if missing_settings:
                    parser.error(
                        "missing live provider settings: "
                        + ", ".join(missing_settings)
                        + ". If .env is mounted by 1Password, unlock 1Password and "
                        "approve access before retrying."
                    )
                live_clients = create_live_provider_clients(
                    selected_arms, args.max_provider_calls,
                )
                print("Provider settings ready; starting live runs.", file=sys.stderr, flush=True)
                profile = profile.with_live_provider_clients(live_clients)
            elif args.confirm_live_provider_calls or args.max_provider_calls is not None:
                parser.error("live-provider flags require --mode live")
            runs = profile.run(
                scenario_ids=args.scenario_ids,
                arms=selected_arms,
                mode=mode,
                run_group=run_group,
            )
            evaluations = evaluate_corpus_runs(runs)
            evaluation_summary = summarize_corpus_evaluations(runs, evaluations)
            snapshots = tuple(capture_run(
                run.experiment_input,
                run.triage_result,
                run.action_result,
                investigation_config=run.investigation_config,
            ) for run in runs)
            profile_scenario_ids = {
                entry.scenario.scenario_id for entry in profile.entries
            }
            with SqliteRunStore(args.database) as store:
                store.save_many(snapshots)
                store.save_evaluations(evaluations)
                run_ids_by_scenario = _saved_run_ids_by_scenario(
                    store, run_group, mode, profile_scenario_ids,
                    trial_index=trial_index,
                )
                cohort_arms = (
                    tuple(ExperimentArm)
                    if any(arm in GOOGLE_DECISION_ARMS for runs in run_ids_by_scenario.values()
                           for arm in runs) else LEGACY_ARMS
                )
                complete_scenarios = {
                    scenario_id for scenario_id, run_ids_by_arm in run_ids_by_scenario.items()
                    if set(run_ids_by_arm) == set(cohort_arms)
                    and all(len(run_ids) == 1 for run_ids in run_ids_by_arm.values())
                }
                pairs = tuple(
                    ComparisonPair(
                        scenario_id,
                        tuple(
                            run_ids_by_scenario[scenario_id][arm][0]
                            for arm in cohort_arms
                        ),
                    )
                    for scenario_id in sorted(complete_scenarios)
                )
                comparison = (
                    compare_runs(store, pairs, baseline_arm=ExperimentArm.API_ONLY)
                    if pairs else None
                )
            report = {
                "profile_id": profile.profile_id,
                "profile_version": profile.version,
                "scenario_family": profile.family.value,
                "mode": mode.value,
                "run_group": run_group,
                "trial_index": trial_index,
                "scenario_count": len({run.entry.scenario.scenario_id for run in runs}),
                "run_count": len(snapshots),
                "saved": True,
                "database": str(args.database.absolute()),
                "snapshot_hashes": {
                    snapshot.summary.run_id: snapshot.content_hash for snapshot in snapshots
                },
                "failures": [
                    {
                        "run_id": run.experiment_input.spec.run_id,
                        "scenario_id": run.entry.scenario.scenario_id,
                        "arm": run.experiment_input.spec.configuration.arm.value,
                        **to_dict(run.triage_result.failure),
                        "message": failure_message(
                            run.triage_result.failure.code,
                            run.triage_result.failure.stage_id,
                            run.triage_result.failure.exception_type,
                        ),
                    }
                    for run in runs if run.triage_result.failure is not None
                ],
                "comparison": to_dict(comparison) if comparison is not None else None,
                "comparison_status": (
                    "complete" if run_ids_by_scenario
                    and len(complete_scenarios) == len(run_ids_by_scenario)
                    else "waiting_for_all_arms"
                ),
                "evaluation_summary": to_dict(evaluation_summary),
            }
            if live_clients is not None:
                report["provider_call_budget"] = {
                    "limit": live_clients.budget.maximum_calls,
                    "used": live_clients.budget.calls,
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


def _run_experiment_command(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> tuple[dict[str, object], int]:
    """Validate live-call limits, execute a manifest, and format its report.

    Args:
        args: Parsed arguments for the experiment command.
        parser: Main parser used to report invalid command selections.

    Returns:
        A JSON-compatible report and the command exit code.
    """
    manifest = load_experiment_manifest(args.manifest)
    declared_scenarios = tuple(
        scenario_id
        for profile in manifest.profiles
        for scenario_id in profile.scenario_ids
    )
    if args.scenario_ids:
        if len(set(args.scenario_ids)) != len(args.scenario_ids):
            parser.error("--scenario values must be unique")
        unknown_scenarios = set(args.scenario_ids) - set(declared_scenarios)
        if unknown_scenarios:
            parser.error(
                "scenario is not selected in the manifest: "
                + ", ".join(sorted(unknown_scenarios))
            )
        scenario_ids = tuple(
            scenario_id for scenario_id in declared_scenarios
            if scenario_id in set(args.scenario_ids)
        )
    else:
        scenario_ids = declared_scenarios

    requested_arms = (
        tuple(ExperimentArm(value) for value in args.arm)
        if args.arm else manifest.arms
    )
    if len(set(requested_arms)) != len(requested_arms):
        parser.error("--arm values must be unique")
    unselected_arms = set(requested_arms) - set(manifest.arms)
    if unselected_arms:
        parser.error(
            "arm is not selected in the manifest: "
            + ", ".join(sorted(arm.value for arm in unselected_arms))
        )
    selected_arms = tuple(arm for arm in manifest.arms if arm in set(requested_arms))

    live_clients = None
    if manifest.mode is RunMode.LIVE:
        if not args.confirm_live_provider_calls:
            parser.error("live manifests require --confirm-live-provider-calls")
        if not args.scenario_ids:
            parser.error("live manifests require at least one --scenario")
        if not args.arm:
            parser.error("live manifests require at least one --arm")
        if args.max_provider_calls is None or args.max_provider_calls < 0:
            parser.error("live manifests require a non-negative --max-provider-calls")

        expected_calls = 0
        for profile_entry in manifest.profiles:
            profile_scenarios = tuple(
                scenario_id for scenario_id in profile_entry.scenario_ids
                if scenario_id in set(scenario_ids)
            )
            if profile_scenarios:
                profile = load_corpus_profile(profile_entry.path)
                expected_calls += maximum_provider_calls(
                    selected_arms,
                    len(profile_scenarios),
                    profile.assembly.max_mcp_tool_calls,
                )
        if args.max_provider_calls != expected_calls:
            parser.error(
                "--max-provider-calls must equal the calculated upper bound "
                f"of {expected_calls} for the selected cases and arms"
            )
        existing_pairs = _saved_live_run_pairs(
            args.database, manifest.run_group, manifest.trial_index,
        )
        selected_pairs = {
            (scenario_id, arm) for scenario_id in scenario_ids for arm in selected_arms
        }
        if existing_pairs & selected_pairs:
            parser.error(
                "this experiment already contains a selected live case and arm; "
                "choose a new experiment ID and manifest before making provider calls"
            )
        print(
            f"Live preflight: at most {expected_calls} provider requests; "
            "enrichment and MCP calls remain mocked.",
            file=sys.stderr,
        )
        missing_settings = _load_live_provider_environment(selected_arms)
        if missing_settings:
            parser.error(
                "missing live provider settings: "
                + ", ".join(missing_settings)
                + ". If .env is mounted by 1Password, unlock 1Password and "
                "approve access before retrying."
            )
        live_clients = create_live_provider_clients(selected_arms, expected_calls)
        print("Provider settings ready; starting live runs.", file=sys.stderr, flush=True)
    elif args.confirm_live_provider_calls or args.max_provider_calls is not None:
        parser.error("live-provider flags require a live experiment manifest")

    with SqliteRunStore(args.database) as store:
        result = execute_experiment_profiles(
            store,
            manifest,
            scenario_ids=scenario_ids,
            arms=selected_arms,
            live_provider_clients=live_clients,
        )

    comparison = result.comparison
    report = {
        "experiment_id": manifest.experiment_id,
        "manifest_hash": manifest.manifest_hash,
        "run_group": manifest.run_group,
        "trial_index": manifest.trial_index,
        "mode": manifest.mode.value,
        "selected_scenario_ids": list(result.selected_scenario_ids),
        "selected_arms": [arm.value for arm in result.selected_arms],
        "scenario_count": len(result.selected_scenario_ids),
        "declared_scenario_count": comparison.scenario_count,
        "run_count": len(result.snapshots),
        "experiment_run_count": sum(len(case.runs) for case in comparison.cases),
        "saved": True,
        "database": str(args.database.absolute()),
        "snapshot_hashes": {
            snapshot.summary.run_id: snapshot.content_hash for snapshot in result.snapshots
        },
        "failures": [
            {
                "run_id": run.experiment_input.spec.run_id,
                "scenario_id": run.entry.scenario.scenario_id,
                "arm": run.experiment_input.spec.configuration.arm.value,
                **to_dict(run.triage_result.failure),
                "message": failure_message(
                    run.triage_result.failure.code,
                    run.triage_result.failure.stage_id,
                    run.triage_result.failure.exception_type,
                ),
            }
            for run in result.runs if run.triage_result.failure is not None
        ],
        "comparison": (
            to_dict(comparison.comparison) if comparison.comparison is not None else None
        ),
        "comparison_status": (
            "complete" if comparison.incomplete_case_count == 0
            else "waiting_for_all_arms"
        ),
        "paired_case_count": comparison.paired_case_count,
        "incomplete_case_count": comparison.incomplete_case_count,
        "case_coverage": [to_dict(case) for case in comparison.cases],
        "evaluation_summary": to_dict(result.evaluation_summary),
    }
    if live_clients is not None:
        report["provider_call_budget"] = {
            "limit": live_clients.budget.maximum_calls,
            "used": live_clients.budget.calls,
        }
    return report, int(bool(report["failures"]))


def _add_corpus_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile", type=Path,
        default=Path("profiles/frontier-bank/phishing-mock-v4.json"),
    )
    parser.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    parser.add_argument(
        "--mode", choices=(RunMode.MOCK.value, RunMode.LIVE.value),
        default=RunMode.MOCK.value,
    )
    parser.add_argument(
        "--scenario", action="append", dest="scenario_ids",
        help="Scenario ID to run; repeat to select multiple cases (default: all)",
    )
    parser.add_argument(
        "--arm", action="append", choices=tuple(arm.value for arm in ExperimentArm),
        help="Experiment arm to run; repeat to select multiple arms (default: all)",
    )
    parser.add_argument("--run-group", help="Run group for this saved experiment")
    parser.add_argument(
        "--max-provider-calls", type=int,
        help="Required live-run request budget; set it to the reported upper bound",
    )
    parser.add_argument(
        "--confirm-live-provider-calls", action="store_true",
        help="Allow direct Gemini or TypeSafe requests for the selected live arms",
    )


def _add_experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("experiments/frontier-bank/cross-family-mock-v4.json"),
        help="Manifest that pins profiles, scenarios, architecture arms, and mode",
    )
    parser.add_argument("--database", type=Path, default=Path("data/soc_demo.sqlite3"))
    parser.add_argument(
        "--scenario", action="append", dest="scenario_ids",
        help="Scenario ID from the manifest; repeat to select cases (default: all)",
    )
    parser.add_argument(
        "--arm", action="append", choices=tuple(arm.value for arm in ExperimentArm),
        help="Arm from the manifest; repeat to select architectures (default: all)",
    )
    parser.add_argument(
        "--max-provider-calls", type=int,
        help="Required live request budget; set it to the calculated upper bound",
    )
    parser.add_argument(
        "--confirm-live-provider-calls", action="store_true",
        help="Allow direct Gemini or TypeSafe requests for a live manifest",
    )


def _load_live_provider_environment(
    arms: Sequence[ExperimentArm],
) -> tuple[str, ...]:
    """Load mounted provider settings and return any required values still missing."""
    required = set()
    if LLM_ARMS.intersection(arms):
        required.update(("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_MAX_OUTPUT_TOKENS"))
    if TYPESAFE_ARMS.intersection(arms):
        required.add("TYPESAFE_API_KEY")
    if GOOGLE_DECISION_ARMS.intersection(arms):
        required.add("GEMINI_API_KEY")
    if any(not os.environ.get(name) for name in required):
        env_path = Path.cwd() / ".env"
        print(
            "Loading provider settings from .env; approve 1Password access if prompted "
            "(mounted pipe timeout: 60s).",
            file=sys.stderr, flush=True,
        )
        load_provider_environment(env_path)
    return tuple(sorted(name for name in required if not os.environ.get(name)))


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


def _saved_live_run_pairs(
    database: Path, run_group: str, trial_index: int,
) -> set[tuple[str, ExperimentArm]]:
    """Return live case-arm pairs for one exact run group and trial."""
    if not database.exists():
        return set()
    if not database.is_file():
        raise RunStoreError("Live run database path must be a file")
    pairs = set()
    with SqliteRunStore(database, read_only=True) as store:
        offset = 0
        while True:
            summaries = store.list_runs(mode=RunMode.LIVE, limit=1000, offset=offset)
            pairs.update(
                (summary.scenario_id, summary.arm)
                for summary in summaries
                if _run_group_trial(summary.run_id, summary.arm)
                == (run_group, trial_index)
            )
            if len(summaries) < 1000:
                return pairs
            offset += len(summaries)


def _saved_run_ids_by_scenario(
    store: SqliteRunStore,
    run_group: str,
    mode: RunMode,
    scenario_ids: set[str],
    *,
    trial_index: int,
) -> dict[str, dict[ExperimentArm, list[str]]]:
    """Group saved runs from one profile, run group, and trial by case and arm."""
    run_ids: dict[str, dict[ExperimentArm, list[str]]] = {}
    offset = 0
    while True:
        summaries = store.list_runs(mode=mode, limit=1000, offset=offset)
        for summary in summaries:
            if (
                summary.scenario_id not in scenario_ids
                or _run_group_trial(summary.run_id, summary.arm)
                != (run_group, trial_index)
            ):
                continue
            run_ids.setdefault(summary.scenario_id, {}).setdefault(
                summary.arm, [],
            ).append(summary.run_id)
        if len(summaries) < 1000:
            return run_ids
        offset += len(summaries)


def _run_group_trial(
    run_id: str,
    arm: ExperimentArm,
) -> tuple[str, int] | None:
    """Parse the exact corpus group and trial from a stable run ID."""
    if not isinstance(run_id, str) or not isinstance(arm, ExperimentArm):
        return None
    marker = f"-{arm.value}-trial-"
    run_group, separator, trial_and_hash = run_id.rpartition(marker)
    trial, separator, snapshot_hash = trial_and_hash.partition("-")
    if (
        not separator
        or not run_group
        or not trial.isdecimal()
        or not snapshot_hash
    ):
        return None
    return run_group, int(trial)


if __name__ == "__main__":
    raise SystemExit(main())
