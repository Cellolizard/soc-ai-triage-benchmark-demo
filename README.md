# TypeSafe SOC triage demo

Standalone, synthetic, Google SecOps-shaped research harness for evaluating where structured decision models can improve security-operations workflows.

## Overview

- Mock mode is the default and must remain usable without provider credentials.
- Live TypeSafe/LLM calls require explicit configuration and must be visibly marked as live experiment runs.
- All data is synthetic and fictional.
- Response actions are simulated; no external containment, account, notification, ticketing, or other side effect is implicit.
- Model, SDK, workflow, SOP, scenario, and configuration versions must be recorded for reproducibility.

## Configuration

Use [`.env.example`](.env.example) as the environment-variable reference. 

`SOC_DEMO_MODE=mock` is the required safe default. Provider-specific credentials and model identifiers are optional and should be configured only for an explicitly selected experiment arm.

## Run storage

`capture_run` creates a versioned snapshot of synthetic inputs, normalized triage
results, optional simulated action results, and calculated metrics. Snapshots
preserve failure records and unknown costs or durations. Raw provider response
bodies are excluded; normalized model outputs are retained.

`SqliteRunStore` saves, loads, and filters snapshots in an explicitly selected local
database. Saving identical content under the same run ID has no effect. Saving
different content under an existing run ID raises `RunConflictError`.

Keep databases under an ignored directory such as `data/`. Snapshots are for
inspection and comparison, not executable replay. Use only synthetic inputs;
snapshot capture is not a general-purpose secret filter.

## Paired comparisons

`compare_runs` reads explicit `ComparisonPair` selections from a run store and
compares each arm with a selected baseline. Each pair must contain the same
scenario, SOP, seed, cache controls, and shared workflow settings. All pairs must
contain the same arms, with one run per arm and no reused run IDs. Requested model
references must match across runs that use that provider family.

Reports retain run hashes, execution mode, failure counts, and measurement
coverage. Deltas subtract the paired baseline. Unknown charges or durations
exclude that pair from the corresponding mean; known cost subtotals remain
visible. Execution latency includes known-duration failures and does not measure
successful or safe disposition.

Comparisons accept triage snapshots only and validate recorded controls. They do
not establish accuracy, compare response-action execution, or verify assumptions
absent from snapshots, such as provider pricing configuration.
