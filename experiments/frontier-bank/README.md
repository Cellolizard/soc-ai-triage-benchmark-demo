# Frontier Bank experiments

An experiment manifest pins its case cohort, architecture arms, trial, mode,
profiles, scenario files, SOP Markdown, mock decisions, and approval scripts.
Saved experiment membership connects those inputs to immutable run snapshots.

## Compare five incident families

The default [manifest](cross-family-mock-v2.json) selects 14 cases across five
families. Run it and open its saved results:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment \
  --database data/five-family-mock-v2.sqlite3
PYTHONPATH=src .venv/bin/python -m soc_demo dashboard \
  --database data/five-family-mock-v2.sqlite3
```

Select the saved experiment in the dashboard. Family and case filters change the
selected cohort. The overview retains failures and incomplete pairs, reports
metric coverage, and offers pooled and equal-family summaries. An equal-family
mean gives each measured family the same weight; it is not a production workload
projection. Measures with no applicable samples remain blank.

The [earlier manifest](cross-family-mock-v1.json) retains the original three-family
cohort. Select it with `--manifest` to reproduce that cohort.

## Run a single family

Use `soc_demo corpus` with a family profile. For example:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo corpus \
  --profile profiles/frontier-bank/insider-risk-mock-v1.json \
  --database data/insider-risk-mock.sqlite3
```

The [insider-risk](../../scenarios/frontier-bank/insider-risk/README.md) and
[DLP](../../scenarios/frontier-bank/dlp-exfiltration/README.md) case documents
explain their evidence boundaries and simulated outcomes.

## Use live decision providers

1. Configure the required provider settings in the project-root `.env` or process
   environment. See [provider settings](../../.env.example). Mounted 1Password
   environments require an unlocked desktop and authorization for the process
   reading the mount.
2. Select a family profile, exact scenario ID, architecture arms, new run group,
   database path, and request ceiling. Run `soc_demo corpus --help` for options.
3. Pass `--mode live`, `--confirm-live-provider-calls`, and
   `--max-provider-calls`. The preflight requires the calculated conservative
   ceiling before making a request. Enrichment, MCP, approvals, and actions remain
   simulated. Only selected decision providers receive live requests.
4. Inspect `failures`, provider usage, evaluations, and saved traces. A saved
   result can include a provider failure. Missing prices remain unknown charges.

Every architecture uses the same full SOP Markdown for its case. TypeSafe context
limits remain recorded failures; the harness does not retry with a shorter SOP.
Mock decisions are authored independently of the ground-truth labels. They test
execution and accounting; their scores do not establish live model accuracy.

To change a manifest's inputs or cohort, create a new manifest and experiment ID
with matching hashes. Reusing a saved ID with different content is rejected.
