# Frontier Bank experiments

An experiment manifest pins its case cohort, architecture arms, trial, mode,
profiles, scenario files, SOP Markdown, mock decisions, and approval scripts.
Saved experiment membership connects those inputs to immutable run snapshots.

## Compare five incident families

The default [manifest](cross-family-mock-v4.json) selects 14 cases across five
families. Run it and open its saved results:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment \
  --database data/five-family-mock-v4.sqlite3
PYTHONPATH=src .venv/bin/python -m soc_demo dashboard \
  --database data/five-family-mock-v4.sqlite3
```

Select the saved experiment in the dashboard. Family and case filters change the
selected cohort. The overview retains failures and incomplete pairs, reports
metric coverage, and offers pooled and equal-family summaries. An equal-family
mean gives each measured family the same weight; it is not a production workload
projection. Measures with no applicable samples remain blank.

The [three-family manifest](cross-family-mock-v1.json) and
[earlier five-family manifest](cross-family-mock-v3.json) retain their pinned
cohorts. Select either with `--manifest` to inspect those input versions.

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

## Validate one live case per family

The [live validation manifest](cross-family-live-v3.json) pins one case from each
of the five families and all five architectures, with a common ceiling of 10
MCP calls per case and four LLM turns. It uses a separate experiment
ID and run group from the mock cohort. The request ceiling covers up to four
LLM-only turns per case, one API + LLM request, one API + TypeSafe request, and
two hybrid requests. Actual usage can be lower.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment \
  --manifest experiments/frontier-bank/cross-family-live-v3.json \
  --database data/five-family-live-v3.sqlite3 \
  --scenario frontier-phishing-credential-001 \
  --scenario frontier-endpoint-malware-workstation-001 \
  --scenario frontier-cloud-workload-gce-compromise-001 \
  --scenario frontier-insider-risk-internal-export-001 \
  --scenario frontier-dlp-blocked-upload-001 \
  --arm api_only \
  --arm llm_only \
  --arm api_llm \
  --arm api_typesafe \
  --arm api_llm_typesafe \
  --confirm-live-provider-calls \
  --max-provider-calls 40
```

The CLI loads missing provider settings from the project-root `.env` and reports
when provider setup completes. Mounted pipes must finish within 60 seconds;
an empty or incomplete read stops the command before any provider request. After the
command finishes, open the same database with `soc_demo dashboard --database`.
Check failures and recorded provider activity before interpreting the scores.
Saving a result does not imply that every provider or decision succeeded.

Every architecture uses the same full SOP Markdown for its case. TypeSafe context
limits remain recorded failures; the harness does not retry with a shorter SOP.
Mock decisions are authored independently of the ground-truth labels. They test
execution and accounting; their scores do not establish live model accuracy.

To change a manifest's inputs or cohort, create a new manifest and experiment ID
with matching hashes. Reusing a saved ID with different content is rejected.


## Compare decision services

The [decision-model cohort](cross-family-decision-live-v1.json) pins seven arms
across the same five live cases. `api_typesafe` and `api_llm_typesafe` use Jev;
`api_gemini_decision` and `api_llm_gemini_decision` use Google's Decisions API.
The paired variants share task assignments, full SOP Markdown, evidence, analyst
controls, and outcome scoring. Only primary findings drive response decisions;
selected overlap records differences.

Google Decision uses `GEMINI_API_KEY` with its own model and timeout settings.
Generation settings `GEMINI_MODEL` and `GEMINI_MAX_OUTPUT_TOKENS` are required
only when an LLM arm is selected. The public treatment pins `gemini-decision-1`
on `v1beta`. The default standard tariff is USD 0.10 per million input tokens
(`0.0001` per thousand) and zero output cost. Unknown model IDs require an explicit
input tariff. Model references, tariffs, and reported usage remain in each run;
missing usage remains unknown. See [Google's pricing](https://aistudio.google.com/docs/pricing#gemini-decision)
and [provider settings](../../.env.example).

Validate one Google Decision slot before running a larger cohort:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment \
  --manifest experiments/frontier-bank/cross-family-decision-live-v1.json \
  --database data/decision-live-v1.sqlite3 \
  --scenario frontier-endpoint-malware-workstation-001 \
  --arm api_gemini_decision \
  --confirm-live-provider-calls \
  --max-provider-calls 1
```

The full seven-arm cohort has 35 slots and a request ceiling of 55. Select all
five scenario IDs and all seven arms explicitly to run it. Partial invocations
can fill the same cohort one slot at a time. Inspect failures and actual call
activity before interpreting a saved result. The [Decisions API guide](https://aistudio.google.com/docs/decisions-api)
describes the typed response contract. The retired EAP manifest preserves its
requested treatment and cannot run against the public model without changing
its pinned identity.

The decision cohort accepts only live mode. Offline tests use injected transport
responses; the existing five-arm mock experiment remains available.
