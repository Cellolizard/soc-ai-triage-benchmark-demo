# Frontier Bank experiments

Run these commands from the repository root. Each manifest pins the cases, arms,
profiles, SOPs, scripts, mode, and trial. Each saved slot links one case and arm
to its run snapshot.

## Select architectures and routing

The [decision-model manifest](cross-family-decision-live-v1.json) selects one
case from each of five families. Three reference arms use deterministic API
automation (`api_only`), an LLM with simulated MCP tools (`llm_only`), or API
automation and an LLM (`api_llm`). Four more arms let you compare two decision
providers within the same architecture, case, and trial.

| Architecture | TypeSafe Jev | Google Gemini Decision |
| --- | --- | --- |
| API + decision model | `api_typesafe` | `api_gemini_decision` |
| API + LLM + decision model | `api_llm_typesafe` | `api_llm_gemini_decision` |

The family profile's `decision_routing` assigns each question a primary executor
and optional comparison executors. Both providers use the same assignments,
evidence, full SOP Markdown, analyst controls, and scoring. For example, both
endpoint hybrids assign behavior assessment to the LLM and containment
eligibility to the decision model. The LLM also assesses eligibility for
comparison. Only the primary answer drives the response. The harness records
context-limit failures without retrying with a shorter or provider-specific SOP.

## Configure live models

Use process environment variables or the project-root `.env`. The CLI loads
the file when a required setting is missing and preserves existing process
values. Enrichment, MCP tools, approvals, and actions are simulated.

| Component | Model selection and credentials |
| --- | --- |
| Gemini generation (Interactions API) | Set `GEMINI_MODEL` to a compatible generation model ID. Set `GEMINI_API_KEY` and a positive `GEMINI_MAX_OUTPUT_TOKENS`. |
| TypeSafe Jev (SystemOne v1) | Set `TYPESAFE_API_KEY`. `TYPESAFE_MODEL` defaults to the requested alias `jev-latest`. Use `TYPESAFE_BASE_URL` to configure the service endpoint. |
| Google Gemini Decision (Decisions API) | Use `GEMINI_API_KEY`. `GEMINI_DECISION_MODEL` defaults to `gemini-decision-1`. The adapter supports `GEMINI_DECISION_API_VERSION=v1beta`. `GEMINI_DECISION_TIMEOUT_SECONDS` defaults to 60. |

In a hybrid, select the generation and decision models independently. The live
CLI implements Gemini generation. Using OpenAI, Anthropic, xAI, or OpenRouter
requires implementing a `ModelClient` adapter and wiring it into the live client
factory. Their entries in the [environment example](../../.env.example) are
placeholders. See the [generation contract](../../src/soc_demo/models.py) and
[live client factory](../../src/soc_demo/live_providers.py).

To add another decision service, implement the
[typed decision contract](../../src/soc_demo/decision_models.py) and register its
service, model binding, and execution arms. Provider adapters translate the
shared questions and evidence; SOPs and scoring stay independent of the provider.

Set input and output tariffs together, in USD per 1,000 tokens. Use
`GEMINI_INPUT_COST_PER_1K_USD` and `GEMINI_OUTPUT_COST_PER_1K_USD` for
generation, or the corresponding `TYPESAFE_` variables for Jev. Gemini
Decision has separate `GEMINI_DECISION_INPUT_COST_PER_1K_USD` and
`GEMINI_DECISION_OUTPUT_COST_PER_1K_USD` settings. The harness defaults for
`gemini-decision-1` are $0.0001 input ($0.10 per million) and $0 output. The
retired `gemini-decision-eap` tariff is zero for both. For another Decision
model ID, supply its input tariff to price usage. Missing rates or usage can
leave a charge unknown.

### Version a treatment

1. Copy the decision-model manifest and assign a new `experiment_id` and
   `run_group` when you change models or routing.
2. For a decision-model change, update the selected service in `decision_models`
   (`typesafe_systemone` or `google_decisions`). Match its provider, requested
   model ID, and API revision to the adapter configuration. Decision traces
   distinguish the requested alias from the model the provider reports, when
   available. For a generation-model change, set `GEMINI_MODEL` for the new
   cohort and keep it fixed across its LLM arms.
3. For a routing change, version the family profile, edit `decision_routing`,
   and update the profile path, version, and content hash in the new manifest.
   Update input hashes for any changed files. The loader validates the pins.

## Run live selections

Run only case and arm combinations that are empty in the selected trial.
The CLI requires an exact request ceiling. Per case, allow zero for API-only,
four for LLM-only (three tool rounds plus a final turn), one for API + LLM,
one for each API + decision model arm, and two for each hybrid. All seven arms
allow 11 requests per case, or 55 across all five cases.

These endpoint selections cover both matched pairs and the reference arms.
Use either selection independently with the same manifest and database.

```sh
manifest=experiments/frontier-bank/cross-family-decision-live-v1.json
db=data/decision-live-v1.sqlite3
endpoint=frontier-endpoint-malware-workstation-001

PYTHONPATH=src .venv/bin/python -m soc_demo experiment --manifest "$manifest" --database "$db" \
  --scenario "$endpoint" --arm api_only --arm llm_only --arm api_llm \
  --arm api_typesafe --arm api_llm_typesafe --confirm-live-provider-calls --max-provider-calls 8

PYTHONPATH=src .venv/bin/python -m soc_demo experiment --manifest "$manifest" --database "$db" \
  --scenario "$endpoint" --arm api_gemini_decision --arm api_llm_gemini_decision \
  --confirm-live-provider-calls --max-provider-calls 3
```

To run both Google Gemini Decision arms on the phishing, cloud workload,
insider-risk, and DLP cases, use the same manifest and database. These eight
slots allow up to 12 provider requests.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment --manifest "$manifest" --database "$db" \
  --scenario frontier-phishing-credential-001 --scenario frontier-cloud-workload-gce-compromise-001 \
  --scenario frontier-insider-risk-internal-export-001 --scenario frontier-dlp-blocked-upload-001 \
  --arm api_gemini_decision --arm api_llm_gemini_decision \
  --confirm-live-provider-calls --max-provider-calls 12
```

Open the saved experiment to inspect coverage, failures, model usage, approvals,
and action outcomes.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo dashboard --database "$db"
```

Interpret each cohort under its own manifest. The [v2](cross-family-live-v2.json)
and [v3](cross-family-live-v3.json) live cohorts cover five arms with Jev in
both decision-model architectures. Their runs, including failed and pending
outcomes, retain that meaning alongside the seven-arm cohort. The
[EAP manifest](cross-family-decision-eap-v1.json) pins the earlier Google model.

## Run the mock cohort

The default [mock manifest](cross-family-mock-v4.json) selects 14 cases across
five families and five arms. Scripted decisions are independent of the labels.
Use them to check workflow execution and accounting.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo experiment --database data/five-family-mock-v4.sqlite3
PYTHONPATH=src .venv/bin/python -m soc_demo dashboard --database data/five-family-mock-v4.sqlite3
```

Select the saved experiment and filter by family or case. The overview includes
failures, incomplete pairs, and metric coverage. A pooled mean weights samples,
while an equal-family mean gives each measured family the same weight. Measures
without applicable samples stay blank. To inspect earlier inputs, select the
[three-family manifest](cross-family-mock-v1.json) or the
[earlier five-family manifest](cross-family-mock-v3.json) with `--manifest`.

To run a single family, select a profile. The
[insider-risk](../../scenarios/frontier-bank/insider-risk/README.md) and
[DLP](../../scenarios/frontier-bank/dlp-exfiltration/README.md) case guides
describe the evidence and simulated outcomes.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo corpus \
  --profile profiles/frontier-bank/insider-risk-mock-v1.json \
  --database data/insider-risk-mock.sqlite3
```
