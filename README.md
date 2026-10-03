# SOC AI triage benchmark demo

A local research harness for comparing deterministic security automation, large
language models (LLMs), TypeSafe Jev, and simulated analyst work. It uses synthetic
Frontier Bank cases and runs without a Google SecOps tenant.

## Research question

Early access to TypeSafe Jev prompted this research question: can routing atomic
decisions across deterministic automation, Jev, LLMs, and analysts lower cost while
preserving decision quality and response controls? The hypothesis is that each
executor can handle the decisions it suits best within one shared SOC process.

Every arm receives the same case, full SOP Markdown, and decision contract. Jev
does not receive a special procedure. LLM-only requests evidence through mocked
MCP tools; API-backed arms receive structured enrichment before their assigned
decisions. Model and context-limit failures remain part of the results.

## Workflow

```mermaid
flowchart LR
    case["Synthetic alert and case"] --> context["Shared SOPs and decision contract"]
    context --> route{"Execution arm"}
    route --> api["API-only"]
    route --> llm["LLM-only"]
    route --> apillm["API + LLM"]
    route --> apijev["API + TypeSafe"]
    route --> hybrid["API + LLM + TypeSafe"]
    api --> review["Shared review and approval gates"]
    llm --> review
    apillm --> review
    apijev --> review
    hybrid --> review
    review --> action["Simulated response actions"]
    action --> record["Saved traces, metrics, and evaluations"]
    record --> dashboard["Comparison dashboard"]
```

Hybrid routing assigns each decision to an executor; selected decisions can be
assessed by more than one model to record differences. Response actions are
simulated and do not affect external systems.

## Measurements

The dashboard compares labeled judgment accuracy, SOP and approval compliance,
proposed actions, response time, analyst effort, and known cost. Missing labels,
unknown charges, and incomplete runs remain visible. Results describe the selected
synthetic cases and settings; they are not production benchmarks or proof of
regulatory compliance. A proposal blocked for approval is not a completed action.

![Decision quality and known cost across five architectures](assets/screenshots/overview-dark-hover.jpg)

Example live model runs on five synthetic cases. Failed and pending runs are
included; known costs exclude unpriced charges.

![Elapsed time and modeled analyst effort](assets/screenshots/time-and-effort-dark-hover.jpg)

Queue delay and analyst handling are modeled. See the [screenshot context](assets/screenshots/README.md)
for the saved cohort, outcomes, and measurement limits.

## Run locally

Install the dashboard extra and start the scripted demo:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dashboard]'
soc-demo demo --database data/demo.sqlite3
soc-demo dashboard --database data/demo.sqlite3
soc-demo experiment --database data/cross-family.sqlite3
```

The default experiment includes 14 cases across phishing, endpoint malware,
compromised cloud workloads, insider risk, and DLP. It runs in mock mode and
reports paired and incomplete cases. Use `soc-demo --help`,
`soc-demo corpus --help`, and `soc-demo experiment --help` for command options.
The dashboard reads saved runs; it does not execute experiments or provider calls.

Mock mode is the default. Live model requests require explicit confirmation and a
request limit. Enrichment and MCP calls remain mocked. See [.env.example](.env.example)
for provider settings.

## Project documents

- [Experiment configuration](experiments/frontier-bank/README.md)
- [Scenario corpus](scenarios/frontier-bank/README.md)
- [Frontier Bank response procedures](sops/frontier-bank/README.md)
- [Endpoint malware procedure](sops/frontier-bank/endpoint-malware/README.md)
- [Compromised cloud workload procedure](sops/frontier-bank/compromised-cloud-workload/README.md)
- [MIT License](LICENSE)
