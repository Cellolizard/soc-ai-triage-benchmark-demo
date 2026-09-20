# TypeSafe SOC triage demo

A standalone research harness for comparing security operations workflows built from
deterministic automation, general-purpose LLMs, TypeSafe Jev, and simulated analyst
work. It uses synthetic Frontier Bank cases and does not require a Google SecOps tenant.

## Research question

Early access to TypeSafe Jev motivated a test of whether structured decision models can
extend SOAR-shaped workflows cost-effectively. The hypothesis is that routing atomic
decisions to the right executor can combine deterministic facts and playbook actions
with Jev for bounded decisions, an LLM for ambiguous interpretation, and analysts for
unresolved cases.

All architectures use the same cases, full SOP Markdown, and decision contract. Jev
receives atomic decision tasks; it does not get a Jev-specific procedure. Context-limit
failures remain visible; the harness does not retry with abbreviated context.

## Experiment flow

```mermaid
flowchart LR
    case["Synthetic alert and case"] --> shared["Shared SOP collection and decision contract"]
    shared --> arm{"Execution arm"}
    arm --> api["API-only<br/>Mocked enrichment and deterministic playbook"]
    arm --> llm["LLM-only<br/>Model requests evidence through mocked MCP tools"]
    arm --> api_llm["API + LLM<br/>Structured enrichment, task-routed decisions"]
    arm --> api_jev["API + TypeSafe<br/>Structured enrichment, Jev decisions"]
    arm --> hybrid["API + LLM + TypeSafe<br/>Task routing with selected overlap"]
    api --> merge["Shared findings and response workflow"]
    llm --> merge
    api_llm --> merge
    api_jev --> merge
    hybrid --> merge
    merge --> gate["Shared review and approval gates"]
    gate --> action["Simulated response actions"]
    action --> saved["Saved traces, metrics, and evaluations"]
    saved --> dashboard["Read-only comparison dashboard"]
```

All arms share the same response process and decision contract. API + LLM receives
structured enrichment results before its assigned model decisions. LLM-only requests
mocked enrichment through MCP tools. Hybrid routing assigns each decision to an
executor; selected decisions can be assessed by more than one model to record
differences.

## Measurements

The dashboard compares:

- Decision accuracy against authored synthetic labels, required-action proposals, SOP
  criteria, approval gates, ordering, and unsafe-action avoidance.
- Elapsed time, modeled analyst queue and handling time, and simulated action
  outcomes.
- Known enrichment, model, and labor costs, with unknown charges and durations kept
  explicit.

Results describe the selected synthetic cases and settings. They are not production
benchmarks or proof of regulatory compliance. A proposal blocked for approval is not
counted as an executed action. Response actions do not affect external systems.

## Run locally

Install the dashboard extra and run the scripted demo:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dashboard]'
soc-demo demo --database data/demo.sqlite3
soc-demo dashboard --database data/demo.sqlite3
```

Run the phishing corpus or a scenario profile in mock mode:

```sh
soc-demo phishing-corpus --database data/phishing.sqlite3
soc-demo corpus \
  --profile profiles/frontier-bank/endpoint-malware-mock-v1.json \
  --database data/endpoint-malware.sqlite3 \
  --run-group endpoint-malware-mock-001
soc-demo corpus \
  --profile profiles/frontier-bank/compromised-cloud-workload-mock-v1.json \
  --database data/cloud-workload.sqlite3 \
  --run-group cloud-workload-mock-001
```

The dashboard reads saved runs and does not execute experiments or provider calls. Use
`soc-demo --help` and `soc-demo corpus --help` for command options.

## Live provider calls

Mock mode is the default and requires no credentials. Live model requests require
explicit live mode, confirmation, a selected scenario and architecture, and a request
limit. Enrichment and MCP calls remain mocked, and response actions remain simulated.
See [.env.example](.env.example) for provider settings.

## Scenario and procedure files

- [Synthetic scenario corpus](scenarios/frontier-bank/README.md)
- [Frontier Bank response procedures](sops/frontier-bank/README.md)
- [Endpoint malware procedure](sops/frontier-bank/endpoint-malware/README.md)
- [Compromised cloud workload procedure](sops/frontier-bank/compromised-cloud-workload/README.md)

## License

This project is licensed under the [MIT License](LICENSE).
