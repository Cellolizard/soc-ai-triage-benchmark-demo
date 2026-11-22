# SOC AI triage benchmark demo

A standalone demo for comparing SOC response workflows that combine deterministic
automation, large language models (LLMs), typed decision models, and simulated
analysts.

## Background and hypothesis

Early access to TypeSafe Jev prompted research into decision models as part of
existing SOC processes. The hypothesis is that routing each task to a suitable
executor can reduce cost and response time while preserving decision quality,
SOP adherence, and approval controls. Google Gemini Decision provides a second
decision-model treatment for testing that hypothesis.

Each comparison covers the complete response workflow under the same case, full
SOP Markdown, and decision contract. LLM-only requests its own evidence through
mocked MCP tools; API-backed arms receive structured enrichment. Profiles assign
rules, ambiguous assessments, bounded decisions, and analyst work to their
respective executors. Model failures and context limits remain part of the results.

## Workflow

```mermaid
flowchart LR
    case["Synthetic alert and case"] --> context["Shared SOPs and decision contract"]
    context --> route{"Execution arm"}
    route --> api["API-only"]
    route --> llm["LLM-only"]
    route --> apillm["API + LLM"]
    route --> apidecision["API + decision model"]
    route --> hybrid["API + LLM + decision model"]
    api --> review["Shared review and approval gates"]
    llm --> review
    apillm --> review
    apidecision --> review
    hybrid --> review
    review --> action["Simulated response actions"]
    action --> record["Saved traces, metrics, and evaluations"]
    record --> dashboard["Comparison dashboard"]
```

The five architectures have seven selectable arms: the two decision-model
architectures each support Jev or Gemini Decision. Selected overlap records model
differences; the assigned primary executor drives the response. Actions are simulated.

## Configure models and routing

Select an architecture with `--arm` and configure its model in the process
environment or `.env`:

| Setting | Selects |
| --- | --- |
| `GEMINI_MODEL` | Gemini LLM used for generation and tool calls |
| `TYPESAFE_MODEL` | TypeSafe Jev decision model |
| `GEMINI_DECISION_MODEL` | Google Gemini Decision model |

Change question assignments in a family profile's `decision_routing`. Use a new
experiment manifest when changing a pinned model, route, or case. Keep SOPs,
evidence, approval rules, and scoring fixed across matched treatments, and configure
token rates for the selected models.

The live LLM adapter currently supports Gemini. Other LLM providers require an
adapter. See the [experiment guide](experiments/frontier-bank/README.md) for arm
IDs, model bindings, configuration, and extension points.

## Measurements

The dashboard compares labeled judgment accuracy, SOP and approval compliance,
proposed actions, response time, analyst effort, and known cost. Missing labels,
unknown charges, and incomplete runs remain visible. Results describe the selected
synthetic cases and settings; they are not production benchmarks or proof of
regulatory compliance. A proposal blocked for approval is not a completed action.

![Decision quality and known cost across five architectures](assets/screenshots/overview-dark-hover.jpg)

Example live model runs on five synthetic cases. Failed and pending runs are
included; known costs exclude unpriced charges. The
[screenshot context](assets/screenshots/README.md) identifies the recorded cohort.

![Elapsed time and modeled analyst effort](assets/screenshots/time-and-effort-dark-hover.jpg)

Queue delay and analyst handling are modeled. Screenshot context includes the
saved cohort, outcomes, and measurement limits.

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
