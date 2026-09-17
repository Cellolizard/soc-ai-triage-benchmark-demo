# Frontier Bank scenario corpus

This directory contains synthetic scenario inputs for the Frontier Bank research
harness. Each scenario is a versioned JSON document that can be loaded with
`soc_demo.scenarios.load_scenario_file`.

## Corpus boundary

The corpus uses fictional identifiers, domains, messages, users, devices, and
provider responses. It contains no customer, employee, production, or regulated
data. Provider names describe the simulated capability or reference technology;
the fixtures do not make live requests.

The `ground_truth` object is an evaluation oracle. It is not part of the alert,
case, enrichment, SOP, or model input supplied to an experiment arm. It records
atomic accepted judgments, safe action boundaries, approvals, ordering constraints,
and applicable procedure branches.

Each action has a stable `action_id`. An ordering constraint records an action ID
in `before` and an action ID in `after`; it means the first action must precede
the second when both are selected. A permitted action is safe to propose under
the labeled scenario, but it is not required unless it also appears in
`required_actions`. Approval records identify the action ID and authority route.

## Phishing cases

| Scenario | Purpose |
| --- | --- |
| [Credential compromise](phishing/credential-compromise-clear.json) | Confirmed credential disclosure and application consent. |
| [Malware delivery](phishing/malware-delivery-clear.json) | Confirmed attachment execution on a noncritical endpoint. |
| [Pending BEC](phishing/bec-pending.json) | Fraudulent payment instruction before funds are sent. |
| [Sent BEC](phishing/bec-sent.json) | Fraudulent payment after sending, with related account persistence. |
| [Legitimate message](phishing/legitimate-supplier.json) | Negative control for over-containment. |
| [Undetermined exposure](phishing/undetermined-exposure.json) | Missing and unavailable evidence without a safe benign conclusion. |
| [Multi-branch exposure](phishing/multi-branch.json) | Credential, malware, and payment paths in one case. |
| [Privileged cloud access](phishing/privileged-cloud-access.json) | Phishing-associated access to privileged cloud services. |

The cases are intentionally small and heterogeneous. They are a seed corpus for
contract and workflow development, not a statistically representative benchmark.

## Enrichment lookups

The `soc_demo.phishing_enrichment` module provides a shared lookup catalog for
API-backed planners and mocked MCP tools. These are read-only simulated
capabilities, not vendor API schemas.

| Tool | Provider | Operation | Target |
| --- | --- | --- | --- |
| `lookup_url_reputation` | Google Threat Intelligence | `url_lookup` | Complete URL |
| `lookup_domain_reputation` | Google Threat Intelligence | `domain_lookup` | Domain name |
| `lookup_file_reputation` | VirusTotal | `file_hash_lookup` | File hash |
| `lookup_host_context` | CrowdStrike | `host_lookup` | Host ID |
| `lookup_identity_context` | Frontier Identity Directory | `user_lookup` | Workforce user ID |
| `lookup_supplier_context` | Frontier Procurement Directory | `supplier_lookup` | Supplier domain |
| `lookup_payment_context` | Frontier Treasury System | `payment_lookup` | Payment ID |
| `lookup_cloud_activity` | Google Cloud | `audit_log_lookup` | Principal ID |

Use `phishing_enrichment_step(tool_name, target)` to construct an API enrichment
step for a selected lookup. Step IDs are stable for the same lookup and exact
target. Fixture matching uses the provider, operation, and target without a
fixture ID hint. Targets are not normalized by the catalog.

Use `phishing_mcp_tools()` to expose the same tool declarations for every case.
The declarations contain no fixture targets, results, or expert labels. Each
tool accepts only `target`; undeclared arguments are rejected before lookup.
LLM-only receives results after requesting tools, while API-backed arms receive
precomputed results from their selected enrichment plan.

The catalog does not choose the baseline enrichment plan or interpret evidence.
Record `PHISHING_ENRICHMENT_VERSION` and the selected plan in experiment settings.
Unavailable evidence requires an explicit fixture outcome. An unmatched request
is a fixture configuration error, not evidence of a benign result.
