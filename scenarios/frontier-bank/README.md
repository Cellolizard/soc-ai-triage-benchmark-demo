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

## Incident families

| Family | Cases | Process |
| --- | --- | --- |
| Phishing | 8 | Credential theft, payload execution, payment fraud, and ambiguous findings. |
| [Endpoint malware](endpoint-malware/README.md) | 3 | Ordinary workstations, protected servers, and uncertain cloud hosts. |
| [Compromised cloud workload](compromised-cloud-workload/README.md) | 1 | Unauthorized configuration with execution and data-access gaps. |
| [Insider risk](insider-risk/README.md) | 1 | Internal data staging with unclear export authorization. |
| [DLP/exfiltration](dlp-exfiltration/README.md) | 1 | A blocked external upload without evidence of completed delivery. |

Each family starts with default enrichment and adds scoped lookups. The pinned
[five-family experiment](../../experiments/frontier-bank/README.md) compares the
same scenario across the five architectures before aggregating across families.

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

## Endpoint-malware cases

These cases test identification and containment across ordinary, protected, and
cloud-hosted assets. The shared [endpoint-malware procedure](../../sops/frontier-bank/endpoint-malware/README.md)
defines the response process; profile data supplies synthetic evidence and
simulated approvals.

| Scenario | File | Purpose |
| --- | --- | --- |
| `frontier-endpoint-malware-workstation-001` | [Ordinary workstation](endpoint-malware/ordinary-workstation.json) | Confirmed payload execution on a managed developer workstation. |
| `frontier-endpoint-malware-server-001` | [Protected server](endpoint-malware/protected-server.json) | Confirmed execution on a protected payment server. |
| `frontier-endpoint-malware-cloud-workload-001` | [Cloud workload](endpoint-malware/cloud-workload-uncertain.json) | Suspicious activity with missing endpoint execution evidence. |

## Compromised cloud workload cases

| Scenario | File | Purpose |
| --- | --- | --- |
| `frontier-cloud-workload-gce-compromise-001` | [Compute Engine compromise](compromised-cloud-workload/gce-compromise-initial.json) | Unauthorized startup metadata on a protected ledger VM; network containment, guest execution, and data exposure remain unknown. |

The case uses a fictional bank Security Command Center source. Its finding name
and category are synthetic and do not represent a built-in Google detector.
Cloud Audit Logs and the current instance record establish the metadata change;
an identity-bound ServiceNow review records that the change was unauthorized.

## Enrichment lookups

The `soc_demo.lookup_catalog` module provides a shared lookup catalog for
API-backed planners and mocked MCP tools. These are read-only simulated
capabilities, not vendor API schemas.

| Tool | Provider | Operation | Target |
| --- | --- | --- | --- |
| `lookup_url_reputation` | Google Threat Intelligence | `url_lookup` | Complete URL |
| `lookup_domain_reputation` | Google Threat Intelligence | `domain_lookup` | Domain name |
| `lookup_ip_reputation` | Google Threat Intelligence | `ip_lookup` | IP address |
| `lookup_file_reputation` | VirusTotal | `file_hash_lookup` | File hash |
| `lookup_host_context` | CrowdStrike | `host_lookup` | Host ID |
| `lookup_identity_context` | Frontier Identity Directory | `user_lookup` | Workforce user ID |
| `lookup_supplier_context` | Frontier Procurement Directory | `supplier_lookup` | Supplier domain |
| `lookup_payment_context` | Frontier Treasury System | `payment_lookup` | Payment ID |
| `lookup_cloud_resource_context` | Google Cloud | `resource_lookup` | Canonical cloud resource name |
| `lookup_cloud_instance_context` | Google Cloud | `instance_lookup` | Compute Engine instance resource name |
| `lookup_cloud_network_policy` | Google Cloud | `network_policy_lookup` | Compute Engine instance resource name |
| `lookup_cloud_activity` | Google Cloud | `audit_log_lookup` | Principal ID |
| `lookup_data_profile` | Google Sensitive Data Protection | `data_profile_lookup` | Dataset resource name |
| `lookup_change_record` | ServiceNow | `change_record_lookup` | Change ID |
| `lookup_export_scope` | Frontier Data Access Registry | `export_scope_lookup` | Staging bucket URI |
| `lookup_dlp_activity` | Microsoft Purview Endpoint DLP | `dlp_activity_lookup` | Attempt ID |
| `lookup_file_lineage` | Frontier File Registry | `file_lineage_lookup` | SHA-256 hash |

Use `enrichment_step(tool_name, target)` to construct an API enrichment
step for a selected lookup. Step IDs are stable for the same lookup and exact
target. Fixture matching uses the provider, operation, and target without a
fixture ID hint. Targets are not normalized by the catalog.

Use `mcp_tools()` to expose the same tool declarations for every case.
The declarations contain no fixture targets, results, or expert labels. Each
tool accepts only `target`; undeclared arguments are rejected before lookup.
LLM-only receives results after requesting tools, while API-backed arms receive
precomputed results from their selected enrichment plan.

The catalog does not choose the baseline enrichment plan or interpret evidence.
Profile settings pin `LOOKUP_CATALOG_VERSION` and the default-enrichment version.
Run records retain each attempted lookup and its returned evidence.
Google Cloud resource context establishes resource attributes only; ServiceNow
CMDB remains the authoritative source for business ownership and classification.
Unavailable evidence requires an explicit fixture outcome. An unmatched request
is a fixture configuration error, not evidence of a benign result.

## Default enrichment coverage

The version 1.1 and later cases provide fixtures for every lookup selected by
`DefaultEnrichmentPlanner`. Ten domain or identity lookups explicitly return
`missing` evidence with no response body. They do not establish a benign verdict,
a directory match, or an account's privileges. This includes the payment
counterparty represented as a user entity in the pending BEC case.

These missing-evidence fixtures model one request each and reuse the existing
illustrative operation latency: 95 ms for domain reputation and 45 ms for
identity context. Their costs are unknown (`null`), not zero. Total-cost comparisons
remain incomplete until those charges are configured. Existing findings and
expert judgments are unchanged.

## Investigation coverage

`PhishingInvestigationPlanner` adds payment, supplier, and cloud-audit queries
based on case events and completed default evidence. The eight cases cover
payment-state lookup, independent supplier records, privileged cloud activity,
and cases that need no additional query from these rules. This coverage does not
constitute a complete phishing investigation or response policy.

The pending and sent BEC scenarios at version 1.2 and later include an explicit
missing supplier-directory result with no response body and an unknown cost.
Each models one request at the existing illustrative supplier-query latency of
40 ms. Missing supplier records do not negate the independent verification events
already in the cases. Existing findings and expert judgments are unchanged.

The pending BEC scenario at version 1.3 includes the instruction's material terms
and a recorded scope review that predates case opening. The `bec-replay` profile
declares the accepted audit-record source and signer authority, then collects a
separate recorded supplier denial through simulated human work. The profile pins
the exact instruction content; the collected sign-off is runtime evidence, not
initial case context. The older Boolean supplier-verification event is not a
qualified sign-off under the assessment rules. Expert labels are unchanged.
