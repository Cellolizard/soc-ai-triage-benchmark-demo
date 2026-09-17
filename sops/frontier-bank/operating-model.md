# Frontier Bank operating model

Status: Draft, version 0.1. Policy owner: CISO and CIO.

This model supports the [response procedures](README.md) for a multinational bank
operating in the United States, United Kingdom, Switzerland, and United Arab
Emirates. Security reports to the CISO. IT reports to the CIO; Cloud Operations is
a distinct IT team. The bank develops its financial applications and operates
separate development environments and sensitive-data enclaves.

## Purpose

Response decisions can affect payment availability, customer information, and
shared production services. This model identifies who owns those consequences
so that a technical response has accountable business and operational oversight.
See the [glossary](glossary.md) for shared terms and role abbreviations.

## Organizational responsibilities

| Role or team | Responsibility |
| --- | --- |
| SOC Tier 1 | Receive reports, preserve accessible evidence, investigate initial scope, and perform actions within standing authority. |
| SOC Tier 2 | Lead phishing investigations, assess exposure, approve bounded response actions, and coordinate related cases. |
| Incident Response, Tier 3 | Lead complex or cross-domain incidents, assess persistence, and coordinate technical recovery. |
| Incident lead | Own the incident record, dependencies, next decisions, and handovers. Tier 2 owns routine phishing; Tier 3 assumes ownership of critical or multi-domain compromise. |
| CISO duty delegate | Resolve security risk decisions, sponsor major-incident handling, and authorize emergency security measures within delegated limits. |
| CIO duty delegate | Resolve service continuity decisions and authorize emergency IT changes within delegated limits. |
| Messaging Operations | Operate corporate messaging, preserve message records, and execute approved mailbox and mail-flow changes. |
| Identity Operations | Operate workforce authentication and recovery; execute approved identity and access changes. |
| Endpoint Operations | Operate managed devices and execute approved isolation, remediation, and restoration. |
| Cloud Operations | Operate cloud infrastructure; coordinate workload containment, credential changes, and restoration with application owners. |
| Application and business service owners | Identify dependencies, validate service impact, and accept business recovery. A technical executor is not automatically the business owner. |
| Fraud Operations and authorized payment officers | Investigate transaction fraud and control payment holds, recalls, beneficiary changes, and release under separate financial authority. |
| Legal, Privacy, and regional Compliance | Determine evidence handling, preservation obligations, jurisdictional assessments, and external reporting requirements. |
| Corporate Communications | Coordinate approved external messaging with Legal and the incident lead. |

Security defines the incident response objective. IT owns the implementation and
service consequences of changes to its systems. A request from Security does not
replace a required service-owner or financial approval. Use the
[response authority policy](response-authority.md) to resolve the action's route.

## Service context

Use the following service classes when assessing response impact:

- Workforce messaging and collaboration, including personal and shared mailboxes.
- Workforce identity, privileged administration, and emergency access.
- Managed employee devices and developer workstations.
- Source control, build systems, artifact publication, and deployment services.
- Customer-facing applications, payment processing, treasury operations, and
  their shared identity and infrastructure dependencies.
- Regional stores and enclaves containing customer, payment, or other restricted
  information.

A developer workstation is not necessarily a low-impact asset. Credentials or
sessions on it can reach production or a sensitive enclave. Likewise, an
individual mailbox can support payment approvals or regulated communications.
Determine criticality from the current service and access relationships, not
from the asset's name or the employee's job title alone.

## Technology context

Google SecOps provides the security case and telemetry context. CrowdStrike
provides endpoint security capabilities. Google Cloud hosts cloud workloads, and
Google identity services form part of the identity environment. Confluence is the
document system represented by this linked collection.

The corporate messaging product and any additional identity, network, or source
control products are not specified here. Procedure requirements refer to the
capability needed, such as message trace, session revocation, or endpoint evidence.
Service-specific work instructions must identify the approved implementation
without changing the response authority or completion criteria.

## Evidence and jurisdiction

Record the affected legal entity, service owner, data location, and data category
when known. Do not infer jurisdiction solely from a user's location or an IP
address. Keep restricted content in its authorized evidence location and reference
it from the incident record where broader access is unnecessary.

Legal, Privacy, and regional Compliance own decisions about cross-border access,
external disclosure, retention, and notification obligations. This model does not
specify banking licenses, supervisory authorities, statutory deadlines, or a
global retention period. Unresolved handling authority prevents the proposed
transfer or deletion; it does not prevent authorized local preservation.

## Availability and handover

Use the current on-call directory to reach accountable owners and delegates.
Record the contact method, acknowledgment, next review time, and unresolved
decisions. An unanswered request is not approval. If a required approver is
unavailable, follow the escalation and emergency routes in the response authority
policy; do not substitute a lower-tier reviewer.

## References

- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  provides background on incident responsibilities and coordination. Frontier
  Bank's specific roles and delegations are defined in this operating model.
- [Google Cloud Audit Logs overview](https://docs.cloud.google.com/logging/docs/audit)
  describes log categories, access permissions, and configuration dependencies
  relevant to cloud evidence coverage. Available logs must be established for
  the affected service; the product's capabilities do not establish coverage.
