# Data loss and exfiltration response

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Incident response](../incident-response.md). Inherits
[Response authority](../response-authority.md), [Operating model](../operating-model.md),
and the shared [glossary](../glossary.md). All requirements are additive. No parent
requirements are overridden. This is a synthetic Frontier Bank procedure shared
by all response architectures.

## Why this procedure exists

A data protection alert can establish an attempted transfer, a policy match, or
an enforced restriction. Each observation answers a different question. The SOC
must determine the affected information, authorization, and supported transfer
outcome before proposing a response. Incorrectly treating a blocked upload as
confirmed disclosure can disrupt legitimate work and misstate customer impact.

This procedure covers suspected sensitive-data movement within or outside bank
boundaries. Use [Blocked endpoint upload](blocked-upload.md) when an endpoint
control reports a prevented upload. Investigate technical evidence internally
where it is sufficient. Request accountable confirmation only for unresolved
business authorization or decisions that require it.

The simulation represents all four IDER phases and stops at containment decisions
and handoff. Eradication and recovery requirements describe downstream work;
they do not establish that remediation or restoration occurred.

## Decision tree

```text
Can the event be tied to a subject, data item, and transfer operation?
├── No → Preserve the report; resolve identity and provenance; retain unknowns.
└── Yes
    ├── Actual enforcement records a block → Follow the blocked-upload branch.
    ├── Transfer completion independently supported → Scope possible disclosure.
    └── Audit, override, partial, or ambiguous result → Investigate the outcome.

Does authorization cover this data, operation, destination, and time?
├── Yes → Resolve contradictions and record the supported business purpose.
├── No → Assess the policy violation and further exposure separately.
└── Unknown → Check approved records; assign unresolved authorization internally.

Is a further response justified by separate evidence?
├── No → Preserve existing controls and evidence; record a bounded handoff.
└── Yes → Scope the action, obtain authority, and verify the permitted effects.
```

## Identification

1. **DLP-ID-01:** Preserve the alert and underlying event identifiers, source,
   observation and collection times, user, device, file identity, operation,
   destination, policy version, rule, and observed result. Resolve conflicting
   identities and distinguish the signed-in principal from the person responsible
   for an action. Do not treat alert severity as a transfer outcome.
2. **DLP-ID-02:** Establish data classification from attributable inspection or
   classification records tied to the affected item or source. Retain finding
   references, scope, and confidence without copying unnecessary sensitive rows.
   Record the legal entity, data location, and handling restrictions when known.
   Follow IR-GOV-03 for disclosure and regional review; do not infer a reporting
   deadline or permission to move evidence across jurisdictions.
3. **DLP-ID-03:** Trace source and file lineage using available BigQuery job and
   table references, Cloud Storage object generations, file hashes, export or
   download records, and endpoint file observations. Record transformations and
   missing links. A filename alone does not establish that the local CSV contains
   the source data. Internal staging does not establish an external transfer.
4. **DLP-ID-04:** Compare the operation with the ServiceNow change record's scope,
   approved data, subject, destination, time window, and attributable sign-off.
   Permission to query a dataset does not authorize an external transfer. An
   unrelated, incomplete, or expired record leaves authorization unresolved.
   Obtain a scoped, auditable clarification when records cannot settle the
   question; technical findings do not require outside confirmation by default.
5. **DLP-ID-05:** Document evidence coverage by source, resource, time window,
   collection access, and retention. Check BigQuery event coverage and establish
   Cloud Storage Data Access logging for relevant reads and writes before relying
   on their absence. Distinguish unavailable logs from a search with no results.
   Assess earlier transfers, alternate paths, and recipient access separately;
   do not extrapolate from one observed attempt to all activity.

Exit condition: The case identifies the supported data movement, authorization
status, affected scope, and evidence gaps without overstating exposure or intent.

## Containment

1. **DLP-CO-01:** Determine whether an existing control blocked the observed
   operation and whether credible exposure remains. Preserve the existing block
   and supporting records. Do not disable, bypass, or retry the restriction to
   test whether the transfer would succeed. A historical block does not establish
   current protection against every path.
2. **DLP-CO-02:** Require separate evidence and an action-specific AUTH-01 through
   AUTH-05 decision for additional host, identity, destination, or data-access
   restrictions. Bind each approved change to exact targets and expected effects.
   A DLP alert does not itself authorize disruption or an expanded investigation.
3. **DLP-CO-03:** Record the containment decision, supporting evidence, existing
   control, any proposed action, unresolved risk, and responsible owner. A decision
   to preserve an existing block is distinct from executing a new control.
   Record the next review time and handoff acceptance; retain pending work until
   an accountable recipient accepts it.

Exit condition: Verified controls and remaining exposure have a bounded decision
and accountable follow-up. No new mutation is required when the evidence supports
preserving the existing restriction and continuing investigation.

## Eradication

1. **DLP-ER-01:** Determine whether evidence establishes an unauthorized copy,
   exposed access material, compromised endpoint, or a control weakness requiring
   remediation. If the supported finding is only a blocked attempt, record why
   eradication is not currently indicated and what evidence would reopen it.
2. **DLP-ER-02:** Obtain applicable authority before deleting copies, changing
   permissions, rebuilding hosts, or modifying data protection policy. Preserve
   evidence and holds first. Verify any approved remediation separately from its
   acknowledgment; keep unverified copies and disclosure questions open.

Exit condition: Necessary remediation has verified results, or its inapplicability
or outstanding work is documented. The containment simulation records a handoff,
not completion of these checks.

## Recovery

1. **DLP-RC-01:** Retain existing data protection controls. Any exception, policy
   change, or release of an incident restriction needs the applicable AUTH-07 or
   AUTH-08 decision and evidence that it will not reopen the exposure. A business
   request or resolved alert does not authorize releasing data.
2. **DLP-RC-02:** If service or access was changed, verify approved restoration,
   business function, and monitoring with its owner. If nothing was changed,
   record that no restoration is needed; assign a scoped monitoring window and
   triggers for renewed investigation rather than claiming a restored system.
3. **DLP-RC-03:** Apply IR-RC-04 and IR-RC-05 to residual risk, linked data or
   insider investigations, regional assessments, and closure. Record the bounded
   outcome and unresolved questions. A prevented operation does not close the
   investigation or resolve independent disclosure obligations.

Exit condition: Recovery checks are verified or documented as inapplicable, and
closure follows the parent's authority and ownership requirements.

## Glossary

| Term | Meaning in this procedure |
| --- | --- |
| DLP | Data loss prevention: controls that detect or restrict data handling. |
| Blocked attempt | An operation prevented by an observed enforcement action within its recorded scope. |
| Lineage | Evidence connecting a source, transformations, and a specific resulting data item. |
| Disclosure | Supported exposure of information to a recipient outside its authorized scope. |
| Authorization | Recorded permission covering the specific data, operation, destination, subject, and time. |
| Intent | A conclusion about purpose that requires evidence beyond a policy match or blocked operation. |

## References

- [BigQuery audit logs](https://docs.cloud.google.com/bigquery/docs/reference/auditlogs)
  describes job and data events and logging limitations.
- [Cloud Storage audit logging](https://docs.cloud.google.com/storage/docs/audit-logging)
  describes Data Access logs and their configuration requirements.
- [Endpoint DLP settings](https://learn.microsoft.com/en-us/purview/dlp-configure-endpoint-settings)
  describes browser, destination, and activity restrictions.
- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  provides incident response guidance. Frontier uses IDER as its operational
  structure; its authority classes are local policy.
