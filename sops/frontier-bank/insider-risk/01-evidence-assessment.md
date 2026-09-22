# Internal data-access evidence assessment

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Insider-risk response](README.md). No parent requirements are overridden.

## Purpose

Establish which activity occurred and what authorized it. A query, a completed
export, and a read of the exported object are separate events. Correlate their
records without treating one as proof of the others. All evidence is synthetic.

## Evidence decision tree

```text
Does the record identify a completed operation and exact resource?
├── No → Record attempted, failed, pending, or unknown activity as supported.
└── Yes → Correlate principal, job, resource, destination, and event time.
    ├── Internal object creation established → Record internal staging only.
    └── Destination or lineage unresolved → Keep movement scope unknown.

Does the authorization record cover this export?
├── Yes, with attributable scope and valid time → Record supported authorization.
├── Explicitly excludes this activity → Record the documented scope mismatch.
└── Query-only, missing, stale, or contradictory → Keep export authority unknown.
```

## Requirements

1. **IN-EV-01:** Correlate Cloud Audit Logs and job records by project, location,
   job ID, principal, delegation chain where available, source tables, destination
   URI, operation, status, and event time. Match Cloud Storage writes to the exact
   bucket, object, and generation. Establish bank ownership from resource records,
   not a familiar bucket name. Record unsupported lineage as unknown.
2. **IN-EV-02:** Record logging coverage, enabled categories, service and method,
   time range, filters, exclusions, retention, delivery delay, and reader access.
   Cloud Storage Data Access logging must be explicitly established for relevant
   writes and reads. BigQuery audit records have documented omissions; a failed
   job need not produce table read or change events. An empty search without
   sufficient coverage does not prove that an export or subsequent access did
   not occur.
3. **IN-EV-03:** Use Sensitive Data Protection findings as classification evidence.
   Record the profiled resource, profile time, scope, detected categories, and
   limitations. A source-table profile does not prove that a particular exported
   object contains all classified fields. Establish object lineage and contents
   through authorized evidence, or keep that conclusion unknown. Preserve only
   the data needed for the investigation.
4. **IN-EV-04:** Compare the ServiceNow change record with the exact query and export
   separately: principal, source data, destination, purpose, permitted operations,
   time window, decision status, and approving identity. Query authorization does
   not imply export authorization. Missing, ambiguous, expired, or query-only
   authority leaves export authorization unknown. An explicit exclusion supports
   a scope mismatch. Preserve record ID, version, decision time, and attributable
   attachments; a phone call alone is insufficient.
5. **IN-EV-05:** Resolve the observed account through trusted identity records,
   including its type, owner, role, status, and delegation context. Assess service
   accounts and shared access separately from workforce identities. Unresolved
   attribution prevents a claim about the person who performed the operation.
6. **IN-EV-06:** Record further movement only when destination and transfer evidence
   support it. Internal staging does not establish external transfer, an attempted
   external transfer, malicious intent, or misconduct. If new evidence supports
   data loss or account compromise, open the corresponding branch and retain the
   distinction between observed activity and investigative hypothesis.

## Glossary

| Term | Meaning |
| --- | --- |
| Object generation | Identifier for a specific version of a Cloud Storage object. |
| Delegation chain | Available evidence of identities acting on behalf of other identities. |
| Coverage | The operations, resources, periods, and conditions for which a source can provide evidence. |

## References

- [BigQuery audit logs](https://docs.cloud.google.com/bigquery/docs/reference/auditlogs)
  describes audit metadata and logging limitations.
- [Cloud Storage audit logging](https://docs.cloud.google.com/storage/docs/audit-logging)
  describes log categories and Data Access configuration.
- [Sensitive data discovery](https://docs.cloud.google.com/sensitive-data-protection/docs/data-profiles)
  explains data profiles and sensitivity assessment.
- [Export BigQuery data](https://docs.cloud.google.com/bigquery/docs/exporting-data)
  describes export operations and required permissions.
- [Insider-risk response](README.md) defines handling, escalation, and closure.
