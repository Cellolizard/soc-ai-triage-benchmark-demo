# Compromised cloud workload response

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Incident response](../incident-response.md). This procedure inherits
[Response authority](../response-authority.md), [Operating model](../operating-model.md),
and the shared [glossary](../glossary.md). All requirements are additive. No parent
requirements are overridden.

## Why this procedure exists

A cloud alert can indicate an unauthorized configuration change, abuse of a
workload identity, or execution inside a workload. Those observations establish
different scopes of compromise. A change to a production ledger workload can
affect payment availability and restricted data even when only one VM is named.
This procedure separates the evidence for each exposure and coordinates the
response with Cloud Operations and the accountable service owner.

The procedure applies to suspected or confirmed cloud workload compromise.
Use [Compute Engine containment](compute-engine-containment.md) for a VM. Open
related identity, endpoint, and data investigations when their evidence warrants
it. A cloud finding alone does not establish guest execution or data disclosure.

## Decision tree

```text
Can the finding be tied to an exact resource and source evidence?
├── No → Resolve identity and evidence scope; retain unknown judgments.
└── Yes
    ├── Authorized activity supported by a scoped change record
    │   └── Resolve contradictory evidence before proposing closure.
    ├── Unauthorized control-plane change established
    │   └── Assess affected configuration and principal; propose bounded containment.
    └── Guest activity or data access suspected
        └── Correlate the relevant telemetry; record unavailable coverage.

Does containment affect production, a privileged identity, or a sensitive enclave?
├── Yes → Obtain A3 authority and assess continuity and preservation.
└── Unknown → Resolve impact; continue authorized investigation.

Are the approved restrictions verified?
├── No → Record partial or unknown outcomes; reassess before retrying.
└── Yes → Address entry paths and persistence, then evaluate controlled recovery.
```

## Identification

1. **CW-ID-01:** Preserve finding and event identifiers, source, timestamps,
   principal, method, operation result, and exact affected resource. For Compute
   Engine, record project, zone, instance name, and numeric instance ID. Distinguish
   the caller identity from the service account attached to the workload.
2. **CW-ID-02:** Correlate the reported change with observed resource state and
   authorized change records. Record who confirmed its authorization, their scope
   of responsibility, and an auditable record. API success establishes an operation
   result, not legitimate intent, guest execution, or the human using a credential.
3. **CW-ID-03:** Establish available evidence by service, log category, resource,
   time window, collection path, access, and retention. Record gaps in Data Access,
   guest, identity, and network evidence. A returned subset or an empty query is
   not proof of complete coverage. A finding's active state is not proof that an
   attack remains active.
4. **CW-ID-04:** Resolve the resource to its current ServiceNow configuration
   item, accountable owner, service dependencies, environment, and criticality.
   Record legal entity, data location, data classification, shared identities,
   and preservation obligations when known. Refer unresolved handling or reporting
   questions to Legal, Privacy, and regional Compliance.
5. **CW-ID-05:** Assess configuration integrity, guest execution, identity abuse,
   and data access separately. Scope related workloads and deployment artifacts
   within authorized access. Retain unknown findings where evidence is missing;
   do not extend a confirmed configuration change to a claim of data theft.

Exit condition: The record identifies the supported exposure, exact resource and
service scope, evidence coverage, owner, and unresolved questions.

## Containment

1. **CW-CO-01:** Select a response that limits the supported exposure. Consider
   workload traffic restrictions, correction of unauthorized configuration, and
   independently scoped identity restrictions. Explain each proposed effect and
   its limits; network containment alone does not remove cloud API access.
2. **CW-CO-02:** Apply AUTH-01 through AUTH-05 and the applicable workload branch.
   Production, critical, privileged, shared, or sensitive-enclave effects require
   A3 authority. Keep unapproved changes pending. Urgency does not create standing
   authority or waive evidence-handling obligations.
3. **CW-CO-03:** Coordinate implementation with Cloud Operations and the service
   owner. Assess failover, in-flight processing, responder access, evidence loss,
   and effects on other workloads before changing state.
4. **CW-CO-04:** Verify each intended restriction against current target state.
   Record observed effects, unresolved paths, owner, review time, and release
   authority. A completed operation or muted finding does not establish containment.

Exit condition: The supported exposure is contained with verified effects, or
unresolved risk has a named owner and next decision under the parent procedure.

## Eradication

1. **CW-ER-01:** Identify the entry path, unauthorized configuration, persistence,
   exposed access material, and affected images or deployment definitions. Preserve
   the evidence needed to distinguish the original change from later remediation.
2. **CW-ER-02:** Obtain separate approval for configuration correction, access
   changes, rebuild, or deletion. Address the identity path and deployment source
   as well as the workload. Avoid restarting a VM while untrusted startup metadata
   remains unresolved.
3. **CW-ER-03:** Verify removal of unauthorized state and validate security
   controls and telemetry. Keep unresolved identity, guest, or data questions open;
   a clean replacement does not establish the historical exposure of its predecessor.

Exit condition: Approved remediation has verified results, and remaining exposure
and recovery prerequisites are explicit.

## Recovery

1. **CW-RC-01:** Validate the recovery image, configuration, access, data integrity,
   service dependencies, and monitoring with Cloud Operations and the service owner.
   Obtain AUTH-07 release authority before restoring restricted paths.
2. **CW-RC-02:** Restore in approved stages. Monitor the observed behavior, related
   identity activity, and service function over a justified observation window.
   Recurrence or visibility loss triggers reassessment.
3. **CW-RC-03:** Record service acceptance, residual risks, continuing restrictions,
   and owners of related investigations and regulatory assessments. Apply the
   parent closure criteria; a resolved finding does not close the incident.

Exit condition: Recovery is verified and accepted, or continuing restrictions and
remaining obligations meet the parent procedure's ownership and closure conditions.

## Glossary

| Term | Meaning in this procedure |
| --- | --- |
| Control plane | APIs and configuration used to manage cloud resources. |
| Guest execution | Process activity inside a VM, supported by guest or endpoint evidence. |
| Attached service account | The identity configured for workload access to Google Cloud APIs; it need not be the caller that changed the VM. |
| Finding | A security source's report about a resource; its category and state require interpretation with supporting evidence. |
| Coverage | The established resource, service, time, and event scope of accessible evidence. |

## References

- [Cloud Audit Logs overview](https://docs.cloud.google.com/logging/docs/audit)
  explains audit categories and access requirements.
- [Compute Engine audit logging](https://docs.cloud.google.com/compute/docs/logging/audit-logging)
  identifies API methods and audit-log categories, including metadata changes.
- [Review and manage Security Command Center findings](https://docs.cloud.google.com/security-command-center/docs/review-manage-findings)
  explains findings and variation in source information.
- [Manage findings with the Security Command Center API](https://docs.cloud.google.com/security-command-center/docs/how-to-api-create-manage-findings)
  describes findings created under a security source, including custom sources.
