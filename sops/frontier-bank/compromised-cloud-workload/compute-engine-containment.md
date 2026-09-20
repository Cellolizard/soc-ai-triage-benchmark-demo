# Compute Engine containment

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Compromised cloud workload response](README.md). Inherits
[Response authority](../response-authority.md) and [Operating model](../operating-model.md).
All requirements are additive. No parent requirements are overridden.

## Purpose

Containment must limit the supported exposure without silently changing other
workloads or destroying evidence. A VM name can be reused, and a shared network
rule or service account can affect resources beyond the reported instance.
Bind the decision to current resource identity and the actual effect of the change.

## Decision tree

```text
Is the exact VM identity and affected service scope current?
├── No → Keep the disruptive proposal pending and resolve the mapping.
└── Yes
    ├── Existing restriction verified → Assess remaining paths; avoid duplicate action.
    └── New restriction justified
        ├── Scope or preservation unresolved → Resolve the gap or propose a narrower measure.
        └── Protected impact established → Obtain A3 approval for the exact plan.

Does the approved plan still match the current resource and dependencies?
├── No → Obtain a new decision.
└── Yes → Apply the authorized change and verify each intended effect.
```

## Requirements

1. **CW-VM-01:** Bind the proposal to project, zone, instance name, numeric instance
   ID, and current CI. Confirm ownership, network interfaces, instance-group
   membership, attached identities, and dependencies. A replaced instance requires
   a new scope check even when its name is unchanged.
2. **CW-VM-02:** Specify the intended traffic restrictions, retained investigation
   access, implementation scope, verification method, reversal method, and service
   effects. Cloud Operations must assess effective network policy and shared
   targets. Do not assume a tag change or an accepted API operation isolates a VM.
3. **CW-VM-03:** For production or other protected impact, obtain distinct Tier 3
   incident-lead and accountable service-owner approval under AUTH-02. Neither
   approver may be the requester. Bind decisions to the incident, exact VM, action,
   plan, evidence, validity period, and an auditable ITSM record. Obtain Legal
   approval where a preservation or handling obligation applies.
4. **CW-VM-04:** Immediately before execution, revalidate identity, approvals,
   dependencies, evidence-preservation conditions, and current restrictions. An
   approval of network containment does not authorize stopping, deleting, rebuilding,
   changing metadata, or disabling a shared service account.
5. **CW-VM-05:** Verify intended network effects and retained investigation access.
   Record failed, partial, and unknown results. Separately assess cloud API access
   and exposed credentials; a network restriction does not establish their removal.
6. **CW-VM-06:** Assign an owner and review deadline to each restriction. Restore
   only after recovery prerequisites and AUTH-07 approval. Preserve relevant state
   before an approved rebuild, and review deployment definitions for recurrence.

## References

- [Response authority](../response-authority.md) defines action approval and release.
- [Cloud workload glossary](README.md#glossary) defines evidence and identity terms.
- [Compute Engine audit logging](https://docs.cloud.google.com/compute/docs/logging/audit-logging)
  describes administrative evidence for VM operations.
