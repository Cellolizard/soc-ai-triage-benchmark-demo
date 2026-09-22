# Export-path restriction

Status: Draft, version 0.1. Policy owner: Head of Incident Response and Cloud Operations.

Parent: [Insider-risk response](README.md). All parent requirements remain in force.

## Purpose

Temporarily limit an evidenced export path while preserving legitimate work,
evidence, and a reversible service state. This procedure authorizes only a
synthetic containment action after approval and a release check. It does not
provide a generic Google Cloud permission that can isolate every export path.
Use [Evidence assessment](01-evidence-assessment.md) to establish the proposed scope.

## Decision tree

```text
Is the principal, resource, permission, and intended effect exact and enforceable?
├── No → Keep the action blocked; resolve scope or propose a supported alternative.
└── Yes
    ├── Owner, continuity, preservation, or reversal unresolved → Keep blocked.
    └── Preconditions documented
        ├── Required approval missing, denied, or expired → Keep blocked.
        └── Independent approvals valid → Run the release check.
            ├── Material facts changed → Block and obtain a new decision.
            └── Scope and approvals still valid → Simulate the approved action.
                ├── Effect failed, partial, or unknown → Verify state before retry.
                └── Effect verified → Retain ownership and a review deadline.
```

## Requirements

1. **IN-XP-01:** Define the exact principal, source resource, destination resource,
   permission or binding to change, enforceable scope, intended effect, start
   time, and duration. Identify the policy version and effective access through
   inherited roles, groups, and delegation. Record which export operation the
   change interrupts and its effect on other activity. A bucket prefix or object
   name is not automatically an enforceable permission boundary. If the control
   cannot express the approved scope, keep the proposal blocked; do not broaden
   it to a project, role, identity, or bucket-wide restriction without new approval.
2. **IN-XP-02:** Identify the accountable data or service owner and executing Cloud
   Operations role. Document dependencies, business continuity arrangements,
   preservation location and hold obligations, investigative access, verification
   method, and reversal plan with the prior policy state. Record recovery
   prerequisites, restoration authority, monitoring owner, and review deadline.
   Unknown ownership, impact, preservation, or reversal keeps the proposal blocked.
3. **IN-XP-03:** Obtain approval from a Tier 3 incident lead and the accountable
   data or service owner as distinct people, each independent of the requester.
   Require attributable approval records linked to the incident, proposal version,
   principal, resources, permission, scope, duration, evidence basis, conditions,
   decision time, expiry, and each signer's role and authority. Use an ITSM record
   or attributable attachment retained with that record. Verify that both decisions
   approve the same action. Denial, silence, or a request for more information is
   not approval. Obtain additional Legal authority for affected preservation or
   handling obligations under AUTH-02. An authorization record for the original
   business activity is not approval for this restriction.
4. **IN-XP-04:** Immediately before dispatch, perform a separate release check of
   current identity, resource ownership, effective permissions, policy version,
   business impact, evidence, preservation, reversal readiness, and both approval
   records. Keep missing, expired, denied, contradictory, or materially changed
   conditions blocked. Record the check time, executor identity, evidence and
   approval references, and each unmet condition. Changed scope or material facts
   require a new decision. An approval alone must not trigger the simulated action.
5. **IN-XP-05:** Execute only the released simulated action against the approved
   scope. Retain the request, action identifier, before and after state, time,
   operator, and result. Independently verify that the intended export path is
   restricted and approved continuity remains available. Record requested,
   attempted, verified, partial, failed, and unknown states accurately; a command
   acknowledgment does not establish containment. Check current state before a
   retry and stop on unexpected scope or business impact. Do not delete staged
   objects or claim that historical access was undone.
6. **IN-XP-06:** Assign ongoing review to the restriction owner. Duration expiry
   triggers review and escalation, not automatic restoration. Restoration requires
   the Tier 3 lead and accountable owner's decision under AUTH-07, current recovery
   evidence, and confirmation that other active branches still retain required
   controls. Verify service and access state after an authorized restoration;
   retain unknown outcomes and escalate unmet recovery conditions. The release
   check for initial containment is not restoration approval.

## Glossary

| Term | Meaning |
| --- | --- |
| Effective access | Permissions available through all applicable grants and identity relationships. |
| Policy version | The specific access-policy state reviewed for the proposed change. |
| Reversal | A controlled method to restore approved prior access after recovery authority is obtained. |
| Independent approval | A decision by someone other than the requester; the two required roles must have distinct signers. |

## References

- [Response authority](../response-authority.md) defines independent approval,
  urgent escalation, effect verification, and restoration requirements.
- [BigQuery export permissions](https://docs.cloud.google.com/bigquery/docs/exporting-data#required_permissions)
  describes permissions for export operations.
- [IAM policy inheritance](https://docs.cloud.google.com/iam/docs/resource-hierarchy-access-control)
  explains how parent grants affect resource access.
- [Cloud Storage IAM](https://docs.cloud.google.com/storage/docs/access-control/iam)
  describes supported access-control scopes. Validate the proposed control against
  the actual resource and policy rather than assuming an object path is sufficient.
