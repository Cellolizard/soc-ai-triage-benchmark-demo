# Response authority

Status: Draft, version 0.1. Policy owner: CISO and CIO.

Applies to [Incident response](incident-response.md) and all child procedures.
Financial decisions remain subject to the separate payment authority described
in the [operating model](operating-model.md).

## Purpose

Containment can prevent harm while also interrupting legitimate business. This
policy separates incident urgency from permission to change a system or payment.
It defines who can authorize an action, what scope that decision covers, and how
to verify and reverse its effects. See the [authority terms](glossary.md#authority-and-ownership)
in the shared glossary.

## Authority decision tree

Apply this tree to each proposed action, not to the incident as a whole. The full
conditions in `AUTH-01` through `AUTH-05` govern the decision.

```text
What does the proposed action affect?
├── A payment or beneficiary instruction
│   └── F: Refer to authorized payment personnel; Security cannot approve.
├── Evidence or investigation only, within existing authorized access
│   └── A0: Investigate and preserve within that authorization.
└── A system, access path, message, or other operational state
    ├── Scope, impact, ownership, or handling authority unresolved
    │   └── Keep disputed scope pending; escalate and use authorized alternatives.
    ├── Critical, privileged, shared, production, enclave, broad, or destructive effect
    │   └── A3: Obtain Tier 3 and accountable owner approval, plus Legal if needed.
    ├── Exact-message quarantine meets every AUTH-03 condition
    │   └── A1: Record eligibility and execute within standing authority.
    ├── Bounded change eligible for A2
    │   └── Obtain independent Tier 2 approval before execution.
    └── No established route
        └── Escalate; do not infer permission from system access.
```

Expanded evidence access or external submission needs a separate authorization;
it is not A0 merely because it supports investigation. If normal approval is
unavailable during active harm, use `AUTH-05`, not an assumed lower class. Verify
effects under `AUTH-06` and obtain release authority under `AUTH-07`.

## AUTH-01: Assess the action, not only the incident

Before changing a system, identify the exact targets, supporting evidence,
expected effect, affected services, dependencies, reversal or recovery method,
and verification method. Rate the action by its potential consequences, not by
the severity label on the alert. A reversible configuration change can still
cause an irreversible business loss.

Use the highest applicable class. Unknown criticality, ownership, dependencies,
or evidence-handling authority excludes standing authority. Escalate the disputed
scope; continue independently authorized investigation and narrower containment.
Do not divide a broad change into smaller requests to avoid its approval route.

## AUTH-02: Select an authority route

| Class | Permitted scope | Required authority |
| --- | --- | --- |
| A0: Investigation | Read and preserve evidence already within the responder's authorized access; search approved telemetry; contact affected staff through trusted channels. | Existing role and evidence-access authorization. No new response approval. Expanded access or external submission requires a separate decision. |
| A1: Bounded message containment | Reversibly quarantine an enumerated set of confirmed malicious messages in ordinary workforce mailboxes, subject to every A1 condition. | Standing authority under this policy. An authorized responder or service can execute without a new per-action human approval. |
| A2: Individual access or device disruption | Restrict an ordinary workforce identity; revoke its sessions; isolate a noncritical managed endpoint; remove verified malicious account changes; apply a narrowly scoped message or destination rule. | Tier 2 approval before execution. The appropriate IT team owns execution and restoration. Escalate protected targets to A3. |
| A3: Critical, broad, or destructive change | Affect a critical service, privileged or shared identity, shared mailbox, production workload, sensitive enclave, or broad delivery/network scope; rebuild a device or destroy evidence-bearing material. | Tier 3 incident lead and accountable IT or business service owner approval before execution. Obtain Legal approval for any affected preservation or handling obligation. |
| F: Financial control | Hold, cancel, recall, reroute, or release a payment; change beneficiary instructions. | Authorized payment personnel acting under financial controls. Security can request action and supply evidence but cannot grant financial authority. |

Independent approval means the requester cannot approve their own A2 or A3 action.
One person cannot satisfy both approval roles for an A3 change. System permissions
alone do not establish approval. The named operational roles apply equally to
manual and automated execution; an automated service cannot supply a required
human approval.

## AUTH-03: Limit standing message-containment authority

A1 applies only when all of these conditions hold:

- The phishing investigation records why the message is malicious, with evidence
  tied to its content or destination. A report, sender match, or reputation label
  without supporting context is insufficient.
- The target list contains exact message instances and recipients. Preview the
  matches and record the count before execution. A subject line, display name,
  domain, or message identifier alone does not establish a safe match.
- Every target is an ordinary workforce mailbox. Shared, privileged, payment,
  customer-service, and legally restricted mailboxes are excluded. Unknown
  classification is excluded.
- Preservation and restoration are available for every target in the authorized
  evidence location. Quarantine does not permanently delete the message, erase
  its audit trail, or defeat a preservation obligation.
- The change does not alter mail flow, sender reputation, domain rules, identity
  access, or device access. Its service effect is limited to the listed messages.
- The action is linked to an incident owner, and its outcome can be verified for
  each message. A new match requires a new scope check; approval of a search is
  not approval of an expanding result set.

If a condition fails, seek the applicable A2 or A3 decision. Do not downgrade the
condition or classify an uncertain message as malicious to obtain authority.

## AUTH-04: Record and revalidate approval

Record the approver, role, incident, action, targets, evidence basis, conditions,
decision time, validity period, and review deadline. A denial or request for more
information does not authorize execution. An expired decision requires renewal.

Immediately before execution, confirm that the target list, dependencies,
evidence, and intended effect still match the decision. New targets, a changed
action, or changed material facts require a new approval. Do not silently broaden
an exact destination block to a shared host, domain, address range, or tenant.

For A0 and A1, record the standing policy and the facts establishing eligibility
instead of inventing a per-action approval. Assign an accountable operator or
service identity and retain the result of the eligibility check.

## AUTH-05: Handle urgent containment

Do not wait for a complete investigation to perform an already authorized action
that limits credible ongoing harm. Preserve the evidence available without
unreasonably delaying that action; record any evidence lost through the decision.

If normal A2 or A3 approval is unavailable and delay risks active compromise,
escalate to the CISO duty delegate. The delegate can authorize a named, time-bounded
security measure within their authority. A change affecting a critical or shared
service also requires the CIO duty delegate's approval. Record the observed harm,
alternatives, expected business impact, scope, approvers, and reassessment time
before execution. An authenticated emergency communication is sufficient to
capture the decision; it must be added to the incident record.

Emergency security authority does not authorize payment decisions, disregard a
legal hold, expand evidence access, or make an external disclosure. If the required
authority remains unavailable, keep the action pending, escalate through incident
command, and continue authorized alternatives. Silence is not break-glass authority.

## AUTH-06: Verify effects and control retries

Distinguish requested, approved, attempted, and verified actions. Verify the
result against the intended target state, not only a successful command response.
Record partial success and unexpected effects separately for each target.

If an outcome is unknown, check current state before retrying. Do not repeat a
destructive or disruptive action blindly. Stop expanding the change if its scope
or consequences differ from the approved plan, and notify the approving roles.

## AUTH-07: Release restrictions deliberately

Assign every restriction an owner, review deadline, recovery prerequisites, and
release authority when it is created. Reassessment deadlines trigger review and
escalation, not automatic restoration of potentially unsafe access.

A1 releases require Tier 2 verification that the message is legitimate or that a
safe restoration is justified. A2 releases require Tier 2 approval and the
responsible IT team's verification. A3 releases require the Tier 3 lead and
service owner. Payment holds remain under financial authority. A verified safe
copy can support business recovery without restoring executable malicious content.

Restoration must not undo containment required by another active branch. Unknown
recovery state keeps the restriction under review; it is not evidence of safety.
Escalate an unresolved business outage to the service owner and duty delegates.

## AUTH-08: Keep exceptions explicit

An operational exception must identify the affected requirement, policy version,
reason, scope, compensating controls, accountable owner, and expiry or review
condition. Obtain the policy owner's decision and any additional service, legal,
or financial authority. The incident lead cannot waive a control outside their
delegation. Do not use an exception to rewrite a parent requirement without its
explicit reference and rationale.

## References

- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  provides incident-management and response-coordination guidance. The A0–A3
  and F classes, approvers, and standing authority are Frontier Bank policy,
  not a NIST authorization scheme.
- [FBI business email compromise guidance](https://www.ic3.gov/CrimeInfo/BEC)
  explains financial-institution contact for suspected payment fraud. It does
  not delegate payment authority to technical responders.
