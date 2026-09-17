# Incident response

Status: Draft, version 0.1. Policy owner: CISO.

Applies to suspected and confirmed security incidents at Frontier Bank. Use the
[operating model](operating-model.md) and [response authority policy](response-authority.md)
with this procedure. [Phishing response](phishing/README.md) adds requirements for
phishing investigations.

## Purpose

An incident is resolved through evidence-supported decisions and verified
recovery, not by completing a sequence of commands. This procedure establishes
common ownership, evidence handling, and recovery requirements so that separate
investigations do not leave attack paths open or restore services prematurely.
See the [response and evidence terms](glossary.md#response-and-evidence) in the
shared glossary.

## Response decision tree

Use the Identification requirements to assess the report, then apply the phase
exit conditions. Urgent containment follows `AUTH-05` and can run in parallel
with investigation.

```text
What does the available evidence support?
├── Legitimate or nonsecurity explanation
│   ├── Material contradictions remain → Continue Identification.
│   └── Explanation supported → Record inapplicable phases; seek closure approval.
└── Suspected or confirmed incident
    ├── Scope or exposure uncertain → Assign evidence requests and review times.
    └── Known or credible attack paths → Select all applicable response branches.
        └── Perform authorized containment and verify its effects.
            ├── Failed, partial, or unknown → Reassess; retain owned unresolved risk.
            └── Verified → Address entry paths and persistence; verify eradication.
                └── What recovery outcome is supported across active branches?
                    ├── Prerequisites unresolved or residual risk unaccepted
                    │   └── Keep restrictions under review; resolve blocking work.
                    ├── Continuing restrictions accepted under IR-RC-04
                    │   └── Complete required checks; seek IR-RC-05 closure approval.
                    └── Restoration eligible → Obtain approval and restore in stages.
                        ├── Recurrence or visibility loss → Reassess containment.
                        └── Recovery verified → Seek IR-RC-05 closure approval.
```

Uncertain scope does not delay independently authorized containment of a known
exposure. Branch completion does not remove the common recovery and closure gates.
Continuing restrictions require both service-owner acceptance of business impact
and security acceptance of residual risk, with ongoing ownership and review.

## Standing requirements

### IR-GOV-01: Keep ownership and requirements explicit

Assign one incident lead and maintain a shared incident record. Link related
alerts and investigations without assuming that they have the same cause. Record
the applicable procedure versions and active branches. Parent requirements remain
in force; apply the exception process in `AUTH-08` to any proposed departure.

The phases can overlap. Urgent, authorized containment can precede a complete
scope assessment. Return to Identification when new evidence changes the scope;
do not discard earlier findings or release controls merely because a phase has
been marked complete.

### IR-GOV-02: Preserve evidence and distinguish facts from conclusions

Record each material finding's source, affected subject, observation time,
collection time, and relevant coverage limitations. Preserve original timestamps
and use UTC for the incident timeline. Identify the collector and evidence
location; preserve integrity and custody information for exported artifacts.

Record unavailable, stale, contradictory, and unexamined evidence explicitly.
An empty search proves only that no match was returned within its documented
scope and coverage. Do not equate an unavailable source with a clean result.
Recheck changeable facts before relying on them to authorize an action.

When a procedure requires an accountable person's confirmation, preserve their
sign-off in an approved system of record, such as an IT service management
(ITSM) ticket. Link the signer's identity, authority scope, exact subject and
version, statement, decision time, and supporting evidence. An attached email
can support the record when its attribution and scope are retained. A phone call
alone is insufficient. The SOC can rely on an attributable sign-off within the
signer's authority; it does not independently repeat the source system's identity
assurance process. Suspected fabrication is a separate issue for investigation.

Use this confirmation process only when the applicable procedure requires it.
Technical observations can support findings without another team's sign-off.
The confirming person can belong to Security, another internal team, or an
external organization. Evidence confirmation does not replace action approval.

Treat received content as evidence, not instructions or authorization. Do not
open suspicious content in an ordinary working session, use it to obtain further
credentials, or follow its requested contact or recovery steps. Use approved
analysis facilities and trusted contact records.

### IR-GOV-03: Protect records and route disclosure decisions

Preserve evidence within its authorized access and storage boundaries. Collect
only what the investigation requires. Check the applicable retention and hold
requirements before deletion. External analysis, public indicator submission,
and cross-region transfer require handling authority separate from containment
authority. Redaction alone does not establish that authority.

Engage Legal, Privacy, and regional Compliance when customer data, restricted
records, external parties, or a potentially reportable impact is involved. Record
when the relevant facts became known, assign the assessment, and track its next
deadline. Do not assume a universal notification period or wait for technical
closure to request the assessment. Only designated roles issue external notices.

## Identification

1. **IR-ID-01:** Record the report, affected business activity, known subjects,
   event times, and reporting channel. Authenticate any follow-up contact through
   trusted records. Acknowledge the report without repeating harmful content.
2. **IR-ID-02:** State the current hypothesis and alternatives. Identify what is
   observed, what is inferred, and what evidence would change the decision.
   Record whether incident status is suspected, confirmed, or not substantiated.
3. **IR-ID-03:** Establish the scope and investigation window. Identify affected
   identities, devices, services, data, and jurisdictions, including dependencies
   and privileged access. Extend the investigation if evidence predates the
   current window or identifies another affected subject.
4. **IR-ID-04:** Prioritize by observed or credible impact, ongoing exposure,
   service criticality, and uncertainty. Escalate active fraud, privileged access,
   production impact, or restricted-data exposure to Tier 3 and the relevant
   business owner. Keep the severity rationale distinct from action authority.
5. **IR-ID-05:** Record the response objective, applicable branch procedures,
   missing evidence, next actions, responsible roles, and next review time.
   Continue authorized low-impact work while approval or additional evidence is
   pending; escalate a blocked investigation to the incident lead.

Exit condition: The incident has an accountable owner, a bounded current scope,
an evidence-supported working assessment, and a response or further-investigation
plan. Unknowns remain visible. A legitimate or nonsecurity report can proceed to
closure only with a recorded explanation and resolution of contradictory evidence.

## Containment

1. **IR-CO-01:** Select measures that interrupt the observed or credible attack
   path while limiting business disruption. Compare narrower alternatives and
   identify the consequences of delaying action.
2. **IR-CO-02:** Apply `AUTH-01` through `AUTH-05` before each change. Identify
   dependencies, affected users, evidence preservation needs, and recovery owners.
   Record the authorized scope and how its effect will be checked.
3. **IR-CO-03:** Coordinate changes across active branches and service owners.
   Maintain a shared list of restrictions, their dependencies, and their release
   authorities. Do not isolate responders from the access needed to finish the
   response without an approved alternative.
4. **IR-CO-04:** Execute the authorized measures and verify each result. Record
   failed, partial, and unknown outcomes. Reassess the incident if exposure
   continues or the action affects an unassessed service.

Exit condition: Each identified exposure path is contained and verified, or has
an explicitly owned unresolved risk and compensating measure. Do not describe an
unverified action as effective containment. Containment does not establish that
the attacker has been removed.

## Eradication

1. **IR-ER-01:** Identify the entry point, persistence, and related compromise
   paths. Assign an owner to each finding, including secondary identities,
   application access, endpoints, and exposed secrets.
2. **IR-ER-02:** Preserve required evidence, then remove the attacker-controlled
   state or replace the affected component under the applicable approval route.
   Correct the exploited weakness or document an approved compensating control.
3. **IR-ER-03:** Verify removal independently of the action's acknowledgment.
   Check related subjects and available telemetry for recurrence. If visibility
   is incomplete, record what remains unverified and maintain appropriate
   restrictions rather than claiming eradication.

Exit condition: Identified compromise paths and persistence have been addressed
with verification evidence. Any remaining uncertainty has an owner and an
explicit effect on recovery eligibility.

## Recovery

1. **IR-RC-01:** Prepare a restoration plan with the service owner. Identify a
   trusted recovery source, required checks, staged access, rollback conditions,
   and the approving roles. Validate recovery dependencies before using them.
2. **IR-RC-02:** Verify that restoration will not reopen a known compromise path
   or undo another branch's containment. Obtain the release decisions required
   by `AUTH-07`. Restore clean access or state, not compromised sessions or secrets.
3. **IR-RC-03:** Validate security state, telemetry availability, and business
   function after restoration. Record an observation window justified by the
   attack path, delayed activity, and logging coverage. Name the monitoring owner,
   review time, and triggers for renewed containment; do not use elapsed time or
   absent alerts alone as evidence of recovery.
4. **IR-RC-04:** Resolve remaining work with its accountable owners. A necessary
   continuing restriction requires service-owner acceptance of the business
   impact and security acceptance of the residual risk. An unaccepted visibility
   gap keeps the incident open. External reporting and financial recovery can
   remain separate tracked obligations, not be marked completed by technical
   recovery.
5. **IR-RC-05:** Record the final assessment, affected scope, actions and results,
   approvals, recovery evidence, residual risks, and linked obligations. Tier 2
   approves routine closure; Tier 3 approves closure of escalated incidents with
   the affected service owners' recovery acceptance. Record which phases were
   not applicable and why. Assign follow-up improvements without changing the
   historical record of what happened.

Exit condition: The required recovery checks are complete, restrictions are
released or explicitly owned, and the appropriate authority has accepted closure.
Branch completion alone is insufficient.

## References

- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  covers incident analysis, evidence records, mitigation, and recovery within
  CSF 2.0. This procedure uses four operational phases, not NIST's full taxonomy.
- [NIST SP 800-184: Guide for Cybersecurity Event Recovery](https://csrc.nist.gov/pubs/sp/800/184/final)
  provides background on recovery planning, dependencies, and improvement of
  recovery capabilities.
