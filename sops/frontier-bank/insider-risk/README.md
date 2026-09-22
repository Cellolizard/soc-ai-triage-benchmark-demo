# Insider-risk response

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Incident response](../incident-response.md).

Apply [Response authority](../response-authority.md) and the
[Operating model](../operating-model.md). All parent requirements remain in force;
this procedure adds requirements and grants no exceptions. All records, systems,
approvals, and actions in this exercise are synthetic.

## Purpose

Unusual use of legitimate access can expose sensitive information or indicate a
business-process gap. Investigate the activity and its authorization before
attributing intent. This procedure covers internal data access and staging,
including a BigQuery query followed by export to bank-owned Cloud Storage.
An authorization gap can justify investigation without establishing misconduct.

Use [Evidence assessment](01-evidence-assessment.md) to establish the facts and
[Export-path restriction](02-export-path-restriction.md) for any proposed access
change. The same requirements govern analysts, playbooks, and model-assisted work.

## Decision tree

```text
Can the actor, data, operation, and destination be established?
├── No → Preserve available records; assign missing evidence and keep scope unknown.
└── Yes
    ├── Query and export both authorized; no material contradictions
    │   └── Record the explanation and seek closure under the parent procedure.
    ├── Query authorized; export authority missing or unclear
    │   └── Keep export authorization unknown; review the exact activity and records.
    └── Export demonstrably outside authority
        └── Record the mismatch; assess exposure and proportional containment.

Is there evidence of transfer beyond bank control or identity compromise?
├── Yes → Open the relevant data-loss or identity investigation with its evidence.
└── No or insufficient coverage → Do not assert either occurrence or absence.

Is an exact, supported export-path restriction justified?
├── No → Continue authorized investigation and monitoring.
└── Yes → Obtain required approvals and pass the release check before simulation.
```

## Identification

1. **IN-ID-01:** Assign an incident lead. Record the trigger, investigation window,
   principal, business service, affected data, destination, and jurisdictions.
   Preserve source records, UTC event and collection times, and collection scope.
   Apply the evidence checks in [Evidence assessment](01-evidence-assessment.md).
2. **IN-ID-02:** Assess observed access, internal staging, business authorization,
   and ongoing exposure separately. Compare the activity with attributable change
   records and approved work. Record contradictions and missing evidence; a valid
   login or technical permission does not establish business authorization.
3. **IN-ID-03:** Do not infer motive, misconduct, or external transfer from an
   unusual query, sensitive classification, internal staging, or missing approval.
   Absent evidence remains unknown. A principal identifies an account used in an
   event; it does not prove which person controlled that account. Retain legitimate
   work, process error, and identity compromise as alternatives where applicable.
4. **IN-ID-04:** Limit personnel and customer records to authorized investigative
   access. Engage Legal, Privacy, regional Compliance, or HR when the documented
   facts require their remit. Record the referral and handling restrictions;
   routine technical findings do not require outside confirmation. Do not make
   employment, disciplinary, disclosure, or notification decisions under SOC
   containment authority.

Exit condition: The record distinguishes observations, authorization findings,
exposure, coverage limits, and assigned unresolved questions.

## Containment

1. **IN-CO-01:** Compare monitoring, clarification of existing authorization, and a
   narrow export-path restriction against the evidenced exposure and business
   impact. Use [Export-path restriction](02-export-path-restriction.md) if a change
   is justified. Unknown export authorization alone does not authorize a change.
2. **IN-CO-02:** Require an independent Tier 3 incident lead and the accountable
   data or service owner to approve the exact restriction. Apply all parent
   authority and Legal requirements. A request, recommendation, or successful API
   lookup cannot supply an approval. Keep the proposal blocked when a required
   condition or approval is missing.
3. **IN-CO-03:** Preserve the original data and investigation records within their
   authorized locations. Coordinate continuity with the service owner and Cloud
   Operations. Record the release-check outcome, simulated action, verified
   effect, remaining exposure, and next review time separately.

Exit condition: Each proposed restriction is verified in the simulation or remains
explicitly blocked, failed, or unknown with an owner. Containment does not establish
intent or resolve the underlying authorization question.

## Eradication

1. **IN-ER-01:** Identify any evidenced excessive permission, unauthorized job,
   credential compromise, or workflow defect. If none is established, record this
   phase as unresolved or inapplicable with its evidence basis; do not invent an
   attacker or persistence mechanism to complete the phase.
2. **IN-ER-02:** Obtain separate authority for permanent permission changes,
   credential rotation, job removal, or deletion. Preserve evidence and applicable
   holds. A temporary export restriction does not authorize these measures.
3. **IN-ER-03:** Verify each correction against the affected path and business
   function. Keep incomplete verification visible and assign its effect on
   recovery. This exercise records eradication plans; it simulates containment
   only and must not report planned remediation as executed.

## Recovery

1. **IN-RC-01:** Require the Tier 3 lead and accountable owner to approve restoration
   under AUTH-07 after the authorization question, continuing exposure, and
   dependencies have been assessed. Preserve any restriction required by another
   investigation. A duration or review deadline is not automatic restoration.
2. **IN-RC-02:** Record staged restoration checks, a monitoring owner, a justified
   observation window, recurrence triggers, and rollback conditions. Verify both
   service function and the intended access boundary before declaring recovery.
   Record these as planned checks when restoration has not been simulated.
3. **IN-RC-03:** Apply parent closure requirements. Retain the full evidence and
   analyst or model decision trace, approval records, action results, uncertainty,
   and accepted residual risk. Separate technical closure from personnel or legal
   proceedings and track outstanding obligations with their owners.

## Glossary

| Term | Meaning |
| --- | --- |
| Internal staging | Data materialized in a bank-controlled destination; this does not establish subsequent access or transfer. |
| Business authorization | An attributable decision permitting a specified activity, dataset, destination, and time window. |
| Export path | The principal, source, destination, and effective permissions that enable a particular data movement. |
| Unknown | Available evidence does not establish the finding; neither a positive nor a negative claim is warranted. |
| Release check | The final check authorizing dispatch of a previously approved restriction; distinct from restoration of access. |

## References

- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  provides incident-response guidance. Frontier's approval roles are local policy.
- [Evidence assessment references](01-evidence-assessment.md#references) describe
  source coverage and classification limits.
- [Export-path restriction references](02-export-path-restriction.md#references)
  describe access controls and export permissions.
