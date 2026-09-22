# Blocked endpoint upload

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Data loss and exfiltration response](README.md). Inherits
[Response authority](../response-authority.md) and the parent IDER requirements.
All requirements are additive. No parent requirements are overridden.

## Why this branch exists

An enforced upload block can justify preserving a working control while the SOC
investigates authorization and scope. It does not establish that the user is
malicious or that another transfer succeeded. This branch covers a synthetic
Microsoft Purview Endpoint DLP event for a sensitive CSV upload from an onboarded
Windows 11 workstation using Microsoft Edge to a restricted external destination.
Use the [parent decision tree](README.md#decision-tree) when those facts are absent
or contradictory.

## Decision tree

```text
Do the user, device, file, browser, and rule match the attempted upload?
├── No or unknown → Resolve the mismatch; do not claim verified prevention.
└── Yes
    ├── Actual block recorded with no successful override → Bound the blocked result.
    ├── Audit-only or override recorded → Establish the actual transfer outcome.
    └── Missing or conflicting outcome → Retain unknown; correlate other evidence.

Does independent evidence support further compromise or ongoing exposure?
├── No → Preserve the block; investigate internally; record decision and handoff.
└── Yes → Open the relevant response branch and obtain its action authority.

Is a business exception requested?
└── Retain the restriction pending a scoped policy-owner decision under AUTH-08.
```

## Requirements

1. **DLP-UP-01:** Verify policy applicability to both the user and device at the
   event time. Preserve Windows 11 device identity, onboarding state, Microsoft
   Edge browser evidence, policy and rule versions, relevant exclusions, and
   effective configuration. Record missing or stale evidence. Device enrollment
   or policy assignment alone does not prove the upload was prevented.
2. **DLP-UP-02:** Correlate the actual enforcement event with the file, user,
   device, operation, and restricted destination matched by the effective rule.
   Record the observed block result and any override, retry, or conflicting
   event. Distinguish enforced blocking from audit-only rules, simulation, policy
   tips, and configured actions. A rule's intended action is insufficient evidence
   of its observed effect.
3. **DLP-UP-03:** Correlate CSV classification and source lineage under DLP-ID-02
   through DLP-ID-05. Link internal BigQuery or staging records and the local file
   through attributable evidence. Compare the ServiceNow record with the attempted
   external upload, including destination and data scope. Resolve missing links
   internally or assign an evidence request without guessing their contents.
4. **DLP-UP-04:** Record a verified block only for the observed operation. A
   blocked attempt does not prove completed exfiltration, recipient access, or
   malicious intent. It also does not prove that earlier or alternate transfers
   did not occur. Keep each judgment separate and tie it to evidence and coverage.
5. **DLP-UP-05:** Do not isolate the host, disable the account, revoke sessions,
   delete the file, or broaden destination restrictions solely because this
   upload was blocked. Require separate evidence of the need for additional
   containment and the applicable approval before changing state. Preserve the
   existing restriction and continue authorized investigation when that evidence
   or authority is absent.
6. **DLP-UP-06:** For the base blocked attempt with no separately established
   exposure requiring containment, record that no response mutation is needed.
   Preserve the block and evidence, assign an investigation owner and review time,
   and record a bounded decision and handoff with acceptance status. Include
   authorization gaps, source-lineage gaps, coverage, and escalation triggers.
   Eradication and recovery follow the parent requirements when applicable;
   do not claim their completion or incident closure from this handoff.

## Glossary

| Term | Meaning in this branch |
| --- | --- |
| Effective rule | The policy configuration applicable to this user, device, activity, and destination at the event time. |
| Audit-only | A configuration that records activity without establishing prevention. |
| Override | A permitted bypass whose recorded use changes the interpretation of an initial restriction. |
| Restricted destination | The destination matched by the applicable upload restriction; a policy label alone does not prove recipient identity. |

See the [domain glossary](README.md#glossary) for lineage, disclosure, and intent.

## References

- [Get started with Endpoint DLP](https://learn.microsoft.com/en-us/purview/endpoint-dlp-getting-started)
  describes supported devices, onboarding, and policy targeting.
- [Configure Endpoint DLP settings](https://learn.microsoft.com/en-us/purview/dlp-configure-endpoint-settings)
  describes service-domain and browser restrictions and their configuration.
- [BigQuery audit logs](https://docs.cloud.google.com/bigquery/docs/reference/auditlogs)
  explains source evidence and its limitations.
- [Response authority](../response-authority.md) governs further containment,
  policy exceptions, evidence handling, and release.
