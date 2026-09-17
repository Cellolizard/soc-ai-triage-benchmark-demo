# Payment fraud and business email compromise

Status: Draft, version 0.1. Policy owners: Head of Fraud Operations and CISO.

Parent: [Phishing response](README.md). Inherits [Incident response](../incident-response.md)
and [Response authority](../response-authority.md). No parent exceptions apply.

Use this branch for suspected deception involving payment instructions,
beneficiaries, invoices, payroll, procurement, or release of financial information.
A fraudulent request can originate from impersonation or a compromised legitimate
account. Neither malicious software nor failed email authentication is required.

## Purpose

Financial loss can progress while a technical investigation is still determining
how a deceptive instruction arrived. This procedure coordinates prompt financial
intervention with technical containment while keeping payment decisions with
authorized financial personnel. Securing a mailbox does not recover funds or
establish that an instruction is legitimate. See the [financial terms](../glossary.md#financial-response)
in the shared glossary.

## Transaction decision tree

Use current evidence from the financial owner under `BF-ID-02`. Independently
verify the instruction in parallel; incomplete attribution must not delay an
urgent referral under `BF-CO-01`.

```text
What is the current state of the potentially affected transaction?
├── Requested, prepared, approved, or queued
│   └── Ask authorized payment personnel to assess a hold or cancellation.
├── Sent or settled
│   └── Ask authorized payment personnel to initiate applicable recall or recovery.
├── Rejected
│   └── Verify that state; investigate related instructions and other transactions.
└── Unknown or stale
    └── Escalate for current financial evidence; do not assume funds are safe.

Has the financial owner verified the intervention and current state?
├── No acknowledgment → Escalate through the financial duty chain.
├── Pending, partial, or unsuccessful → Keep exposure and next review explicit.
└── Verified → Track financial controls separately from technical containment.
```

### Revalidate an instruction before release

Apply `BF-RC-01` to each proposed financial release, including after technical
account recovery.

```text
Is the instruction independently authenticated and its business purpose valid?
├── No or unresolved → Keep the restriction under financial-owner review.
└── Yes → Has the authorized financial approval chain approved release?
    ├── No → Keep release pending; technical recovery does not grant approval.
    └── Yes → Financial personnel control release and reconcile the outcome.
```

## Identification

1. **BF-ID-01:** Preserve the instruction, conversation, relevant attachments, and
   business context. Identify the purported requester, affected relationship,
   requested change, relevant approvals, and claimed urgency. Limit access to
   transaction and personal information to the authorized investigation roles.
2. **BF-ID-02:** Ask Fraud Operations and the responsible payment officers to
   establish transaction state: requested, prepared, approved, queued, sent,
   settled, rejected, or unknown. Record their evidence source and observation
   time. Transaction state can change during the investigation; an old status is
   not an adequate basis for release or containment.
3. **BF-ID-03:** Verify the business instruction through established records and
   an attributable sign-off under `IR-GOV-02`. Use controlled counterparty
   onboarding, supplier, or internal business-authority records to identify a
   designated person with authority for the relationship and instruction type.
   Counterparty Finance or Treasury contacts and internal business owners can
   attest within their recorded scope; department membership alone is not enough.
   Coordinate external contact with Fraud Operations. Do not verify a beneficiary
   change by replying to the same conversation or using contact details introduced
   by the request.

   Obtain the sign-off from an approved system of record. Preserve the record ID
   and revision, signer's identity and authority scope, instruction version and
   material terms, confirmation or denial, and signing and collection times. A
   supporting email can be attached to the record. A call or directory match
   without a recorded sign-off leaves verification unresolved. Rely on the
   record's identity attribution; do not require the SOC to authenticate the
   person again.

   Assess every instruction separately. Confirmation must cover organizational
   authorization of the exact instruction and its applicable material terms.
   An authoritative denial of a material term establishes that the instruction
   was not authorized. Denied authorship alone does not exclude a delegated
   request. Missing, partial, unavailable, withdrawn, or conflicting sign-offs
   leave that instruction unresolved; failed collection is not proof of fraud.

   If any instruction is conclusively unauthorized, retain that finding in the
   case summary while continuing work on unresolved instructions. Report all
   instructions verified only when every applicable instruction in the reviewed
   scope is confirmed. An empty search does not establish that no instruction
   requires verification. Reassess after an instruction change, sign-off
   withdrawal, relevant authority change, or new conflicting evidence. Preserve
   prior versions and findings. Verification does not validate commercial purpose
   or authorize payment release; apply `BF-RC-01` separately.
4. **BF-ID-04:** Identify related instructions and changes, including legitimate
   conversations that were altered or redirected. Open
   [Credential and session compromise](credential-compromise.md) for suspected
   internal account misuse. A compromised supplier account does not automatically
   establish compromise of a bank account or authorize changes to the supplier's
   systems.

Exit condition: The suspected fraud, current financial exposure, independent
verification status, and accountable financial owner are recorded. Do not delay
an urgent financial containment request while completing technical attribution.

## Containment

1. **BF-CO-01:** Immediately refer credible transaction exposure to the authorized
   payment officers through a trusted channel. Request their assessment of a hold,
   cancellation, or other permitted intervention. If funds have been sent, request
   that they initiate the applicable recovery or recall process with the relevant
   financial institution. A request is not proof of a hold or recovery.
2. **BF-CO-02:** Obtain and record the financial owner's acknowledgment, action,
   current transaction state, and next review time. Escalate lack of acknowledgment
   through Fraud Operations and the financial duty chain. Security must not
   execute or approve a financial action under A1, A2, A3, or emergency security
   authority.
3. **BF-CO-03:** Contain the associated message and account exposure under the
   phishing and identity procedures. Coordinate staff and counterparty contact
   with Fraud Operations. Avoid using a compromised channel for instructions or
   disclosing investigative details to a suspected attacker.
4. **BF-CO-04:** Track the financial and technical restrictions separately.
   Recheck transaction state with its owner as the event develops. Do not label
   the fraud contained solely because a mailbox is secured or a request was sent.

Exit condition: Authorized financial personnel have verified the available
financial controls, or the incident explicitly records unresolved exposure and
its owner. Technical containment remains subject to the other active branches.

## Eradication

1. **BF-ER-01:** Have the authorized business and payment owners identify and
   correct fraudulent instructions, beneficiary records, or pending changes under
   their established controls. Security supplies evidence but does not choose a
   replacement beneficiary or create a new payment instruction.
2. **BF-ER-02:** Remove verified attacker-controlled account state through the
   identity procedure. Investigate related conversation suppression, impersonation,
   and unauthorized disclosures within the approved scope.
3. **BF-ER-03:** Establish whether other transactions or relationships are affected.
   Verify correction of the identified fraudulent state and preserve the original
   approval and change history. Assign any control failure to its business owner.

Exit condition: Identified fraudulent instructions and unauthorized technical
state are addressed, with remaining financial exposure explicitly tracked.
Technical eradication does not mean that funds have been recovered.

## Recovery

1. **BF-RC-01:** Require authorized payment personnel to revalidate business
   legitimacy and independently authenticate any restored instructions before
   lifting a financial restriction. Apply the normal financial approval chain;
   technical account recovery is not payment-release authority.
2. **BF-RC-02:** Have the financial owner reconcile transaction status and record
   recovered, unrecovered, and unresolved amounts where applicable. Keep recall
   work, customer impact, and disputed transactions under named ownership even
   after the technical incident is ready for closure.
3. **BF-RC-03:** Coordinate any counterparty, customer, legal, regulatory, or law
   enforcement communication through the designated owners. Record the decision
   and outstanding obligations; do not infer a reporting deadline from this SOP.
4. **BF-RC-04:** Return the technical recovery state, financial restrictions,
   verification evidence, and accepted follow-up ownership to the parent incident.
   Record the difference between technical closure and unresolved fraud loss or
   financial recovery. Neither branch can silently close the other's obligations.

## References

- [FBI business email compromise guidance](https://www.ic3.gov/CrimeInfo/BEC)
  describes payment deception, independently verified contact channels, and
  prompt financial-institution contact for recall or recovery requests. Reporting
  decisions remain with Frontier Bank's designated owners and applicable duties.
- [MITRE ATT&CK T1657: Financial Theft](https://attack.mitre.org/techniques/T1657/)
  describes adversary theft of financial resources, including BEC-related
  behavior. A fraudulent request does not by itself establish a completed loss.
- [MITRE ATT&CK T1114.003: Email Forwarding Rule](https://attack.mitre.org/techniques/T1114/003/)
  describes mail collection that can support conversation monitoring. Use this
  reference when the investigation finds that behavior, not for impersonation
  alone.
- [Google compromised-account guidance](https://knowledge.workspace.google.com/admin/support/troubleshooting/identify-and-secure-compromised-accounts)
  supports the related account investigation when internal access is implicated.
  Account recovery instructions do not authorize payment release or changes to
  another organization's systems.
