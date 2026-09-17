# Phishing response

Status: Draft, version 0.1. Policy owner: Head of Security Operations.

Parent: [Incident response](../incident-response.md). Shared policy:
[Response authority](../response-authority.md). All parent requirements apply;
this procedure defines no exceptions.

Apply this procedure to reported or detected deceptive messages, including
credential requests, malicious links or attachments, QR-code lures, impersonation,
and fraudulent business instructions. Delivery can occur through email or another
workforce communication channel. Suspicious content does not by itself establish
successful compromise.

## Purpose

The same deceptive message can be harmless to one recipient and lead to account
misuse, code execution, or financial loss for another. This procedure separates
message assessment from recipient impact so that response follows the actual
exposure. It also preserves legitimate business communications when the evidence
does not support a malicious finding. See the [shared glossary](../glossary.md)
for messaging, identity, and response terms.

## Decision trees

### Assess the message

Use `PH-ID-01` through `PH-ID-06` to establish the message assessment. Missing
evidence does not create a legitimate or malicious finding.

```text
Does the evidence support the message's purpose and behavior?
├── Malicious purpose or behavior established → Record malicious assessment.
│   ├── Every AUTH-03 condition met → Use bounded A1 message containment.
│   └── Any condition unmet → Seek the applicable A2 or A3 decision.
├── Legitimate purpose established and material contradictions resolved
│   └── Record legitimate, or unwanted but not malicious, with rationale.
└── Insufficient or conflicting evidence
    └── Record undetermined; assign missing evidence and Tier 2 review.
```

### Route recipient exposure

Evaluate every applicable path under `PH-ID-05` and `PH-ID-07`, independently of
the message disposition. These branches are not mutually exclusive.

```text
What interaction or impact is supported or remains credibly unresolved?
├── Credential, session, MFA, consent, or account misuse
│   └── Open Credential and session compromise.
├── Payload execution, suspicious device activity, or uncertain execution
│   └── Open Malware delivery.
├── Fraudulent financial instructions, with or without account compromise
│   └── Open Payment fraud and business email compromise.
├── Possible restricted-data disclosure
│   └── Obtain a Tier 3 handoff with Privacy and the data owner.
├── Developer, cloud, or privileged reach beyond the recipient
│   └── Coordinate Tier 3 and the affected IT and service owners.
└── No interaction established
    ├── Coverage or testimony incomplete → Keep exposure unresolved and investigate.
    └── Evidence supports no further impact → Record this recipient's outcome.
```

Message containment can proceed for an independently verified exposure while
other recipients remain under investigation. A benign message finding does not
close unexplained account, device, or financial activity.
Complete the remaining campaign, branch, and parent closure requirements even
when one recipient has no further impact.

## Identification

1. **PH-ID-01:** Obtain the original message or the best available preserved copy.
   Record the channel, sender identifiers, recipients, message identifiers,
   delivery time, subject, links, and attachments. Preserve the message structure
   and attachments without exposing the recipient or investigator to execution.
   A screenshot or forwarded copy can start the investigation but may omit
   delivery or authentication evidence.
2. **PH-ID-02:** Determine the requested behavior and its business context.
   Inspect sender and reply destinations, authentication results, redirect
   destinations, payload characteristics, and any request for credentials, access,
   sensitive information, or payment. Evaluate reputation alongside the observed
   content and its relevance to this message. Passing authentication does not
   establish benign intent; failing authentication does not establish malice.
3. **PH-ID-03:** Corroborate the claimed business purpose through an independently
   sourced contact when it affects the disposition. Do not use a telephone
   number, reply address, or verification link supplied only by the suspect
   message. Preserve legitimate explanations and contradictory evidence.
4. **PH-ID-04:** Establish delivery scope. Search approved message records using
   the available identifiers and content characteristics, then identify related
   variants. Record the query criteria, time window, source coverage, matches,
   delivery state, and any inaccessible recipients. Keep campaign association
   separate from proof that each matched message is malicious.
5. **PH-ID-05:** Establish interaction and impact per recipient. Distinguish
   delivery, reported opening, link access, credential entry, consent or MFA
   interaction, payload execution, information disclosure, and financial action.
   Attribute activity to the correct user or device where possible. Preview
   services, scanners, and shared egress can produce access records without user
   interaction. Unknown interaction is not evidence of no interaction.
6. **PH-ID-06:** Record the message assessment as malicious, legitimate, unwanted
   but not malicious, or undetermined, with supporting evidence. Record exposure
   and impact separately. A legitimate assessment needs a supported explanation
   of the suspicious features and resolution of material contradictions.
7. **PH-ID-07:** Select every applicable branch. A clean result in one branch does
   not negate evidence in another. Escalate an unresolved exposure question to
   Tier 2 with the specific next evidence request and review time.

| Evidence or exposure | Required branch or handoff |
| --- | --- |
| Credentials entered, unexpected MFA interaction, suspected session theft, unauthorized application consent, or unexplained account activity. | [Credential and session compromise](credential-compromise.md). |
| Payload opened or executed, suspicious device behavior, or uncertainty about execution after a credible payload exposure. | [Malware delivery](malware-delivery.md). |
| Payment, beneficiary, payroll, procurement, or other financial instructions appear fraudulent, whether or not an account is compromised. | [Payment fraud and business email compromise](payment-fraud.md). |
| Restricted information may have been disclosed without a credential, device, or payment compromise. | Tier 3 data-exposure investigation with Privacy and the affected data owner. Keep an explicit handoff and acceptance; this phishing procedure does not define full DLP response. |
| Developer, cloud, or privileged access exposes systems beyond the original recipient. | Tier 3 coordination with Cloud Operations, Identity Operations, and the affected application or service owner. Retain phishing as the originating investigation. |

Exit condition: The message assessment, campaign scope, recipient exposure, active
branches, evidence gaps, and next decisions are recorded. Do not require certainty
about every recipient before containing an independently verified exposure.

## Containment

1. **PH-CO-01:** Prevent further interaction with confirmed malicious messages.
   Prefer an exact, reversible message action when it meets `AUTH-03`. Keep
   unclassified or protected targets outside standing authority and route them
   for the applicable approval. Preserve the evidence before changing delivery
   state where the action permits it.
2. **PH-CO-02:** Assess whether additional blocking is necessary. Evaluate the
   match precision, legitimate use, shared infrastructure, and expected business
   impact. Obtain A2 or A3 approval for delivery or destination rules. Do not
   equate approval to remove existing messages with approval to block a supplier,
   hosting platform, domain, or future traffic.
3. **PH-CO-03:** Give affected staff clear instructions through a trusted channel.
   State what to stop doing, how to report interaction, and how to obtain support
   if access is restricted. Avoid live malicious links and instructions that
   require a potentially compromised channel to establish trust.
4. **PH-CO-04:** Coordinate branch containment. Track each target's verified
   delivery state and the status of account, device, data, and payment exposure.
   Continue scoping for newly delivered messages and related variants.

Exit condition: Identified message exposure is addressed and each additional
impact path has verified containment or an explicitly owned unresolved risk.
Message removal alone does not contain stolen sessions, executed malware, or a
fraudulent payment.

## Eradication

1. **PH-ER-01:** Remove or keep inaccessible the identified malicious message
   instances under the preservation and authority requirements. Check alternate
   delivery locations and newly identified variants within authorized scope.
   Permanent deletion is not required simply because a message is malicious.
2. **PH-ER-02:** Complete applicable branch eradication, including attacker-created
   account changes, endpoint persistence, exposed credentials, and fraudulent
   business instructions. Record explicit handoff acceptance for work outside
   the phishing procedure.
3. **PH-ER-03:** Identify why the message or request reached a vulnerable process.
   Assign corrective actions to the responsible service or business owner. Do
   not replace the investigation with a user-training recommendation or treat
   user interaction as evidence of misconduct.

Exit condition: The identified campaign artifacts and compromise paths are
addressed or retained safely, with verified branch results and assigned follow-up.

## Recovery

1. **PH-RC-01:** Validate intended messaging and business activity after the
   response. Check for legitimate messages or services affected by containment.
   Restore mistaken quarantines through `AUTH-07`; preserve the correction and
   its rationale in the record.
2. **PH-RC-02:** Obtain the applicable branch recovery decisions. Check the shared
   restriction list before restoring access or closing a branch. Confirm any
   financial or data-exposure handoff remains owned and visible.
3. **PH-RC-03:** Define monitoring for related delivery, account activity, payload
   behavior, and fraudulent requests as applicable. Use the observation and
   telemetry requirements in `IR-RC-03`. Reopen the relevant investigation when
   new evidence changes the message assessment, exposure, or scope.
4. **PH-RC-04:** Complete the parent closure requirements. Record the recipient
   outcomes, search coverage, exclusions, message disposition, branch decisions,
   remaining obligations, and final communication to the reporter. For a
   legitimate or unwanted message with no security impact, record why containment,
   eradication, or recovery work was not needed; absence of a reputation match
   alone is not a closure rationale.

## References

- [NCSC phishing guidance](https://www.ncsc.gov.uk/guidance/phishing)
  provides background on phishing risks and a layered organizational response.
- [MITRE ATT&CK T1566: Phishing](https://attack.mitre.org/techniques/T1566/)
  describes phishing used to obtain access, including attachment, link, service,
  and voice variants. Use the supported technique or subtechnique for observed
  behavior, not as a verdict for every suspicious message.
- [MITRE ATT&CK T1598: Phishing for Information](https://attack.mitre.org/techniques/T1598/)
  covers attempts to elicit information. It helps distinguish information
  gathering from an observed access or execution outcome.
- [Google compromised-account guidance](https://knowledge.workspace.google.com/admin/support/troubleshooting/identify-and-secure-compromised-accounts)
  illustrates account and mailbox checks when a message leads to identity
  exposure. It does not specify Frontier Bank's corporate messaging product.
