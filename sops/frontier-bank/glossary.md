# Response glossary

Status: Draft, version 0.1. Policy owner: Head of Security Operations.

These definitions apply to the [Frontier Bank response procedures](README.md).
They distinguish evidence, response state, and authority; they do not add approval
rights or replace the requirements in the linked procedures.

## Response and evidence

| Term | Meaning |
| --- | --- |
| Identification | Establishing what happened, affected scope, likely impact, evidence gaps, and the response needed. |
| Containment | Limiting an observed or credible attack path. Containment does not establish that attacker access or persistence has been removed. |
| Eradication | Removing identified attacker-controlled state and addressing the compromise paths that could sustain or repeat the incident. |
| Recovery | Restoring trusted access and business function, verifying the result, and monitoring for recurrence. |
| Exposure | Contact with a threat or disclosure of access material that could enable harm. Exposure does not by itself establish successful misuse. |
| Compromise | Unauthorized access, control, execution, or alteration supported by evidence. State the affected subject and behavior rather than applying the label to the whole environment. |
| Evidence coverage | The subjects, time window, event types, and collection capabilities represented by an evidence source, including its gaps. |
| Observation time | When the event or state represented by evidence occurred or was observed. It can differ from when the evidence was collected. |
| Collection time | When an investigator or system acquired the evidence used in the incident record. |
| Persistence | An attacker-controlled mechanism that maintains or reestablishes access. Removing the initial message does not remove persistence. |
| Indicator of compromise (IOC) | An observable associated with possible malicious activity, such as a domain or file hash. A match requires context; it does not independently establish compromise. |
| Tactics, techniques, and procedures (TTPs) | Descriptions of adversary objectives, methods, and specific implementations. ATT&CK references help describe behavior, not determine response authority. |

## Authority and ownership

| Term | Meaning |
| --- | --- |
| Incident lead | The accountable owner of the shared incident record, decisions, dependencies, and handovers. See the [operating model](operating-model.md#organizational-responsibilities). |
| Service owner | The accountable IT or business owner who assesses service consequences and accepts recovery. An executor's technical access does not establish this role. |
| Standing authority | Prior policy authorization for actions meeting all specified conditions. It does not waive the eligibility check for each action. See [Response authority](response-authority.md). |
| Compensating control | An authorized alternative measure used to reduce an exposure when the intended control is unavailable or incomplete. Its limitations remain part of the incident assessment. |
| Residual risk | Risk that remains after response measures. Record its owner and acceptance or unresolved status; do not represent it as eliminated. |
| Out-of-band verification | Confirmation through an independently established channel, not contact details supplied only by the suspect message or compromised conversation. |
| Recorded attestation | An attributable statement about a specific subject, preserved in a system of record with the signer's identity, authority scope, decision time, and supporting evidence. It can support a finding without granting authority to execute a response action. |
| Accepted handoff | A transfer of specified work that the receiving owner has acknowledged, with outstanding decisions and review timing recorded. Sending a request alone is not acceptance. |

## Messaging, identity, and endpoint response

| Term | Meaning |
| --- | --- |
| Message instance | A specific delivered or stored copy associated with a recipient and location. A matching subject or message identifier alone does not uniquely establish a safe response target. |
| Campaign | Related messages or activity investigated together. Association does not establish that every matching message is malicious. |
| Message quarantine | A restriction that prevents normal access to a message while preserving an authorized recovery path. A1 requires the additional conditions in [Response authority](response-authority.md#auth-03-limit-standing-message-containment-authority). |
| Endpoint isolation | Restriction of a device's network communication. The allowed management paths and actual effect depend on the implementation and must be verified. |
| Multifactor authentication (MFA) | Authentication using more than one factor type. An unexpected prompt or approval is evidence to investigate, not sufficient proof of the complete attack path. |
| Session | Established access that can continue without repeating the original sign-in. Password replacement and session invalidation are distinct response considerations. |
| Application grant | A permission relationship allowing an application to access resources. Removing a grant and invalidating already issued access material can require different operations. |
| OAuth | An authorization framework used to provide applications with limited access to services. A grant or token is not interchangeable with a user's password. |

## Financial response

| Term | Meaning |
| --- | --- |
| Business email compromise (BEC) | Fraud using impersonated or compromised business communications to induce an unauthorized financial or information-related action. A bank account need not be technically compromised. |
| Payment hold | A financial control that restricts progression of a transaction. An unacknowledged hold request does not establish that the payment stopped. |
| Payment recall | A request through the applicable financial process to recover a sent payment. A submitted or acknowledged recall is not proof that funds were recovered. |
| Settlement | A payment-processing state reported by the responsible financial owner. Do not infer recoverability or finality from a technical incident status. |

## Abbreviations

| Abbreviation | Meaning |
| --- | --- |
| CISO | Chief information security officer. |
| CIO | Chief information officer. |
| DLP | Data loss prevention. |
| ITSM | IT service management. |
| SOC | Security operations center. |
| SOP | Standard operating procedure. |
| UTC | Coordinated Universal Time. |

## References

- [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)
  provides incident-response context. The operational definitions and authority
  assignments in this glossary belong to Frontier Bank's procedures.
- [RFC 6749: The OAuth 2.0 Authorization Framework](https://www.rfc-editor.org/rfc/rfc6749)
  defines the framework's roles, grants, and tokens. Use current service-specific
  documentation to determine revocation behavior; this reference is terminology,
  not an implementation prescription.
- [FBI business email compromise guidance](https://www.ic3.gov/CrimeInfo/BEC)
  describes business-payment deception and recovery requests.
