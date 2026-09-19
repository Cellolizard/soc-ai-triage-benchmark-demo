# Frontier Bank response procedures

Status: Draft, version 0.1. Proposed policy for a fictional enterprise.

These procedures describe how Frontier Bank investigates and responds to phishing.
They specify evidence, responsibilities, decisions, authority, and completion
criteria. They do not prescribe a response platform or decision technology.

## Purpose

A phishing report can reveal stolen access, executed malware, fraudulent payment
instructions, or several of these at once. Removing the message does not resolve
those consequences. This collection coordinates the investigation and recovery
across Security, IT, and business owners while preserving evidence and limiting
unnecessary disruption to banking services.

## Procedure hierarchy

Apply the common procedure, the phishing procedure, and every applicable branch.
The operating model and response authority policy apply throughout.

```text
Incident response
└── Phishing response
    ├── Credential and session compromise
    ├── Malware delivery
    └── Payment fraud and business email compromise
```

| Document | Purpose |
| --- | --- |
| [Operating model](operating-model.md) | Organizational ownership, service context, and evidence boundaries. |
| [Response authority](response-authority.md) | Action risk, standing authority, approvals, and emergency decisions. |
| [Incident response](incident-response.md) | Identification, Containment, Eradication, and Recovery requirements for every incident. |
| [Phishing response](phishing/README.md) | Message investigation, campaign scope, exposure assessment, and branch selection. |
| [Credential and session compromise](phishing/credential-compromise.md) | Credential disclosure, session theft, and unauthorized account access. |
| [Malware delivery](phishing/malware-delivery.md) | Suspicious payloads, execution, persistence, and affected device recovery. |
| [Payment fraud and business email compromise](phishing/payment-fraud.md) | Fraudulent instructions, transaction exposure, and coordination with payment authorities. |
| [Glossary](glossary.md) | Shared response, evidence, identity, and financial terms. |

## How to use the procedures

Each procedure includes its purpose, decision guidance, phase requirements, and
supporting references. Decision trees summarize the referenced requirements;
they do not replace approval conditions or phase exit criteria. Follow every
applicable branch when evidence supports more than one exposure path.

Use the [glossary](glossary.md) for shared terminology. References explain relevant
threat behavior and technical capabilities. An ATT&CK technique is not a message
verdict or evidence that an action occurred. Associate a technique with findings
only when the observed behavior supports it. Vendor documentation does not grant
response authority, select an unspecified product, or establish that a capability
is enabled in the affected environment.

## Policy status

All roles below the CISO and CIO, authority assignments, and response rules in
this collection are proposals. They are not claims about an actual bank, approved
production controls, or jurisdiction-specific legal obligations.

Child procedures add requirements. They do not replace their parents. A policy
exception must identify the affected requirement and its version, state the
reason and applicability conditions, and name the approving policy owner. No
inheritance exceptions are defined in version 0.1.

Requirement IDs provide stable references for decisions and exceptions. Numbered
steps describe the normal order of work; urgent containment can overlap with
identification under the common procedure. Completing a branch does not close
the incident or release another branch's restrictions.

## Application boundary

The demo loads this collection as process context and evaluates its own shared
decision contract. It does not interpret the procedures as executable policy or
grant response authority. The companion `requirements.json` file maps labeled
requirements to documents and requirement kinds; it does not establish approved
production policy or expert scenario labels. Provider prompts, execution costs,
and simulated analyst delays are configured separately.

The catalog covers every labeled requirement in the collection. Requirement
statements retain the Markdown inside their heading section or numbered list
item. Phase exit conditions and routing tables outside those definitions remain
in the full document text. Procedure parents follow explicit `Parent:` links;
directory nesting does not establish policy inheritance.

## Reference basis

The lifecycle covers evidence handling, response coordination, containment,
eradication, and verified restoration. NIST SP 800-61 Rev. 3 organizes its guidance
around CSF 2.0; the four operational phases used here are not a reproduction of
that document's taxonomy. [NIST incident response guidance](https://csrc.nist.gov/pubs/sp/800/61/r3/final)

The phishing branches distinguish credential exposure, malicious software, and
fraudulent business requests, with investigation beyond message classification.
[NCSC phishing guidance](https://www.ncsc.gov.uk/guidance/phishing)

Payment-fraud handling uses independently verified contact channels and routes
recovery requests to the responsible financial institution through authorized
payment personnel. [FBI business email compromise guidance](https://www.ic3.gov/CrimeInfo/BEC)

Identity recovery checks cover distinct access paths and unauthorized account
changes rather than assuming that a password change removes all access.
[Google compromised-account guidance](https://knowledge.workspace.google.com/admin/support/troubleshooting/identify-and-secure-compromised-accounts)

The payload branch includes evidence-preservation tradeoffs and validation of
recovery sources before reconnection. It is not a ransomware response playbook.
[CISA response and recovery guidance](https://www.cisa.gov/stopransomware/ransomware-guide)

The authority matrix and enterprise-specific requirements are proposed Frontier
Bank policy, not requirements attributed to these sources.
