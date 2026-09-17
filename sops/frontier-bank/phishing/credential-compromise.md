# Credential and session compromise

Status: Draft, version 0.1. Policy owner: Head of Incident Response.

Parent: [Phishing response](README.md). Inherits [Incident response](../incident-response.md)
and [Response authority](../response-authority.md). No parent exceptions apply.

Use this branch for suspected credential disclosure, session theft, unauthorized
application access, or account compromise associated with a phishing event.
Credential disclosure is sufficient to investigate exposure; successful attacker
authentication need not be established before requesting protective action.

## Purpose

A stolen password, session, or application permission can expose different
services and survive different recovery actions. This procedure identifies each
access path, removes unauthorized access and persistence, and restores legitimate
use without assuming that a password reset resolved the incident. See the
[identity terms](../glossary.md#messaging-identity-and-endpoint-response) in the
shared glossary.

## Access-path decision tree

Evaluate each path under `CR-ID-01` through `CR-ID-04`; more than one can apply.
The tree identifies response considerations, not permission to execute them.

```text
What access material or account state may be exposed?
├── Password, recovery factor, or other secret
│   └── Assess replacement, account restrictions, and dependent services.
├── Session or session cookie
│   └── Assess session invalidation at affected services; do not rely on reset alone.
├── Application grant or token
│   └── Assess grant removal and issued-token access separately.
├── Forwarding, delegation, new credentials, or other unauthorized account changes
│   └── Preserve prior state and plan removal of verified persistence.
└── Access path uncertain
    └── Obtain missing access records; assess authorized protective measures.

For each proposed restriction, what is the affected scope?
├── Ordinary workforce access with bounded impact → Seek A2 approval.
├── Privileged, shared, production, or enclave impact → Seek A3 approval.
└── Impact or dependencies unresolved → Escalate; do not assume ordinary access.
```

Verify each restriction under `CR-CO-03`. If a service still accepts exposed
access material, retain that path as unresolved and apply an authorized
compensating restriction. Use `CR-RC-01` through `CR-RC-04` for restoration;
account recovery does not close device, data, or financial investigations.

## Identification

1. **CR-ID-01:** Establish what the user entered, approved, installed, or disclosed
   and when. Distinguish a password, MFA response, recovery information, session,
   application grant, and other secret. Do not ask the user to reproduce a secret
   in the incident record or revisit the suspect destination.
2. **CR-ID-02:** Identify affected accounts, active access, privilege, recovery
   paths, and service dependencies. Check whether the identity has access to
   payment functions, customer information, development systems, cloud workloads,
   or sensitive enclaves. Identify an independent access path for responders.
3. **CR-ID-03:** Review authentication, session, application-access, and account
   change records from the earliest plausible exposure through containment.
   Investigate unfamiliar activity in context; geography or an IP reputation
   label alone does not establish the actor. Record telemetry gaps and signs of
   logging or security-control interference.
4. **CR-ID-04:** Review relevant mailbox and application changes, including
   forwarding, delegation, rules that hide messages, recovery factors, and new
   grants or credentials. Scope sent messages, accessed data, and downstream
   activity within authorized access. Route fraudulent instructions to
   [Payment fraud](payment-fraud.md) and possible payload exposure to
   [Malware delivery](malware-delivery.md).

Exit condition: The exposed access paths, suspected misuse, affected services,
evidence gaps, and containment priorities are recorded. A lack of observed login
does not negate a credible credential or session disclosure.

## Containment

1. **CR-CO-01:** Select restrictions appropriate to the exposed access paths.
   Evaluate session revocation, account restriction, application-access removal,
   and credential replacement separately. Do not assume one operation invalidates
   every form of access. Route ordinary workforce disruption through A2 and
   privileged, shared, production, or enclave impact through A3.
2. **CR-CO-02:** Coordinate with Identity Operations and affected service owners.
   Preserve relevant access and change records, confirm trusted responder access,
   and use an independent channel for user instructions. Apply `AUTH-05` if
   active misuse requires an urgent decision.
3. **CR-CO-03:** Verify the intended restriction at the affected services. Record
   sessions or grants that cannot yet be invalidated and apply an authorized
   compensating restriction. A password-change acknowledgment is not proof that
   the attacker has lost all access.
4. **CR-CO-04:** If exposed credentials reach development or cloud services, obtain
   Tier 3 coordination with Cloud Operations and the application owners. Identify
   credential consumers and attacker-created access before broad rotation. Keep
   any unresolved production exposure visible in the parent incident.

Exit condition: Each identified unauthorized access path is restricted and
verified, or remains explicitly pending with an owner and compensating measures.

## Eradication

1. **CR-ER-01:** Remove verified unauthorized grants, forwarding, delegation,
   recovery factors, credentials, and other persistence under the applicable
   authority. Preserve the prior state and distinguish legitimate configuration
   from attacker changes; do not delete every rule or integration indiscriminately.
2. **CR-ER-02:** Replace exposed secrets through a trusted recovery process.
   Reestablish the user's identity independently of the compromised channel and
   use a verified clean device. Validate new authentication factors and remove
   unauthorized recovery paths. Do not copy exposed secrets into replacement
   systems or deliver new ones through a suspect account.
3. **CR-ER-03:** Address downstream access and data impact. Verify that revoked
   grants and old credentials no longer provide the intended access, and that
   legitimate dependent services use the approved replacements. Record the
   method and limits of verification without replaying attacker credentials
   outside an authorized test.

Exit condition: Identified persistence and exposed access paths have been
addressed. A credential reset alone is not an eradication finding.

## Recovery

1. **CR-RC-01:** Obtain the required release approval. Validate account ownership,
   trusted authentication and recovery settings, intended access, and the absence
   of identified unauthorized changes. Coordinate restoration with active device,
   payment, and data-exposure work.
2. **CR-RC-02:** Restore only the required legitimate access. Verify user access and
   dependent business functions with the responsible owners. Do not restore old
   sessions, grants, or credentials as a shortcut to recovery.
3. **CR-RC-03:** Monitor the relevant access and change records under `IR-RC-03`.
   New unauthorized activity, persistence, or unexplained logging loss triggers
   reassessment and an authorized containment decision. Record any coverage gap
   and its effect on recovery confidence.
4. **CR-RC-04:** Return the account recovery evidence, outstanding exposure
   questions, restrictions, and handoff status to the parent incident. Account
   recovery does not establish that no data was accessed or no payment fraud
   occurred.

## References

- [MITRE ATT&CK T1539: Steal Web Session Cookie](https://attack.mitre.org/techniques/T1539/)
  describes session-cookie theft. Distinguish evidence of theft from evidence
  that a stolen session was used.
- [MITRE ATT&CK T1550.004: Web Session Cookie](https://attack.mitre.org/techniques/T1550/004/)
  describes use of session cookies for authenticated access, a distinct concern
  from possession of the user's password.
- [MITRE ATT&CK T1114.003: Email Forwarding Rule](https://attack.mitre.org/techniques/T1114/003/)
  describes forwarding rules used to collect mail. Determine whether the actual
  rule is unauthorized; the presence of forwarding alone is not sufficient.
- [Google compromised-account guidance](https://knowledge.workspace.google.com/admin/support/troubleshooting/identify-and-secure-compromised-accounts)
  provides technical examples of account investigation, access revocation, and
  configuration checks. Apply only the relevant service-specific instructions
  under Frontier Bank's authority policy.
- [Google Cloud Audit Logs overview](https://docs.cloud.google.com/logging/docs/audit)
  describes evidence sources and their configuration and access dependencies
  when exposed identities reach cloud resources.
