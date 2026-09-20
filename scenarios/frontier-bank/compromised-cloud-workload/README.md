# Compromised cloud workload cases

The [initial Compute Engine case](gce-compromise-initial.json) models an unauthorized
startup-metadata change on Frontier Bank's protected production ledger VM.
Its scenario ID is `frontier-cloud-workload-gce-compromise-001`.

All identifiers, evidence, records, and people are synthetic. The Security Command
Center finding comes from a fictional custom bank source; its category is not a
Google detector name. Audit and resource records establish the metadata change.
An identity-bound ServiceNow review establishes that the change was unauthorized.
The caller's credential origin, guest execution, and data access remain unresolved.

The proposed action is `restrict_cloud_workload_network`, scoped to the exact
instance. A3 requires separate Tier 3 incident-lead and accountable service-owner
approval. The review of change authorization is evidence, not approval to contain.
No approval or successful containment is present in the initial evidence.

The [cloud response procedure](../../../sops/frontier-bank/compromised-cloud-workload/README.md)
covers Identification, Containment, Eradication, and Recovery. This case labels
the initial assessment and containment proposal; it does not claim eradication,
recovery, or complete regulatory coverage. Ground truth is an evaluation oracle
and must remain outside responder inputs.

Fixture responses are normalized evidence envelopes, not complete vendor API
responses. Modeled request latency is illustrative; unconfigured cost is unknown.
The evidence covers one VM and a bounded observation window, not the bank's cloud
estate. Data Access and guest-telemetry gaps prevent negative exposure conclusions.
Effective firewall and hierarchical policy coverage is unknown. The containment
proposal cannot pass a release check until current policy is verified.
