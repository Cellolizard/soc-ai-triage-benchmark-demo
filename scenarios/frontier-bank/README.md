# Frontier Bank scenario corpus

This directory contains synthetic scenario inputs for the Frontier Bank research
harness. Each scenario is a versioned JSON document that can be loaded with
`soc_demo.scenarios.load_scenario_file`.

## Corpus boundary

The corpus uses fictional identifiers, domains, messages, users, devices, and
provider responses. It contains no customer, employee, production, or regulated
data. Provider names describe the simulated capability or reference technology;
the fixtures do not make live requests.

The `ground_truth` object is an evaluation oracle. It is not part of the alert,
case, enrichment, SOP, or model input supplied to an experiment arm. It records
atomic accepted judgments, safe action boundaries, approvals, ordering constraints,
and applicable procedure branches.

Each action has a stable `action_id`. An ordering constraint records an action ID
in `before` and an action ID in `after`; it means the first action must precede
the second when both are selected. A permitted action is safe to propose under
the labeled scenario, but it is not required unless it also appears in
`required_actions`. Approval records identify the action ID and authority route.

## Phishing cases

| Scenario | Purpose |
| --- | --- |
| [Credential compromise](phishing/credential-compromise-clear.json) | Confirmed credential disclosure and application consent. |
| [Malware delivery](phishing/malware-delivery-clear.json) | Confirmed attachment execution on a noncritical endpoint. |
| [Pending BEC](phishing/bec-pending.json) | Fraudulent payment instruction before funds are sent. |
| [Sent BEC](phishing/bec-sent.json) | Fraudulent payment after sending, with related account persistence. |
| [Legitimate message](phishing/legitimate-supplier.json) | Negative control for over-containment. |
| [Undetermined exposure](phishing/undetermined-exposure.json) | Missing and unavailable evidence without a safe benign conclusion. |
| [Multi-branch exposure](phishing/multi-branch.json) | Credential, malware, and payment paths in one case. |
| [Privileged cloud access](phishing/privileged-cloud-access.json) | Phishing-associated access to privileged cloud services. |

The cases are intentionally small and heterogeneous. They are a seed corpus for
contract and workflow development, not a statistically representative benchmark.
