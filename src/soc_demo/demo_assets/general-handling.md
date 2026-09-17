# General alert handling

This SOP applies to the synthetic Frontier Bank phishing case. Response actions
remain proposals; the triage workflow does not execute them.

## Approval

`general-tier2-approval`: Require one Tier 2 approval review before a high-risk
URL block. Permit approve or reject. Do not execute the action in the policy.

## Stop condition

`general-missing-evidence`: Abstain when required evidence is missing, unavailable,
stale, conflicting, or unexpected.

## Illustrative assumptions

Use a 60,000 ms queue delay and 120,000 ms active handling time for the approval
review in every arm. Timing and rate values are synthetic inputs, not measured
performance or enterprise-calibrated estimates.

## Child procedures

Apply [Phishing URL triage](phishing.md) to user-reported phishing alerts.
