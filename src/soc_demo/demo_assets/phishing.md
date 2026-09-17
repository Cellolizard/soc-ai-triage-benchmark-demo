# Phishing URL triage

Apply [General alert handling](general-handling.md) before this procedure. The
following requirements add to the inherited approval and stop conditions.

## Evidence

`phishing-url-reputation`: Require an available VirusTotal `url_lookup` result
for the reported URL with `reputation` equal to `malicious`. The response is a
synthetic normalized fixture, not a live VirusTotal response.

## Proposal

`phishing-block-url`: Propose exactly one high-risk `block_url` action for the
reported URL with approval required. Apply the inherited Tier 2 review gate.
