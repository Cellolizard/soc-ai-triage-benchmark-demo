# DLP and exfiltration cases

The initial case represents a blocked external CSV upload on an onboarded
Windows 11 workstation using Microsoft Edge. A normalized Purview Endpoint DLP
record identifies the attempt, device, principal, file hash, destination, policy
version, and enforced block. Independent records establish dataset classification,
file lineage, internal staging, and the limited scope of a ServiceNow change.

All five execution arms use the [same procedure](../../../sops/frontier-bank/dlp-exfiltration/README.md).
The shared process preserves the existing block, records evidence gaps, and
assigns internal investigation. It does not propose additional host isolation or
account restriction from this event alone. The block does not establish completed
exfiltration, recipient access, other attempts, or intent.

The fixtures are normalized synthetic adapter outputs, not native Microsoft or
Google API schemas. This case exercises decision and uncertainty handling; it
does not simulate an additional response mutation, eradication, or recovery.

Run every arm without provider calls:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo corpus \
  --profile profiles/frontier-bank/dlp-exfiltration-mock-v1.json \
  --database data/dlp-mock.sqlite3
```
