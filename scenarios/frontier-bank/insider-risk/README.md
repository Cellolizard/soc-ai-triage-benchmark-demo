# Insider-risk cases

The initial case correlates a restricted BigQuery query with an export to
bank-controlled Cloud Storage staging. A ServiceNow change authorizes the query;
export authorization remains unclear. The records establish neither external
transfer nor employee intent.

All five execution arms use the [same procedure](../../../sops/frontier-bank/insider-risk/README.md).
The API-only arm uses a simulated analyst to assess the restriction proposal.
The hybrid arm routes factual checks to automation, case interpretation to the
LLM, and containment eligibility to Jev, with selected LLM overlap.

A temporary export restriction requires an exact principal, bucket, permission,
binding, policy version, duration, and reversal plan. The mock registry records
verified effective access, enforceability, continuity, and preservation. Separate
Tier 3 and data-owner approval records precede a fresh registry lookup and release
check. Only then can the action simulator record a restriction result.

Source records are normalized synthetic adapter outputs, not native vendor API
responses. The internal data-access registry represents collected access and
operational reviews. It does not grant response authority. Simulated success is
not verification of a real IAM change. Eradication, recovery, restoration, and
regional notification obligations remain documented follow-up work.

Run every arm without provider calls:

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo corpus \
  --profile profiles/frontier-bank/insider-risk-mock-v1.json \
  --database data/insider-risk-mock.sqlite3
```
