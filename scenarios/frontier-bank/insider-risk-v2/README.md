# Insider-risk cases

The case correlates a restricted BigQuery query with internal Cloud Storage
staging. Export authorization remains unclear. See the [case process and evidence
boundaries](../insider-risk/README.md).

The scoped Google Cloud resource lookup reports unavailable metadata for the
staging bucket. It adds no ownership, external-transfer, or response-authorization
claim. Existing access-registry records remain the source for their stated facts.
The SOPs, decision contract, and expert labels are unchanged.

```sh
PYTHONPATH=src .venv/bin/python -m soc_demo corpus \
  --profile profiles/frontier-bank/insider-risk-mock-v2.json \
  --database data/insider-risk-mock-v2.sqlite3
```
