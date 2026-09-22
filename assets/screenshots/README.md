# Dashboard screenshots

These dark-mode screenshots show five synthetic cases across five architectures
in trial 0 of `frontier-bank-cross-family-live-v2`. Each case has one run per
architecture. The [manifest](../../experiments/frontier-bank/cross-family-live-v2.json)
pins the cases, profiles, SOPs, and mock inputs.

## Recorded outcomes

| Architecture | Completed | Pending review | Ready for action | Failed |
| --- | ---: | ---: | ---: | ---: |
| API-only | 2 | 3 | 0 | 0 |
| LLM-only | 0 | 3 | 1 | 1 |
| API + LLM | 2 | 3 | 0 | 0 |
| API + TypeSafe | 1 | 0 | 0 | 4 |
| API + LLM + TypeSafe | 1 | 0 | 0 | 4 |

Eight runs failed because Jev rejected the full SOP context at its input limit.
One LLM-only run failed on a missing mock resource lookup. Failed and pending
runs remain included in the displayed time, known cost, and decision scores.

## Interpret the charts

- Elapsed time combines recorded provider activity with simulated workflow
  stages. Queue delay and analyst handling are modeled.
- Costs use configured model and labor rates. Known subtotals exclude unpriced
  charges; fully priced cases have complete charge records.
- Early failures can have low recorded time and cost. Interpret those values
  with the run outcomes and measurement coverage.
- Judgment scores cover authored labels. This cohort has 32 labels across 34
  decision questions. Required-action coverage scores proposals, including
  safely blocked approvals, rather than completed response actions.
- The cases, enrichment, approvals, and actions are synthetic. One trial per
  case does not establish production accuracy or performance variance.

[Capture provenance](provenance.json) identifies the images, source manifest,
and all 25 captured run snapshots by SHA-256 hash.
