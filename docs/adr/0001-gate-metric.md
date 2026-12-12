# ADR 0001: The gate metric and threshold for the AML triage model

- Status: PROPOSED  <!-- -> ACCEPTED once you have decided; date it -->
- Date: <YYYY-MM-DD>
- Decider: James Vella Gera (model owner). Would be signed off by the MLRO in a real bank.
- Commit: <sha of the commit that sets gate_metric / gate_threshold in config.yaml>

## Context
The model ranks accounts for an analyst queue of 200 per batch (`analyst_capacity`). The gate decides whether
a trained model may be registered. It is scored on the frozen forward holdout: transactions from 2022-09-06 to
2022-09-10, SHA-256 `<first 16 chars>…`, <N> accounts of which <n> laundering (base rate <x.xx %>).
The model is given and is not tuned to pass.

## Options compared on the holdout (MLflow run `<run id>`)
| Metric | Model | 95 % interval | Random ranking | Rule: rank by usd_out |
|---|---|---|---|---|
| AUPRC | <> | <> to <> | <> | <> |
| ROC-AUC | <> | <> to <> | 0.500 | <> |
| precision@200 | <> | <> to <> | <> | <> |
| recall@200 | <> | <> to <> | <> | <> |

## Decision
Gate on **<metric>**, threshold **<value>**, on the point estimate.

## Why the others lost
- **ROC-AUC**: <e.g. with a <1 % base rate it is dominated by the many easy negatives; the one-line rule already
  scores <x>, so the threshold would have to sit where it cannot tell a useful queue from a useless one.>
- **precision@200**: <e.g. it is what analysts feel, but it saturates at <x> with an interval of <a>–<b>: it
  cannot fall until the top of the ranking collapses, and it ignores everything below rank 200 if capacity grows.
  Kept as a reported metric.>
- **recall@200**: <e.g. capped at 200 / <n> = <x> by capacity, so it measures the queue size more than the model.>

## Threshold, and where it came from
<Argue the number from something fixed before scoring: e.g. "at least 10x the holdout base rate" (the base rate is a
property of the data, known from validation), and above the one-line rule. Be honest that the Entry 1 forward
AUPRC (0.247) was already known when this was set, and say what that means for how much the gate proves.>

## Consequences
- A model below the threshold is tracked in MLflow but `aml-registry register` refuses it.
- A failed gate is answered by retraining on a window justified before scoring, or by a new ADR for a new
  threshold. Never by editing the threshold in the same commit as the model change.
- What the chosen metric would let through: <e.g. a model that keeps the queue full but misses new accounts;
  new-account precision@200 was <x> in Entry 1. Reported, not gated.>
- Revisit when: <e.g. the holdout is refreshed, capacity changes, or labels from investigations arrive.>
