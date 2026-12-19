# ADR 0001: The gate metric and threshold for the AML triage model

- Status: ACCEPTED, 2026-12-19
- Decider: James Vella Gera (model owner). In a bank this would also need sign-off from the MLRO.
- Config: `gate_metric: auprc`, `gate_threshold: 0.09` in `config/config.yaml`

## Context
The model ranks accounts for an analyst queue of 200 per batch. The gate decides whether a trained model may be
registered. It scores the frozen forward holdout: transactions from 2022-09-06 to 2022-09-10 (2,310,405 rows,
SHA-256 `3164876c3508a513…`), which gives 372,954 accounts, 3,357 of them laundering (base rate 0.90 %).
The model is given; it is not tuned to pass.

## Options compared on the holdout
Champion configuration (training window 2022-09-02 to 2022-09-05), MLflow run `fc621080`, 1,000 bootstrap resamples.

| Metric | Model | 95 % interval | Random ranking | Rule: rank by usd_out |
|---|---|---|---|---|
| AUPRC | 0.315 | 0.299 to 0.331 | 0.009 | 0.017 |
| ROC-AUC | 0.882 | 0.877 to 0.888 | 0.500 | 0.652 |
| precision@200 | 1.000 | 1.000 to 1.000 | 0.009 | 0.085 |
| recall@200 | 0.060 | 0.058 to 0.062 | 0.0005 | 0.005 |

For comparison, the same model on a random 30 % split of the same accounts (run `66d5ceb1`): AUPRC 0.289,
ROC-AUC 0.906, precision@200 0.985.

## Decision
Gate on **AUPRC**, threshold **0.09**, on the point estimate.

## Why the others lost
- **precision@200** is the number analysts feel, but it is stuck at 1.000 for every training window I tried
  (days 1-5, 2-5 and 4-5 all score 0.98 to 1.00) while AUPRC moved from 0.183 to 0.315. A gate on it cannot tell
  a good model from a much worse one until the top of the ranking collapses. Kept as a reported metric.
- **recall@200** is capped at 200 / 3,357 = 0.060 by the queue size, so it measures capacity, not the model.
- **ROC-AUC** is pulled up by the 99 % of easy negatives. The one-line usd_out rule already scores 0.652, and on
  the random split the model scores 0.906: it rewards the split that flatters the model most.

## Threshold, and where it came from
The rule: the model must rank laundering at least 10 times better than chance, so the threshold is 10 x the
holdout base rate, 10 x 0.90 % = 0.09. The base rate is a property of the data, known before any model is scored.
It also sits well above the usd_out rule (0.017).
Honest limit: I knew the Entry 1 forward AUPRC (0.247) when I set this, so the threshold was not chosen blind.
It is a floor against a broken model, not proof that 0.09 is the business optimum.

## Consequences
- A run below 0.09 is still tracked in MLflow, but `aml-registry register` refuses it.
- A failed gate is answered by retraining on a window justified before scoring, or by a new ADR. Never by
  changing the threshold in the same commit as the model.
- What AUPRC lets through: a model that keeps the top of the queue full while missing accounts it has never seen.
  Only 2,766 of the 372,954 holdout accounts are new; in Entry 1 their lift was 8.6x against 27.5x overall.
  Reported, not gated.
- I compared three training windows on this holdout before picking the champion, which uses up some of its
  independence. The reason for the champion's window (the 1 Sep Reinvestment burst on the data card) came from
  the card, not from the score, but a fresh holdout is needed before the next comparison.
- Revisit when the holdout is refreshed, the queue size changes, or investigation labels arrive.
