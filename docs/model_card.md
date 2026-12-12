# Model card: aml_triage (graph-based AML account triage)

Registered version: `aml_triage/<v>` (champion) · MLflow run `<run id>` · commit `<sha>` · <date>

## Intended use
- **Who**: AML analysts in a bank's financial-intelligence team, through a nightly batch queue of the top 200
  accounts (`analyst_capacity`).
- **For**: deciding which accounts to investigate first. Every alert is reviewed by a person (human in the loop).
- **Not for**: automatically blocking accounts, filing suspicious-activity reports without review, credit or
  customer decisions, or any data other than the synthetic IBM HI-Small set it was built on.

## Data
- IBM Transactions for AML, HI-Small (synthetic, CDLA-Sharing-1.0). No personal data.
- Training: transactions from <train_start> to 2022-09-05, <N> accounts (<n> laundering). SHA-256 `<data_sha256>`.
- Holdout: 2022-09-06 to 2022-09-10, frozen, <N> accounts (<n> laundering). SHA-256 `<holdout_sha256>`.
- Label: an account is positive if it takes part in at least one laundering transaction in the window.
- What the data lacks: <customer attributes, KYC, real-world typologies; only 10 usable days (after 10 Sep the
  simulator emits laundering only)>.

## Metrics (frozen forward holdout)
| Metric | Value | 95 % interval | Random | Rule (usd_out) |
|---|---|---|---|---|
| <gate metric> (gate, threshold <t>) | <> | <> | <> | <> |
| precision@200 | <> | <> | <> | <> |
| random-split <gate metric>, for comparison | <> | <> | | |

Gate decision and reasons: `docs/adr/0001-gate-metric.md`.

## Limitations
- <Forward vs random gap: <x> vs <y>; accounts seen in training make the random split optimistic.>
- <New accounts (never seen in training) score far worse: Entry 1 lift 8.6x vs 27.5x.>
- <Volume-dependent features (degrees, counts, pagerank) shift when daily volume shifts: see Monitoring.>
- <4-node cycles are not detected by the given structural signals (xfail test).>
- <Fixed FX table, an approximation.>

## Monitoring
- Drift: PSI of the <6> most important features, each nightly 5-day window against the training window
  (`scripts/drift.py`, `reports/drift.csv`, figure `docs/figures/drift.png`).
- **Alert**: <e.g. max PSI > <x> on two consecutive nights.>
- **Retraining trigger**: <e.g. labelled <gate metric> on the latest fully labelled window below <t>, or alert
  persists for <n> nights. Retraining goes through `make register` (gate) and never moves the champion by itself.>
- Labels arrive only after investigation (weeks), so the metric lags; drift is the early signal.

## Rollback
- Who may move `champion`: <the model owner, with the MLRO's approval, recorded in the PR or ticket>.
- How: `make champion V=<previous version>`, then the next batch run `aml-score --model-uri
  models:/aml_triage@champion` scores with it. Check: the run log and the `predictions.model_version` column show
  `aml_triage/<previous version>`.
- Previous good version: `aml_triage/<v>` (<train_start>).

## Review
- Reviewed by: <classmate>, <date>, against three readers (manager, regulator, engineer on call).
- Change made after the review: <the one change, and which reader it served>.
