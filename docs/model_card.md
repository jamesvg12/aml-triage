# Model card: aml_triage (graph-based AML account triage)

Registered version `aml_triage/2` (alias `champion`) · MLflow run `fc621080` · commit `d206796` · 2026-12-19

## Intended use
- **Who**: AML analysts in a bank's financial-intelligence team, through a nightly batch queue of the 200
  highest-scored accounts.
- **For**: deciding which accounts to investigate first. Every alert is reviewed by a person.
- **Not for**: blocking accounts or filing suspicious-activity reports without review, credit or customer
  decisions, or any data other than the synthetic IBM HI-Small set it was built on.

## Data
- IBM Transactions for Anti-Money Laundering, HI-Small split (synthetic, CDLA-Sharing-1.0). No personal data.
- Training: transactions from 2022-09-02 to 2022-09-05: 372,326 accounts, 2,371 laundering. 1 Sep is left out on
  purpose: the data card shows a one-day Reinvestment burst that does not recur.
- Holdout: 2022-09-06 to 2022-09-10, frozen: 372,954 accounts, 3,357 laundering (0.90 %).
  SHA-256 `3164876c3508a513…`; the gate refuses to run if it changes.
- Label: an account is positive if it takes part in at least one laundering transaction in the window.
- Missing: customer and KYC attributes, real typologies, and time. Only 10 usable days exist; after 10 Sep the
  simulator produces laundering only.

## Metrics (frozen forward holdout)
| Metric | Value | 95 % interval | Random ranking | Rule (usd_out) |
|---|---|---|---|---|
| AUPRC (gate, threshold 0.09) | 0.315 | 0.299 to 0.331 | 0.009 | 0.017 |
| precision@200 | 1.000 | 1.000 to 1.000 | 0.009 | 0.085 |
| recall@200 | 0.060 | 0.058 to 0.062 | 0.0005 | 0.005 |
| ROC-AUC | 0.882 | 0.877 to 0.888 | 0.500 | 0.652 |

Same model on a random 30 % split of accounts: AUPRC 0.289. Gate decision: `docs/adr/0001-gate-metric.md`.

## Limitations
- **pagerank depends on the graph it was computed on.** 34 % of accounts share one floor value, and that floor
  moves between windows (1.53e-6 in training, 1.60e-6 on 6-9 Sep) even when the account count is the same.
  631 of the model's 3,386 pagerank splits sit between the two floors, so a third of all accounts take a different
  branch than they would have in training. A random split hides this: train and test share one graph.
- Accounts never seen in training score far worse (Entry 1: lift 8.6x against 27.5x overall).
- Precision@200 is 1.000 on every window tried, so the queue looks perfect even when the wider ranking is worse.
- 4-node cycles are not detected by the structural signals (known failing test).
- Currencies are converted with a fixed FX table.

## Monitoring
- `scripts/drift.py`: each night's 4-day window against the training window. PSI on the 6 most important features,
  AUPRC and precision@200 on one time axis (`docs/figures/drift.png`, `reports/drift.csv`).
- **Alert**: PSI above 0.25 on any monitored feature except pagerank, two nights in a row. pagerank is left out
  because it shifts every night by construction (PSI 4.7 to 5.4 on every window); its shift is a known limitation,
  not news. On 2-10 Sep this rule would not have fired: n_in reached 0.60 on one night only.
- **Retraining trigger**: AUPRC on the latest fully labelled window below 0.25 (about 20 % under the champion's
  0.315) on two windows in a row, or below the gate (0.09) once. Unseen windows scored 0.302 and 0.305.
- Labels only arrive after investigations, often weeks later, so the metric lags and drift is the early warning.
- A retrained model goes through `make register` (gate) like any other. Retraining never moves the champion by itself.

## Rollback
- Who may move `champion`: the model owner, with the MLRO's approval recorded in the ticket.
- How: `make champion V=<previous version>`; the next batch run (`aml-score --model-uri models:/aml_triage@champion`)
  uses it. The run log and `predictions.model_version` show which version scored.
- Tested 2026-12-19: champion 2 -> 1 -> 2. Run `e94e05bb` scored with `aml_triage/2`, run `a95531cc` with
  `aml_triage/1`. Moving the alias took about 2 s; nothing was retrained or redeployed.
- Previous good version: `aml_triage/1` (training from 2022-09-01, AUPRC 0.247).

## Review
- Reviewed by: <classmate>, <date>, reading as a manager, a regulator and an engineer on call.
- Change made after the review: <the one change, and which reader it served>.
