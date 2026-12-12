# aml-triage — ARI3217 Task 01: graph-based AML triage

The given account-level triage model from `notebooks/reference/01_aml_graph_triage.ipynb`,
packaged unchanged: nightly batch scoring that ranks accounts for an AML analyst queue (top 200).

## Data
- IBM Transactions for Anti-Money Laundering, `HI-Small` split (Kaggle: `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`).
- Licence: CDLA-Sharing-1.0 (derived data carries the same licence). Synthetic, no personal data.
- **Sampling rule:** transactions with `WINDOW_START = 2022-09-01` ≤ ts < `WINDOW_END = 2022-09-11`
  (after 10 Sep the data is laundering-only). Forward split at `2022-09-06`. See `config/config.yaml`.
- The data is downloaded on first run with `kagglehub`. Put `KAGGLE_API_TOKEN=...` in `.env`
  (or `~/.kaggle/kaggle.json`). `data/` is never committed.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```
Tested on Python 3.14.4 (WSL2 Ubuntu 26.04, 6 cores / 10 GB). Peak run about 4 min.

## Run
```bash
aml-train            # writes reports/metrics.json, reports/queue_top200.csv, models/model.joblib
pytest -v            # unit tests on hand-built data (no dataset needed)
```

## Reproduced numbers (commit 30d4c31)
| | Notebook | Package |
|---|---|---|
| Accounts / features | 515,070 · 19 + 12 | 515,070 · 19 + 12 |
| Held-out | 154,521 (1,759 laundering) | same, SHA-256 `d4d1fbf90a2856e4…` |
| AUPRC (transductive) | 0.292 | 0.292 |
| Top-200 true laundering | 198 | 198 |
| Forward AUPRC (days 6–10) | 0.247 | 0.247 |
| New-account lift | 8.6× | 8.6× |

## Layout
`src/aml_triage/` — `config.py`, `load.py` (data, FX table), `graph.py` (edges without self-loops, structural signals),
`features.py`, `train.py` (the given LightGBM model, evaluation, queue), `cli.py` (`aml-train`).
`notebooks/01_aml_triage.ipynb` is a thin client; `notebooks/reference/` holds the original.
## The pipeline (Entry 2)
| Target | What it does | Fails when |
|---|---|---|
| `make lint` | ruff, pinned rule set | a rule is broken |
| `make test` | pytest | a test fails |
| `make validate` | `aml-validate`: pandera schema on the window, then the split (tail, thin days, dates) | the data or split is invalid |
| `make gate` | `aml-gate`: trains on `[train_start, holdout_start)`, scores the frozen forward holdout | exit 1 below threshold, 2 holdout changed, 3 data missing |
| `make ci` | all four, in order | the first failure |

`make gate SPLIT=random` scores a random 30 % split of the same accounts, for comparison only.
GitHub Actions runs `make ci` on every push and pull request (`.github/workflows/ci.yml`); the dataset comes from
the `KAGGLE_API_TOKEN` repository secret and is cached between runs.

## Tracking, registry and rollback (Entry 2)
```bash
make mlflow                                 # Postgres + MLflow server, UI on http://localhost:5000
make train TRAIN_START=2022-09-02           # one tracked run (params, metrics, commit, data + holdout SHA-256)
make register                               # track, then register: refused unless gated, frozen holdout, clean tree
make champion V=2                           # point the champion alias at a version; rollback = an older V
aml-score --model-uri models:/aml_triage@champion --start 2022-09-06 --end 2022-09-11
make card V=2                               # attach docs/model_card.md to version 2
make drift                                  # PSI and metric per nightly window -> docs/figures/drift.png
```
