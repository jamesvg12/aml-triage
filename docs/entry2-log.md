# Entry 2 log

## Holdout (frozen)
- Window 2022-09-06 to 2022-09-11 (exclusive): 2,310,405 transactions, 372,954 accounts, 3,357 laundering (0.90 %)
- SHA-256 3164876c3508a513a8b55f445fe0a91ebfb74fc48a85cf1aecc32ad7576728d3 (config.yaml, commit a2d50fd)

## Splits (MLflow experiment aml_triage, commit d206796)
| Run | Split | Train from | AUPRC (95 % CI) | ROC-AUC | p@200 | Registered |
|---|---|---|---|---|---|---|
| 66d5ceb1 | random 30 % | 2022-09-01 | 0.289 (0.268-0.310) | 0.906 | 0.985 | refused (not forward) |
| daea0374 | forward | 2022-09-01 | 0.247 (0.232-0.262) | 0.848 | 1.000 | v1 |
| fc621080 | forward | 2022-09-02 | 0.315 (0.299-0.331) | 0.882 | 1.000 | v2 (champion) |
| 36a34afe | forward | 2022-09-04 | 0.183 (0.169-0.197) | 0.746 | 0.980 | v3 |
- Baselines on the holdout: random ranking AUPRC 0.009, rule usd_out AUPRC 0.017
- Earlier runs FAILED while saving the model: mlflow-skinny has no skops; fixed in d206796 (cloudpickle)

## Gate (ADR 0001): AUPRC >= 0.09 (10 x base rate)
- Passing CI: https://github.com/jamesvg12/aml-triage/actions/runs/50509074648 (commit 38e7ab7)
- Failing CI: https://github.com/jamesvg12/aml-triage/actions/runs/48974490713 (attempt 2, branch longer-training-window,
  holdout_start moved to 2022-09-07, blocked at validate). Attempt 1 failed only because the KAGGLE_API_TOKEN secret was missing.

## Registry and rollback
- champion: v2. Rollback test 2026-12-19: rollback 18:05-18:09: alias 2 -> 1, scoring run ccca2407 used aml_triage/1;
  alias 1 -> 2, scoring run 2f74c79b used aml_triage/2 (earlier test: e94e05bb / a95531cc)
- Scoring takes 93-122 s per batch, of which 70-87 s is Louvain, a feature the registered model does not use

## Drift (scripts/drift.py, MLflow run ba1cc94b, commit 38e7ab7)
- 4-day nightly windows vs training window 2022-09-02..05; top features: n_cur_out, pagerank, usd_in_mean, usd_in, n_banks_in, n_in
- AUPRC by window: 0.577 (in-sample), 0.371, 0.348, 0.336, 0.305, 0.302 (last two unseen); p@200 1.000 throughout
- pagerank PSI 4.7-5.4 on every window; every other feature < 0.25 except n_in 0.604 once (5-8 Sep)
- Cause: 34 % of accounts share one pagerank floor value, which moves 1.5317e-6 -> 1.5988e-6 between same-size windows;
  631 of the model's 3,386 pagerank splits fall between the two. Not graph size: pagerank x accounts PSI stays ~4.7
