"""The quality gate (Entry 2, Session 5) and run tracking (Session 6).

    aml-gate                         train on [train_start, holdout_start), score the frozen forward holdout, gate
    aml-gate --split random          the same accounts and features, scored on a random 30 % split (for comparison)
    aml-gate --fingerprint           print the holdout's start date and SHA-256, to freeze it in config.yaml
    aml-gate --track                 also record the run in MLflow (params, metrics, commit, fingerprints, model)
    aml-gate --train-start 2022-09-02   override train_start for one run

Exit codes: 0 pass, 1 below the threshold, 2 the frozen holdout has changed, 3 data missing or invalid.
"""
import argparse
import dataclasses
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config
from .features import account_table
from .load import load_transactions, prepare
from .train import make_model

log = logging.getLogger("aml_triage")

TX_COLS = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "recv_cur",
           "amt_paid", "pay_cur", "fmt", "is_laundering"]
METRICS = ["auprc", "roc_auc", "precision_at_k", "recall_at_k"]
RULE_FEATURE = "usd_out"          # the naive baseline: rank accounts by outgoing USD ("biggest movers first")
LAST_RUN = "models/last_run_id"


# ---------------------------------------------------------------- data and fingerprints
def tx_fingerprint(tx: pd.DataFrame) -> str:
    """SHA-256 of a slice of raw transactions (every column, labels included, in file order)."""
    d = tx[TX_COLS].copy()
    for c in d.columns:
        if isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].astype(str)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()


def split_tx(tx: pd.DataFrame, cfg):
    """Training window [train_start, holdout_start) and frozen holdout [holdout_start, window_end)."""
    train = tx[(tx.ts >= cfg.train_start) & (tx.ts < cfg.holdout_start)]
    holdout = tx[tx.ts >= cfg.holdout_start]
    return train, holdout


# ---------------------------------------------------------------- metrics, with an exact bootstrap
def _weighted_metrics(y_sorted: np.ndarray, w: np.ndarray, k: int) -> dict:
    """Every metric on accounts already sorted by descending score, each counted w times (w = 1: the plain score).
    With w from a bootstrap resample this equals scoring the resample, without re-sorting (ties aside)."""
    pos = w * y_sorted
    cum_w, cum_pos = np.cumsum(w), np.cumsum(pos)
    n_pos, n_neg = cum_pos[-1], cum_w[-1] - cum_pos[-1]
    auprc = float(np.sum(pos * cum_pos / np.maximum(cum_w, 1)) / n_pos)
    neg_below = n_neg - np.cumsum(w * (1 - y_sorted))               # negatives ranked after each account
    roc_auc = float(np.sum(pos * neg_below) / (n_pos * n_neg))
    top = np.searchsorted(cum_w, k)                                  # the first k accounts of the resample
    tp_k = cum_pos[min(top, len(w) - 1)] - (cum_w[min(top, len(w) - 1)] - k) * y_sorted[min(top, len(w) - 1)]
    return {"auprc": auprc, "roc_auc": roc_auc, "precision_at_k": float(tp_k / k), "recall_at_k": float(tp_k / n_pos)}


def score_all(y, p, k: int, rounds: int, seed: int) -> dict:
    """Point value and 95 % bootstrap interval of every metric. Resamples accounts with replacement."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")
    ys = y[order].astype(float)
    point = _weighted_metrics(ys, np.ones_like(ys), k)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(rounds):
        w = np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)).astype(float)
        if (w * ys).sum() > 0:
            boots.append(_weighted_metrics(ys, w, k))
    out = {}
    for m in METRICS:
        lo, hi = np.percentile([b[m] for b in boots], [2.5, 97.5])
        out[m] = {"value": point[m], "low": float(lo), "high": float(hi)}
    return out


def baselines(y, rule_score, k: int) -> dict:
    """What no skill scores (random ranking, in expectation) and what a one-line rule scores."""
    y = np.asarray(y)
    prev = y.mean()
    random_rank = {"auprc": prev, "roc_auc": 0.5, "precision_at_k": prev, "recall_at_k": k / len(y)}
    order = np.argsort(-np.asarray(rule_score), kind="stable")
    rule = _weighted_metrics(y[order].astype(float), np.ones(len(y)), k)
    return {"random": {m: float(v) for m, v in random_rank.items()}, f"rule_{RULE_FEATURE}": rule}


# ---------------------------------------------------------------- the evaluation
def evaluate(cfg, split: str = "forward", tx: pd.DataFrame | None = None):
    """Train the given model and score it. forward: on the frozen holdout. random: on a random 30 % of the
    accounts of the same 10 days (the Entry 1 way). Returns (model, features, result dict)."""
    t0 = time.time()
    if tx is None:
        tx = prepare(load_transactions(cfg), cfg)
    train_tx, holdout_tx = split_tx(tx, cfg)
    fp_holdout, fp_train = tx_fingerprint(holdout_tx), tx_fingerprint(train_tx)
    if split == "forward":
        tr, te = account_table(train_tx), account_table(holdout_tx)
        label = f"frozen forward holdout {cfg.holdout_start.date()} to {cfg.window_end.date()} (exclusive)"
    else:
        tab = account_table(tx[tx.ts >= cfg.train_start])
        i_tr, i_te = train_test_split(np.arange(len(tab)), test_size=0.3, random_state=cfg.seed, stratify=tab.y)
        tr, te = tab.iloc[i_tr], tab.iloc[i_te]
        label = f"random 30 % of accounts, {cfg.train_start.date()} to {cfg.window_end.date()}"
    features = [c for c in tr.columns if c != "y"]
    t = time.time()
    model = make_model(cfg.seed).fit(tr[features], tr.y)
    fit_s = time.time() - t
    p = model.predict_proba(te[features])[:, 1]
    k = cfg.analyst_capacity
    result = {
        "split": split, "scored_on": label,
        "train_accounts": len(tr), "train_laundering": int(tr.y.sum()),
        "test_accounts": len(te), "test_laundering": int(te.y.sum()),
        "seen_in_training": int(te.index.isin(tr.index).sum()),
        "k": k, "metrics": score_all(te.y.values, p, k, cfg.bootstrap_rounds, cfg.seed),
        "baselines": baselines(te.y.values, te[RULE_FEATURE].values, k),
        "holdout_sha256": fp_holdout, "train_sha256": fp_train,
        "fit_s": fit_s, "total_s": time.time() - t0,
    }
    return model, features, result


# ---------------------------------------------------------------- printing and tracking
def report(result: dict, cfg) -> str:
    b = result["baselines"]
    rule = f"rule_{RULE_FEATURE}"
    lines = [f"Scored on the {result['scored_on']}",
             f"  train {result['train_accounts']:,} accounts ({result['train_laundering']:,} laundering) | "
             f"test {result['test_accounts']:,} ({result['test_laundering']:,} laundering, "
             f"{result['seen_in_training']:,} also in training)",
             f"  {'metric':<15}{'model':>8}{'95 % interval':>20}{'random':>9}{rule:>14}"]
    for m in METRICS:
        v = result["metrics"][m]
        lines.append(f"  {m:<15}{v['value']:>8.3f}{v['low']:>11.3f} to {v['high']:.3f}{b['random'][m]:>9.4f}{b[rule][m]:>14.3f}")
    lines.append(f"  (k = {result['k']}, the analyst capacity; interval: {cfg.bootstrap_rounds} bootstrap resamples)")
    return "\n".join(lines)


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def track(model, features, result, cfg, passed) -> str:
    """Record the run in MLflow: parameters, metrics, commit, data fingerprints, gate outcome and the model."""
    import mlflow
    import mlflow.lightgbm
    from .train import LGBM_PARAMS
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow["tracking_uri"]))
    mlflow.set_experiment(cfg.mlflow["experiment"])
    with mlflow.start_run(run_name=f"{result['split']}-from-{cfg.train_start.date()}") as run:
        mlflow.log_params({"split": result["split"], "seed": cfg.seed, "train_start": str(cfg.train_start.date()),
                           "holdout_start": str(cfg.holdout_start.date()), "window_end": str(cfg.window_end.date()),
                           "analyst_capacity": cfg.analyst_capacity, "n_features": len(features),
                           "train_accounts": result["train_accounts"], "test_accounts": result["test_accounts"],
                           **{f"lgbm_{k}": v for k, v in LGBM_PARAMS.items()}})
        for m, v in result["metrics"].items():
            mlflow.log_metrics({m: v["value"], f"{m}_low": v["low"], f"{m}_high": v["high"]})
        mlflow.log_metrics({f"baseline_random_{m}": v for m, v in result["baselines"]["random"].items()})
        mlflow.log_metrics({f"baseline_rule_{m}": v for m, v in result["baselines"][f"rule_{RULE_FEATURE}"].items()})
        mlflow.log_metric("fit_s", result["fit_s"])
        commit = _git("rev-parse", "HEAD")
        dirty = str(bool(_git("status", "--porcelain", "--untracked-files=no"))).lower()
        mlflow.set_tags({"git_commit": commit, "git_dirty": dirty,
                         "data_sha256": result["train_sha256"], "holdout_sha256": result["holdout_sha256"],
                         "holdout_frozen": str(result["holdout_sha256"] == cfg.holdout_sha256).lower(),
                         "gate_metric": cfg.gate_metric, "gate_threshold": cfg.gate_threshold,
                         "gate_passed": str(passed).lower()})
        mlflow.log_dict(result, "gate_result.json")
        logged = mlflow.lightgbm.log_model(model, name="model", serialization_format="cloudpickle", input_example=pd.DataFrame(
            np.zeros((2, len(features))), columns=features))
        mlflow.set_tag("model_uri", logged.model_uri)
        Path(LAST_RUN).parent.mkdir(exist_ok=True)
        Path(LAST_RUN).write_text(run.info.run_id)
        log.info("run %s recorded in MLflow (commit %s, dirty %s)", run.info.run_id, commit[:7], dirty)
        return run.info.run_id


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aml-gate", description="Score the given model and apply the quality gate.")
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--split", choices=["forward", "random"], default="forward")
    ap.add_argument("--train-start", help="override train_start for this run (YYYY-MM-DD)")
    ap.add_argument("--fingerprint", action="store_true", help="print the holdout start and SHA-256, then exit")
    ap.add_argument("--track", action="store_true", help="record the run in MLflow")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.train_start:
        cfg = dataclasses.replace(cfg, train_start=pd.Timestamp(args.train_start))
    if not cfg.train_start < cfg.holdout_start < cfg.window_end:
        log.error("need train_start < holdout_start < window_end, got %s, %s, %s",
                  cfg.train_start.date(), cfg.holdout_start.date(), cfg.window_end.date())
        return 3
    try:
        tx = prepare(load_transactions(cfg), cfg)
    except (FileNotFoundError, ValueError) as e:      # no data, or data that fails prepare()'s input checks
        log.error("cannot run the gate: %s", e)
        return 3
    _, holdout = split_tx(tx, cfg)
    fingerprint = tx_fingerprint(holdout)
    if args.fingerprint:
        print(f"holdout_start: \"{cfg.holdout_start.date()}\"   # {len(holdout):,} transactions")
        print(f"holdout_sha256: \"{fingerprint}\"")
        return 0
    # 1. The goalposts: refuse to score if the holdout is not the one frozen in config.yaml.
    if fingerprint != cfg.holdout_sha256:
        log.error("holdout fingerprint changed: expected %s, found %s", cfg.holdout_sha256[:12], fingerprint[:12])
        return 2
    model, features, result = evaluate(cfg, args.split, tx)
    # 2. Report every metric, so the choice of gate metric stays visible.
    print(report(result, cfg))
    name, threshold = cfg.gate_metric, cfg.gate_threshold
    value = result["metrics"][name]["value"]
    passed = value >= threshold
    root = Path(args.config).resolve().parent.parent
    (root / "reports").mkdir(exist_ok=True)
    (root / "reports" / f"gate_{args.split}.json").write_text(json.dumps(
        {**result, "gate_metric": name, "gate_threshold": threshold, "gate_passed": passed}, indent=2))
    if args.track and os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow.get("tracking_uri", "none")).lower() != "none":
        track(model, features, result, cfg, passed)
    # 3. The gate. Only the frozen forward holdout decides; the random split is for comparison.
    if args.split == "random":
        print(f"(random split: for comparison only, not a gate) {name} {value:.3f}")
        return 0
    if not passed:
        print(f"GATE FAIL: {name} {value:.3f} is below {threshold:g}")
        return 1
    print(f"GATE PASS: {name} {value:.3f} meets {threshold:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
