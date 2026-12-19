"""Entry 2, task 5: input drift (PSI) and the model's metric, period by period, on one time axis.

Each period is what the nightly batch would score: the trailing window of the same length as the training
window, ending on that day. The reference is the training window itself. Periods that end before the holdout
overlap the training days (column overlap_days); only the last period is wholly unseen (the frozen holdout).

    python scripts/drift.py                 # trains the given model on the configured training window
    python scripts/drift.py --track         # also logs the table and figure to MLflow
Writes reports/drift.csv and docs/figures/drift.png.
"""
import argparse
import json
import logging
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from aml_triage.config import load_config  # noqa: E402
from aml_triage.features import account_table  # noqa: E402
from aml_triage.gate import score_all, split_tx  # noqa: E402
from aml_triage.load import load_transactions, prepare  # noqa: E402
from aml_triage.train import make_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOP_N = 6                      # features that matter most, by the model's own gain importance
log = logging.getLogger("drift")


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of cur against ref, on ref's quantile bins (merged where values repeat)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    c = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--track", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    tx = prepare(load_transactions(cfg), cfg)
    train_tx, _ = split_tx(tx, cfg)
    length = (cfg.holdout_start - cfg.train_start).days

    ref = account_table(train_tx)
    features = [c for c in ref.columns if c != "y"]
    model = make_model(cfg.seed).fit(ref[features], ref.y)
    gain = pd.Series(model.booster_.feature_importance("gain"), index=features).sort_values(ascending=False)
    top = list(gain.index[:TOP_N])
    log.info("top %d features by gain: %s", TOP_N, top)

    rows = []
    last = (cfg.window_end - pd.Timedelta(days=1)).normalize()
    for end in pd.date_range(cfg.holdout_start - pd.Timedelta(days=1), last, freq="D"):
        start = end - pd.Timedelta(days=length - 1)
        d = tx[(tx.ts >= start) & (tx.ts < end + pd.Timedelta(days=1))]
        tab = ref if end < cfg.holdout_start and start == cfg.train_start else account_table(d)
        p = model.predict_proba(tab[features])[:, 1]
        m = score_all(tab.y.values, p, cfg.analyst_capacity, rounds=200, seed=cfg.seed)
        overlap = max(0, (min(end + pd.Timedelta(days=1), cfg.holdout_start) - max(start, cfg.train_start)).days)
        row = {"period_end": end.date(), "window": f"{start.date()}..{end.date()}", "overlap_days": overlap,
               "accounts": len(tab), "laundering": int(tab.y.sum()), "base_rate": tab.y.mean(),
               "tx": len(d), "tx_laundering_share": d.is_laundering.mean(),
               **{f"psi_{f}": psi(ref[f].values, tab[f].values) for f in top}}
        row["accounts_vs_ref"] = len(tab) / len(ref)
        if "pagerank" in top:   # pagerank sums to 1 over the graph, so it scales with 1/accounts: remove that
            row["psi_pagerank_x_n"] = psi(ref.pagerank.values * len(ref), tab.pagerank.values * len(tab))
        row["psi_max"] = max(row[f"psi_{f}"] for f in top)
        row["psi_mean"] = float(np.mean([row[f"psi_{f}"] for f in top]))
        for k in ["auprc", "precision_at_k"]:
            row[k], row[f"{k}_low"], row[f"{k}_high"] = m[k]["value"], m[k]["low"], m[k]["high"]
        rows.append(row)
        log.info("%s: psi_max %.3f, auprc %.3f, p@%d %.3f, overlap %d day(s)", row["window"], row["psi_max"],
                 row["auprc"], cfg.analyst_capacity, row["precision_at_k"], overlap)
    out = pd.DataFrame(rows)
    (ROOT / "reports").mkdir(exist_ok=True)
    out.to_csv(ROOT / "reports" / "drift.csv", index=False)

    x = pd.to_datetime(out.period_end)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    a1.plot(x, out.psi_max, color="lightgrey", lw=7, zorder=1, label="max of top features")
    for f in top:
        a1.plot(x, out[f"psi_{f}"], marker="o", lw=1.2, zorder=2, label=f)
    if "psi_pagerank_x_n" in out:
        a1.plot(x, out.psi_pagerank_x_n, ls="--", color="black", marker="x", zorder=3, label="pagerank x accounts")
    a1.set_yscale("symlog", linthresh=0.1)
    a1.set_yticks([0, 0.1, 0.25, 1, 5])
    a1.set_yticklabels(["0", "0.1", "0.25", "1", "5"])
    a1.axhline(0.1, ls=":", color="grey", label="PSI 0.1: watch")
    a1.axhline(0.25, ls="--", color="grey", label="PSI 0.25: alert level")
    a1.set_ylabel("PSI vs training window")
    a1.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    a1.set_title(f"Input drift and model metric per nightly period ({length}-day trailing window)")
    a2.fill_between(x, out.auprc_low, out.auprc_high, alpha=0.2)
    a2.plot(x, out.auprc, marker="o", label="AUPRC (95 % interval)")
    a2.plot(x, out.precision_at_k, marker="s", label=f"precision@{cfg.analyst_capacity}")
    if cfg.gate_threshold:
        a2.axhline(cfg.gate_threshold, ls="--", color="red", label=f"gate: {cfg.gate_metric} {cfg.gate_threshold:g}")
    a2.set_ylim(0, 1.05)
    a2.set_ylabel("metric")
    a2.set_xlabel("period end (last day scored) and days shared with the training window")
    a2.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    a2.set_xticks(x)
    a2.set_xticklabels([f"{d:%d %b}\n" + ("training (in-sample)" if ov == length else f"{ov}d overlap")
                        for d, ov in zip(x, out.overlap_days)])
    fig.tight_layout()
    fig_path = ROOT / "docs" / "figures" / "drift.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    print(out[["window", "overlap_days", "accounts_vs_ref", "base_rate", "psi_max", "psi_pagerank_x_n", "auprc",
               "precision_at_k"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if args.track and os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow["tracking_uri"]).lower() != "none":
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow["tracking_uri"]))
        mlflow.set_experiment(cfg.mlflow["experiment"])
        with mlflow.start_run(run_name="drift-monitoring"):
            mlflow.log_params({"train_start": str(cfg.train_start.date()), "period_days": length, "top_features": json.dumps(top)})
            mlflow.log_artifact(str(ROOT / "reports" / "drift.csv"))
            mlflow.log_artifact(str(fig_path))


if __name__ == "__main__":
    main()
