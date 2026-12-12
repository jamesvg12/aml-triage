"""aml-validate (Entry 2, Session 5): check the data against a schema and the split, before anything trains on it.

Exit 0 when the window's transactions pass the schema and the training/holdout split is sound, 1 otherwise.
"""
import argparse
import logging
import sys

import pandas as pd
import pandera.pandas as pa

from .config import load_config
from .load import FX, MAX_DAILY_LAUNDERING_SHARE, load_transactions

log = logging.getLogger("aml_triage")

FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]   # the dataset card's seven
MIN_DAILY_TX = 100_000      # normal days carry 208k-654k transfers (Entry 1); the tail carries hundreds


def schema(cfg) -> pa.DataFrameSchema:
    """What a valid row of the modelled window looks like. strict: no column the card does not list."""
    return pa.DataFrameSchema({
        "ts": pa.Column("datetime64[ns]", [pa.Check.ge(cfg.window_start), pa.Check.lt(cfg.window_end)]),
        "from_bank": pa.Column(str), "from_acct": pa.Column(str, pa.Check.str_length(min_value=1)),
        "to_bank": pa.Column(str), "to_acct": pa.Column(str, pa.Check.str_length(min_value=1)),
        "amt_recv": pa.Column(float, pa.Check.ge(0)), "recv_cur": pa.Column(str, pa.Check.isin(list(FX))),
        "amt_paid": pa.Column(float, pa.Check.ge(0)), "pay_cur": pa.Column(str, pa.Check.isin(list(FX))),
        "fmt": pa.Column(str, pa.Check.isin(FORMATS)), "is_laundering": pa.Column(int, pa.Check.isin([0, 1])),
    }, strict=True, coerce=True)


def check_split(tx: pd.DataFrame, cfg) -> list[str]:
    """Problems a schema cannot see: the dates, the laundering-only tail, thin days, a holdout with no positives."""
    problems = []
    if not cfg.window_start <= cfg.train_start < cfg.holdout_start < cfg.window_end:
        problems.append(f"need window_start <= train_start < holdout_start < window_end, got {cfg.window_start.date()}, "
                        f"{cfg.train_start.date()}, {cfg.holdout_start.date()}, {cfg.window_end.date()}")
        return problems
    if cfg.holdout_start != cfg.forward_split:
        problems.append(f"holdout_start {cfg.holdout_start.date()} is not the task card's forward split "
                        f"{cfg.forward_split.date()}")
    daily = tx.groupby(tx.ts.dt.floor("D")).agg(n=("ts", "size"), share=("is_laundering", "mean"))
    for day, r in daily.iterrows():
        if r.share > MAX_DAILY_LAUNDERING_SHARE:
            problems.append(f"{day.date()} is {r.share:.0%} laundering (limit {MAX_DAILY_LAUNDERING_SHARE:.0%}): "
                            "the simulator's laundering-only tail is inside the window")
        if r.n < MIN_DAILY_TX:
            problems.append(f"{day.date()} has only {int(r.n):,} transactions (normal days have over {MIN_DAILY_TX:,})")
    expected = pd.date_range(cfg.window_start, cfg.window_end - pd.Timedelta(days=1), freq="D")
    missing = expected.difference(daily.index)
    if len(missing):
        problems.append(f"days with no transactions: {[str(d.date()) for d in missing]}")
    for name, part in [("training window", tx[(tx.ts >= cfg.train_start) & (tx.ts < cfg.holdout_start)]),
                       ("holdout", tx[tx.ts >= cfg.holdout_start])]:
        if part.is_laundering.sum() == 0:
            problems.append(f"the {name} has no laundering transactions: no metric can be computed")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aml-validate", description="Validate the data and the split.")
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    try:
        raw = load_transactions(cfg)
    except FileNotFoundError as e:
        log.error("data not found: %s", e)
        return 1
    tx = raw[(raw.ts >= cfg.window_start) & (raw.ts < cfg.window_end)]
    failed = False
    try:
        tx = schema(cfg).validate(tx, lazy=True)
        log.info("schema: %s transactions in %s to %s valid", f"{len(tx):,}", cfg.window_start.date(), cfg.window_end.date())
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases
        log.error("schema: %d failures\n%s", len(cases), cases.head(20).to_string())
        failed = True
    if not failed:
        for problem in check_split(tx, cfg):
            log.error("split: %s", problem)
            failed = True
    if not failed:
        log.info("split: train %s to %s, holdout %s to %s (exclusive): sound", cfg.train_start.date(),
                 cfg.holdout_start.date(), cfg.holdout_start.date(), cfg.window_end.date())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
