"""Entry 2: the checks that guard the pipeline are themselves tested."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from aml_triage import gate
from aml_triage.config import load_config
from aml_triage.train import precision_at_k
from aml_triage.validate import check_split, schema


@pytest.fixture
def ranked():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    p = rng.random(5000) + y * rng.random(5000)          # some skill, no ties
    return y, p


def test_metrics_match_sklearn(ranked):
    y, p = ranked
    order = np.argsort(-p)
    m = gate._weighted_metrics(y[order].astype(float), np.ones(len(y)), 200)
    assert m["auprc"] == pytest.approx(average_precision_score(y, p))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert (m["precision_at_k"], m["recall_at_k"]) == pytest.approx(precision_at_k(y, p, 200))


def test_bootstrap_interval_contains_the_point(ranked):
    y, p = ranked
    out = gate.score_all(y, p, k=200, rounds=200, seed=1)
    for v in out.values():
        assert v["low"] <= v["value"] <= v["high"]


def test_random_baseline_is_the_base_rate(ranked):
    y, p = ranked
    assert gate.baselines(y, p, 200)["random"]["auprc"] == pytest.approx(y.mean())


def _tx(n=6, day="2022-09-02", laundering=(0,)):
    return pd.DataFrame({"ts": pd.date_range(day, periods=n, freq="h"), "from_bank": "1", "from_acct": list("ABCDEF")[:n],
                         "to_bank": "2", "to_acct": list("BCDEFA")[:n], "amt_recv": 10.0, "recv_cur": "US Dollar",
                         "amt_paid": 10.0, "pay_cur": "US Dollar", "fmt": "ACH",
                         "is_laundering": [int(i in laundering) for i in range(n)]})


def test_fingerprint_sees_one_flipped_label():
    tx = _tx()
    assert gate.tx_fingerprint(tx) == gate.tx_fingerprint(tx.copy())
    assert gate.tx_fingerprint(tx) != gate.tx_fingerprint(tx.assign(is_laundering=[1, 1, 0, 0, 0, 0]))


def test_schema_rejects_an_unknown_currency_and_a_negative_amount():
    cfg = load_config("config/config.yaml")
    bad = _tx().assign(pay_cur=["US Dollar", "Doubloon", "US Dollar", "US Dollar", "US Dollar", "US Dollar"],
                       amt_paid=[10.0, 10.0, -5.0, 10.0, 10.0, 10.0])
    with pytest.raises(Exception) as err:
        schema(cfg).validate(bad, lazy=True)
    cases = set(err.value.failure_cases.failure_case.astype(str))
    assert {"Doubloon", "-5.0"} <= cases


def test_split_check_names_the_laundering_only_tail():
    cfg = load_config("config/config.yaml")
    problems = check_split(_tx(laundering=range(6)), cfg)
    assert any("laundering-only tail" in p for p in problems)
