"""Effective number of independent trials."""
import numpy as np
import pandas as pd

from atl.validation import trials


def test_near_copies_form_one_cluster():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.02, (5, 170))
    copies = np.vstack([b + rng.normal(0, 0.002, (40, 170)) for b in base])   # 5 ideas x 40 near-copies
    assert trials.n_clusters(copies, 0.8) == 5
    indep = rng.normal(0, 0.02, (60, 170))
    assert trials.n_clusters(indep, 0.8) == 60
    flat = np.zeros((10, 170))                                                  # identical to the champion
    assert trials.n_clusters(np.vstack([flat, indep[:3]]), 0.8) == 4


def test_effective_counts_by_origin(market):
    rng = np.random.default_rng(1)
    months = pd.period_range("2015-01", periods=120, freq="M")
    idea = rng.normal(0, 0.02, 120)
    sigs = [pd.Series(idea + rng.normal(0, 0.002, 120), index=months) for _ in range(60)]
    sigs += [pd.Series(rng.normal(0, 0.02, 120), index=months) for _ in range(40)]
    trials.save("Rtest", [f"m{i}" for i in range(60)] + [f"r{i}" for i in range(40)],
                ["mutation"] * 60 + ["random"] * 40, sigs)
    e = trials.effective({"mutation": 600, "random": 400, "llm": 10})
    assert e["ratio_by_origin"]["random"] == 1.0
    assert e["ratio_by_origin"]["mutation"] < 0.05
    assert e["ratio_by_origin"]["llm"] == 1.0                 # too few signatures: counted in full
    assert 410 < e["n_effective"] < 450 and e["n_raw"] == 1010
    (trials._dir() / "Rtest.npz").unlink()


def test_signature_is_monthly_excess():
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    champ = pd.Series(0.001, index=idx)
    cand = pd.Series(0.002, index=idx)
    s = trials.signature(cand, champ)
    assert len(s) == 3 and np.allclose(s.to_numpy(), [0.001 * (idx.month == m).sum() for m in (1, 2, 3)])
