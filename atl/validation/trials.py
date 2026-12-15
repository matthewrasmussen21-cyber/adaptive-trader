"""Effective number of independent trials for the deflated Sharpe test.

Raw counting treats every tested spec as an independent attempt. Thousands of near-copies of
one idea (same signal, slightly different settings) are really one attempt, and counting them
separately overstates the luck penalty. Standard practice (Lopez de Prado) is to cluster the
trials by the correlation of their returns and count clusters.

Here each candidate leaves a signature: its monthly excess return over the champion across the
walk-forward measurement window. Signatures are clustered (average linkage on correlation
distance); trials whose excess returns correlate at or above `cluster_corr` on average are one
bet. Candidates tested before signatures existed are counted with the ratio (clusters per
trial) measured within their own origin (random, mutation, repair, ...), which ignores merges
across origins and so errs high.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import config, paths

MIN_PER_ORIGIN = 30


def _dir() -> Path:
    d = paths().registry / "signatures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def signature(cand: pd.Series, champ: pd.Series) -> pd.Series:
    """Monthly excess return of a candidate over the champion (sum of daily differences)."""
    ex = cand.reindex(champ.index).fillna(0.0) - champ
    return ex.groupby(ex.index.to_period("M")).sum()


def save(run_id: str, hashes: list[str], origins: list[str], sigs: list[pd.Series]) -> None:
    if not sigs:
        return
    months = np.array([str(m) for m in sigs[0].index], dtype="U")
    mat = np.vstack([s.reindex(sigs[0].index).to_numpy(dtype="float32") for s in sigs]).astype("float16")
    np.savez_compressed(_dir() / f"{run_id}.npz", hashes=np.array(hashes, dtype="U"),
                        origins=np.array([str(o) for o in origins], dtype="U"), months=months, sig=mat)


def load_all() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, O, M = [], [], []
    months = None
    for f in sorted(_dir().glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        if months is None:
            months = z["months"]
        if len(z["months"]) != len(months) or (z["months"] != months).any():
            continue                       # measurement window changed; skip incompatible files
        H.append(z["hashes"]); O.append(z["origins"]); M.append(z["sig"].astype("float32"))
    if not H:
        return np.array([]), np.array([]), np.zeros((0, 0), dtype="float32")
    hashes, origins, mat = np.concatenate(H), np.concatenate(O), np.vstack(M)
    _, first = np.unique(hashes, return_index=True)     # a re-gated candidate keeps one signature
    keep = np.sort(first)
    return hashes[keep], origins[keep], mat[keep]


def n_clusters(mat: np.ndarray, corr: float, cap: int = 3000, seed: int = 0) -> float:
    """Number of clusters among the rows (scaled up if a sample was used)."""
    n = len(mat)
    if n <= 1:
        return float(n)
    rows = np.arange(n)
    if n > cap:
        rows = np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))
    X = mat[rows].astype("float64")
    sd = X.std(axis=1)
    flat = sd < 1e-12                       # identical to the champion: one shared "bet"
    k = int(flat.any())
    X = X[~flat]
    if len(X) > 1:
        from scipy.cluster.hierarchy import fcluster, linkage

        Z = linkage(X, method="average", metric="correlation")
        k += int(fcluster(Z, t=1.0 - corr, criterion="distance").max())
    elif len(X) == 1:
        k += 1
    return k * n / len(rows)


def effective(totals_by_origin: dict[str, int], corr: float | None = None) -> dict:
    corr = float(corr if corr is not None else config()["gate"].get("cluster_corr", 0.8))
    hashes, origins, mat = load_all()
    n_raw = int(sum(totals_by_origin.values()))
    ratios, n_eff = {}, 0.0
    for o, total in totals_by_origin.items():
        m = mat[origins == o] if len(mat) else mat
        if len(m) >= MIN_PER_ORIGIN:
            ratios[o] = round(n_clusters(m, corr) / len(m), 4)
        else:
            ratios[o] = 1.0                 # not enough evidence: count every trial
        n_eff += total * ratios[o]
    n_eff = max(1, int(np.ceil(n_eff)))
    return {"n_raw": n_raw, "n_effective": min(n_eff, n_raw) if n_raw else n_eff,
            "cluster_corr": corr, "ratio_by_origin": ratios, "signatures": int(len(mat))}
