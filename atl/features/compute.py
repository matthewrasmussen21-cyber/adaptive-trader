"""Base feature computation. Every feature at row t uses only data at or before t
(fundamentals and FRED macro additionally lagged one day)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import Panel, eligibility
from .registry import MKT, XS

ANN = np.sqrt(252)
STALE_DAYS = 400


def _ret(px: pd.DataFrame, k: int) -> pd.DataFrame:
    return px / px.shift(k) - 1


class _Fundamentals:
    """Point-in-time fundamentals on the panel grid, materialized one metric at a time
    (float32) so memory stays bounded. A filing becomes effective the trading day AFTER
    its filing date (1-day lag) and goes stale after STALE_DAYS without a new filing."""

    def __init__(self, p: Panel):
        self.p = p
        D, N = len(p.dates), len(p.tickers)
        self.shape = (D, N)
        self.snaps = None
        if p.snapshots is None or p.snapshots.empty:
            return
        snaps = p.snapshots.dropna(subset=["cik"]).copy()
        snaps["cik"] = snaps["cik"].astype(int)
        snaps = snaps.sort_values(["cik", "avail"]).reset_index(drop=True)
        cik_of = p.listings["cik"]
        col_of_cik: dict[int, list[int]] = {}
        for j, c in enumerate(cik_of.values):
            if c is not None and not pd.isna(c):
                col_of_cik.setdefault(int(c), []).append(j)
        rows = np.searchsorted(p.dates.values, (snaps["avail"] + pd.Timedelta(days=1)).values, side="left")
        R, J, S = [], [], []
        for idx, (c, r) in enumerate(zip(snaps["cik"].values, rows)):
            if r >= D:
                continue
            for j in col_of_cik.get(int(c), ()):
                R.append(r); J.append(j); S.append(idx)
        if not R:
            return
        k = pd.DataFrame({"R": R, "J": J, "S": S}).drop_duplicates(["R", "J"], keep="last")
        self.R, self.J, self.S = k["R"].to_numpy(), k["J"].to_numpy(), k["S"].to_numpy()
        self.snaps = snaps

    def _ffill(self, arr: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(arr, index=self.p.dates, columns=self.p.tickers).ffill(limit=STALE_DAYS)

    def get(self, col: str) -> pd.DataFrame:
        arr = np.full(self.shape, np.nan, dtype="float32")
        if self.snaps is not None and col in self.snaps:
            arr[self.R, self.J] = self.snaps[col].to_numpy(dtype="float32")[self.S]
        return self._ffill(arr)

    def since(self) -> pd.DataFrame:
        arr = np.full(self.shape, np.nan, dtype="float32")
        if self.snaps is not None:
            arr[self.R, self.J] = self.R.astype("float32")
        last = self._ffill(arr)
        return (pd.DataFrame(np.arange(self.shape[0], dtype="float32")[:, None].repeat(self.shape[1], axis=1),
                             index=self.p.dates, columns=self.p.tickers) - last)


def _asof_fundamentals(p: Panel, cols: list[str]) -> dict[str, pd.DataFrame]:
    """Eager variant kept for tests and small panels."""
    f = _Fundamentals(p)
    out = {c: f.get(c) for c in cols}
    out["_since"] = f.since()
    return out


EVENT_STALE = 130      # trading days an earnings-event value stays live without a new event
INSIDER_WINDOW = 180   # calendar days of insider trades counted (by filing date)


def _cik_cols(p: Panel) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for j, c in enumerate(p.listings["cik"].values):
        if c is not None and not pd.isna(c):
            out.setdefault(int(c), []).append(j)
    return out


def _earnings_features(p: Panel, adj: pd.DataFrame, spy: pd.Series) -> dict[str, pd.DataFrame]:
    """Abnormal return around each earnings release (8-K item 2.02): close of the last trading
    day before the filing date to the close of the first trading day after it, minus SPY over
    the same window. Known at that second close, so it enters the row of that day."""
    D, N = adj.shape
    react = np.full((D, N), np.nan, dtype="float32")
    base = np.full((D, N), np.nan, dtype="float64")
    spy_base = np.full((D, N), np.nan, dtype="float64")
    at = np.full((D, N), np.nan, dtype="float32")
    ev = p.earnings
    if ev is not None and len(ev):
        cols = _cik_cols(p)
        A = adj.to_numpy(dtype="float64")
        S = spy.to_numpy(dtype="float64")
        dates = p.dates.values
        d = np.searchsorted(dates, ev["filing_date"].values.astype("datetime64[ns]"), side="left")
        for c, di in zip(ev["cik"].astype(int).values, d):
            if di < 1 or di + 1 >= D:
                continue
            for j in cols.get(int(c), ()):
                a0, a1 = A[di - 1, j], A[di + 1, j]
                if not (np.isfinite(a0) and np.isfinite(a1)) or a0 <= 0:
                    continue
                react[di + 1, j] = (a1 / a0 - 1) - (S[di + 1] / S[di - 1] - 1)
                base[di + 1, j] = a1
                spy_base[di + 1, j] = S[di + 1]
                at[di + 1, j] = di + 1
    idx, cols_ = p.dates, p.tickers
    ff = lambda x: pd.DataFrame(x, index=idx, columns=cols_).ffill(limit=EVENT_STALE)  # noqa: E731
    react_f, base_f, spyb_f, at_f = ff(react), ff(base), ff(spy_base), ff(at)
    rows = pd.DataFrame(np.repeat(np.arange(D, dtype="float32")[:, None], N, axis=1), index=idx, columns=cols_)
    spy_now = pd.DataFrame(np.repeat(spy.to_numpy()[:, None], N, axis=1), index=idx, columns=cols_)
    drift = (adj / base_f - 1) - (spy_now / spyb_f - 1)
    return {"earn_react_3d": react_f, "earn_drift": drift, "days_since_earn": rows - at_f}


def _insider_features(p: Panel, mcap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Open-market insider trades over the last INSIDER_WINDOW days (by filing date), counted
    only from the trading day after each trade's data became available."""
    D, N = len(p.dates), len(p.tickers)
    net = np.zeros((D + 1, N))
    buys = np.zeros((D + 1, N))
    first = np.full(N, D)                      # first row with any available insider data, per column
    tr = p.insider
    if tr is not None and len(tr):
        cols = _cik_cols(p)
        dates = p.dates.values
        start = np.searchsorted(dates, (pd.to_datetime(tr["avail"]) + pd.Timedelta(days=1)).values
                                .astype("datetime64[ns]"), side="left")
        end = np.searchsorted(dates, (pd.to_datetime(tr["filing_date"]) + pd.Timedelta(days=INSIDER_WINDOW))
                              .values.astype("datetime64[ns]"), side="right")
        val = tr["value"].fillna(0).to_numpy(dtype="float64")
        sign = np.where(tr["code"].to_numpy() == "P", 1.0, -1.0)
        is_buy = (tr["code"].to_numpy() == "P").astype(float)
        # one count per purchase filing, not per line item
        first_line = ~tr.duplicated(["accession", "code"]).to_numpy()
        for c, a, e, v, sg, b, fl in zip(tr["cik"].astype(int).values, start, end, val, sign, is_buy, first_line):
            if a >= e or a >= D:
                continue
            for j in cols.get(int(c), ()):
                net[a, j] += sg * v
                net[e, j] -= sg * v
                if b and fl:
                    buys[a, j] += 1
                    buys[e, j] -= 1
                first[j] = min(first[j], a)
    net_c = np.cumsum(net, axis=0)[:D]
    buys_c = np.cumsum(buys, axis=0)[:D]
    # companies never covered by the data set stay missing rather than reading as zero activity
    covered = pd.DataFrame(np.arange(D)[:, None] >= first[None, :], index=p.dates, columns=p.tickers)
    netf = pd.DataFrame(net_c, index=p.dates, columns=p.tickers).where(covered)
    buyf = pd.DataFrame(buys_c, index=p.dates, columns=p.tickers).where(covered)
    return {"ins_net_180": netf / mcap, "ins_buy_filings_180": buyf}


def compute(p: Panel, sink=None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Compute every base feature. With `sink(name, ndarray)`, each feature is handed off as
    soon as it exists and not kept, so peak memory stays near a few panel-sized frames."""
    adj, close, vol = p.adj_close, p.close, p.volume
    keep: dict[str, pd.DataFrame] = {}

    def emit(name: str, df: pd.DataFrame) -> None:
        df = df.replace([np.inf, -np.inf], np.nan)
        if sink is None:
            keep[name] = df.astype("float32")
        else:
            sink(name, df.to_numpy(dtype="float32"))

    r = adj.pct_change(fill_method=None)
    spy = adj["SPY"] if "SPY" in adj else adj.mean(axis=1)
    spy_r = spy.pct_change(fill_method=None)
    rets = {k: _ret(adj, k) for k in (21, 63, 126)}
    for k in (5, 21, 63, 126, 252):
        emit(f"ret_{k}", rets[k] if k in rets else _ret(adj, k))
    v21 = r.rolling(21, min_periods=15).std() * ANN
    v63 = r.rolling(63, min_periods=40).std() * ANN
    emit("vol_21", v21); emit("vol_63", v63); emit("vol_ratio", v21 / v63)
    del v21, v63
    dv = close * vol
    emit("dvol_21", np.log(dv.rolling(21, min_periods=15).mean().where(lambda x: x > 0)))
    del dv
    v = vol.where(vol > 0)
    emit("volu_chg_5_63", np.log(v.rolling(5, min_periods=4).mean() / v.rolling(63, min_periods=40).mean()))
    emit("volu_chg_21_126", np.log(v.rolling(21, min_periods=15).mean() / v.rolling(126, min_periods=80).mean()))
    del v
    for k in (63, 252):
        emit(f"dist_high_{k}", adj / adj.rolling(k, min_periods=int(k * 0.7)).max() - 1)
        emit(f"dist_low_{k}", adj / adj.rolling(k, min_periods=int(k * 0.7)).min() - 1)
    emit("gap_1", p.adj_open / adj.shift(1) - 1)
    emit("range_21", ((p.high - p.low) / close).rolling(21, min_periods=15).mean())
    for k in (63, 126):
        emit(f"rs_spy_{k}", rets[k].sub(_ret(spy, k), axis=0))
    sec = p.listings["sector_etf"]
    for k in (21, 63):
        base = _ret(spy, k)
        cols = {}
        for t, s_ in sec.items():
            cols[t] = (_ret(adj[s_], k) if isinstance(s_, str) and s_ in adj else base)
        sec_ret = pd.DataFrame(cols, index=p.dates)[p.tickers].to_numpy()
        b = base.to_numpy()[:, None]
        sec_ret = pd.DataFrame(np.where(np.isnan(sec_ret), b, sec_ret), index=p.dates, columns=p.tickers)
        emit(f"rs_sector_{k}", rets[k] - sec_ret)
        del sec_ret, cols
    mx = r.rolling(252, min_periods=150).mean()
    my = spy_r.rolling(252, min_periods=150).mean()
    cov = r.mul(spy_r, axis=0).rolling(252, min_periods=150).mean() - mx.mul(my, axis=0)
    var = spy_r.rolling(252, min_periods=150).var(ddof=0)
    beta = cov.div(var, axis=0)
    del mx, cov
    emit("beta_252", beta)
    resid = r - beta.mul(spy_r, axis=0)
    emit("idio_vol_63", resid.rolling(63, min_periods=40).std() * ANN)
    del resid, beta
    emit("skew_63", r.rolling(63, min_periods=40).skew())
    emit("up_frac_21", (r > 0).astype(float).where(r.notna()).rolling(21, min_periods=15).mean())
    emit("max_ret_21", r.rolling(21, min_periods=15).max())
    del r

    fd = _Fundamentals(p)
    for c in ("rev_yoy_q", "rev_yoy_ttm", "eps_yoy_q", "ni_yoy_ttm", "gross_margin", "op_margin",
              "net_margin", "op_margin_chg", "roe", "accruals", "share_chg_yoy"):
        emit(c, fd.get(c))
    mcap = (p.true_close * fd.get("shares")).where(lambda x: x > 0)
    for name, src in (("ey", "net_income_ttm"), ("sy", "revenue_ttm"), ("by", "equity"), ("cfy", "cfo_ttm")):
        emit(name, fd.get(src) / mcap)
    emit("log_mcap", np.log(mcap))
    emit("days_since_filing", fd.since())
    del fd
    for name, df in _earnings_features(p, adj, spy).items():
        emit(name, df)
    for name, df in _insider_features(p, mcap).items():
        emit(name, df)
    del mcap

    elig = eligibility(p)
    m = pd.DataFrame(index=p.dates)
    mac = p.macro.reindex(p.dates.union(p.macro.index)).ffill().reindex(p.dates).shift(1)

    def col(sid):
        return mac[sid] if sid in mac else pd.Series(np.nan, index=p.dates)
    m["vix"] = col("VIXCLS")
    m["vix_z_252"] = (m["vix"] - m["vix"].rolling(252, min_periods=120).mean()) / m["vix"].rolling(252, min_periods=120).std()
    m["yc_10y2y"] = col("T10Y2Y")
    m["hy_spread"] = col("BAMLH0A0HYM2")
    m["hy_chg_63"] = m["hy_spread"] - m["hy_spread"].shift(63)
    m["dgs10_chg_63"] = col("DGS10") - col("DGS10").shift(63)
    m["tbill"] = col("DTB3")
    for k in (21, 63):
        rk = rets[k].where(elig)
        m[f"breadth_{k}"] = (rk > 0).sum(axis=1) / rk.notna().sum(axis=1).replace(0, np.nan)
    for k in (21, 63, 252):
        m[f"spy_ret_{k}"] = _ret(spy, k)
    m["spy_vol_21"] = spy_r.rolling(21, min_periods=15).std() * ANN
    m["spy_dist_high_252"] = spy / spy.rolling(252, min_periods=150).max() - 1
    m = m[list(MKT)].astype("float64")
    if sink is None:
        keep = {k: keep[k] for k in XS}
    return keep, m, elig


def ranks(x: pd.DataFrame, elig: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank among eligible tickers, in (0, 1]."""
    return x.where(elig).rank(axis=1, pct=True)
