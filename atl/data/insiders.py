"""Insider open-market trades from the SEC's Insider Transactions Data Sets (free).

The SEC publishes Forms 3/4/5 as structured quarterly zips. Only open-market purchases (P)
and sales (S) of non-derivative securities on Form 4 are kept.

Point-in-time rule: a trade is usable only once its quarterly data set could have been
downloaded. Live, that is the date this system first saw the quarter's file; for quarters
loaded in the historical backfill, it is quarter end + `publish_lag_days` (config). The same
rule applies in backtests and live, so research never sees insider data earlier than the
live system would.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import config, paths
from .http import sec_user_agent

# The SEC moved newer files to a second path in 2026; try both.
URLS = ("https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip",
        "https://www.sec.gov/files/datastandardsinnovation/data/insider-transactions-data-sets/{y}q{q}_form345.zip")
COLS = ["cik", "owner_cik", "accession", "filing_date", "trans_date", "code", "shares", "price", "value",
        "quarter", "avail"]


def _dir() -> Path:
    d = paths().data / "insiders"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _quarters(start_year: int, today: pd.Timestamp) -> list[tuple[int, int]]:
    out, y, q = [], start_year, 1
    while pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0) < today:
        out.append((y, q))
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def _dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    miss = d.isna() & s.notna()
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], errors="coerce")
    return d


def parse_quarter(raw: bytes, quarter: str, avail_floor: pd.Timestamp) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = {Path(n).name.upper(): n for n in z.namelist()}

        def read(t: str, cols: list[str]) -> pd.DataFrame:
            return pd.read_csv(z.open(names[t]), sep="\t", dtype=str, usecols=lambda c: c in cols,
                               on_bad_lines="skip", low_memory=False)
        sub = read("SUBMISSION.TSV", ["ACCESSION_NUMBER", "FILING_DATE", "ISSUERCIK", "DOCUMENT_TYPE"])
        tr = read("NONDERIV_TRANS.TSV", ["ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE", "TRANS_SHARES",
                                          "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"])
        own = read("REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK"])
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    own = own.drop_duplicates("ACCESSION_NUMBER")
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    out = pd.DataFrame({
        "cik": pd.to_numeric(df["ISSUERCIK"], errors="coerce"),
        "owner_cik": pd.to_numeric(df["RPTOWNERCIK"], errors="coerce"),
        "accession": df["ACCESSION_NUMBER"],
        "filing_date": _dates(df["FILING_DATE"]),
        "trans_date": _dates(df["TRANS_DATE"]),
        "code": df["TRANS_CODE"],
        "shares": pd.to_numeric(df["TRANS_SHARES"], errors="coerce"),
        "price": pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce"),
    })
    out = out.dropna(subset=["cik", "filing_date", "shares"])
    out["value"] = (out["shares"] * out["price"].fillna(0)).where(out["price"].fillna(0) > 0, np.nan)
    out["quarter"] = quarter
    out["avail"] = out["filing_date"].where(out["filing_date"] > avail_floor, avail_floor)
    out["cik"] = out["cik"].astype("int64")
    return out[COLS]


def update(log=print, today: pd.Timestamp | None = None) -> dict:
    """Fetch every quarter not yet stored. Quarters seen for the first time after system
    init become available on the day they were fetched; older ones at quarter end + lag."""
    import requests

    cfg = config()
    lag = int(cfg["data"].get("insider_publish_lag_days", 45))
    init = pd.Timestamp(cfg["holdout"]["init_date"])
    today = pd.Timestamp(today or pd.Timestamp.utcnow().tz_localize(None).normalize())
    path = _dir() / "trades.parquet"
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=COLS)
    have = set(old["quarter"].unique()) if len(old) else set()
    start = pd.Timestamp(cfg["data"]["start"]).year
    parts, fetched, missing = [old], [], []
    for y, q in _quarters(start, today):
        key = f"{y}q{q}"
        if key in have:
            continue
        for url in URLS:
            r = requests.get(url.format(y=y, q=q), headers={"User-Agent": sec_user_agent()}, timeout=300)
            if r.status_code != 404:
                break
        if r.status_code == 404:
            missing.append(key)
            continue
        if r.status_code != 200:
            raise RuntimeError(f"insider data set {key}: HTTP {r.status_code}: {r.text[:200]!r}")
        qend = pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
        floor = qend + pd.Timedelta(days=lag) if today < init or qend + pd.Timedelta(days=lag) < init else today
        floor = max(floor, qend + pd.Timedelta(days=1))
        parts.append(parse_quarter(r.content, key, floor))
        fetched.append(key)
        log(f"insiders: {key} ({len(parts[-1])} open-market trades, available from {floor.date()})")
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS)
    df.to_parquet(path, index=False)
    return {"trades": len(df), "quarters": int(df["quarter"].nunique()) if len(df) else 0,
            "fetched": fetched, "not_yet_published": missing}


def save(df: pd.DataFrame) -> None:
    df.to_parquet(_dir() / "trades.parquet", index=False)


def load() -> pd.DataFrame:
    p = paths().data / "insiders" / "trades.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=COLS)
