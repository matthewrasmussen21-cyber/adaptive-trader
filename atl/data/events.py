"""Earnings announcement dates from SEC filings (free).

Source: the SEC's nightly bulk submissions archive (every company's filing history in one
zip). An earnings release is an 8-K whose items include 2.02 ("Results of Operations and
Financial Condition"). The filing date is when the information became public, so features
built from it are point-in-time.

Stored: data/events/earnings.parquet with cik, filing_date, accepted (timestamp).
The multi-GB zip itself is deleted after parsing and never stored.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

from ..config import paths
from .http import sec_user_agent

BULK = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"


def _dir() -> Path:
    d = paths().data / "events"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _download(url: str, dest: Path, log=print) -> None:
    import requests

    with requests.get(url, headers={"User-Agent": sec_user_agent(), "Accept-Encoding": "gzip, deflate"},
                      stream=True, timeout=600) as r:
        if r.status_code != 200:
            raise RuntimeError(f"GET {url} -> HTTP {r.status_code}: {r.text[:200]!r}")
        n = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
                n += len(chunk)
    log(f"events: downloaded {n / 1e9:.2f} GB")


def _rows_from(block: dict, cik: int) -> list[tuple]:
    forms = block.get("form") or []
    items = block.get("items") or [""] * len(forms)
    dates = block.get("filingDate") or []
    acc = block.get("acceptanceDateTime") or [None] * len(forms)
    out = []
    for f, it, d, a in zip(forms, items, dates, acc):
        if f == "8-K" and it and "2.02" in str(it).split(","):
            out.append((cik, d, a))
    return out


def parse_submissions(zip_path: Path, ciks: set[int]) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for name in names:
            stem = Path(name).stem                      # CIK0000320193 or CIK0000320193-submissions-001
            if not stem.startswith("CIK"):
                continue
            try:
                cik = int(stem[3:13])
            except ValueError:
                continue
            if cik not in ciks:
                continue
            js = json.loads(z.read(name))
            block = js.get("filings", {}).get("recent", js) if "filings" in js else js
            rows += _rows_from(block, cik)
    df = pd.DataFrame(rows, columns=["cik", "filing_date", "accepted"])
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["accepted"] = pd.to_datetime(df["accepted"], errors="coerce", utc=True).dt.tz_localize(None)
    return df.dropna(subset=["filing_date"]).drop_duplicates(["cik", "filing_date"]).sort_values(
        ["cik", "filing_date"]).reset_index(drop=True)


def update(ciks: list[int], log=print) -> dict:
    zp = _dir() / "submissions.zip"
    try:
        _download(BULK, zp, log=log)
        df = parse_submissions(zp, set(int(c) for c in ciks))
    finally:
        if zp.exists():
            zp.unlink()
    df.to_parquet(_dir() / "earnings.parquet", index=False)
    return {"events": len(df), "companies": int(df["cik"].nunique()) if len(df) else 0,
            "first": str(df["filing_date"].min().date()) if len(df) else None,
            "last": str(df["filing_date"].max().date()) if len(df) else None}


def save(df: pd.DataFrame) -> None:
    df.to_parquet(_dir() / "earnings.parquet", index=False)


def load() -> pd.DataFrame:
    p = paths().data / "events" / "earnings.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame(
        {"cik": pd.Series(dtype=int), "filing_date": pd.Series(dtype="datetime64[ns]"),
         "accepted": pd.Series(dtype="datetime64[ns]")})
