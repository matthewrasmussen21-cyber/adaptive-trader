"""Earnings and insider inputs: correct values, point-in-time, parsing of the SEC formats."""
import io
import json
import zipfile

import numpy as np
import pandas as pd

from atl.data import events, insiders


def test_new_features_have_data(market):
    fs = market["fs"]
    el = np.asarray(fs.elig)
    for f in ("earn_react_3d", "earn_drift", "days_since_earn", "ins_net_180", "ins_buy_filings_180"):
        x = np.asarray(fs.x(f))
        cov = (np.isfinite(x) & el).sum() / el.sum()
        assert cov > 0.3, (f, cov)


def test_earnings_reaction_matches_prices(market):
    fs = market["fs"]
    ev = market["raw"]["earnings"]
    e = ev[ev["cik"] == 1004].iloc[20]
    k = fs.ticker_index("S004")
    d = int(np.searchsorted(fs.dates, e["filing_date"], side="left"))
    adj = np.asarray(fs.adj_close, dtype="float64")
    spy = adj[:, fs.ticker_index("SPY")]
    want = (adj[d + 1, k] / adj[d - 1, k] - 1) - (spy[d + 1] / spy[d - 1] - 1)
    x = np.asarray(fs.x("earn_react_3d"))[:, k]
    assert np.isnan(x[d]) or abs(x[d] - want) > 1e-6          # not visible before the reaction is complete
    assert abs(x[d + 1] - want) < 1e-5
    assert np.asarray(fs.x("days_since_earn"))[d + 1, k] == 0


def test_parse_submissions_finds_item_202(tmp_path):
    zp = tmp_path / "s.zip"
    main = {"cik": "320193", "filings": {"recent": {
        "form": ["8-K", "8-K", "10-Q", "4"], "items": ["2.02,9.01", "5.02", "", ""],
        "filingDate": ["2026-10-30", "2026-09-01", "2026-11-01", "2026-11-02"],
        "acceptanceDateTime": ["2026-10-30T16:31:00.000Z"] * 4}}}
    older = {"form": ["8-K"], "items": ["2.02"], "filingDate": ["2019-01-29"], "acceptanceDateTime": [None]}
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("CIK0000320193.json", json.dumps(main))
        z.writestr("CIK0000320193-submissions-001.json", json.dumps(older))
        z.writestr("CIK0000000001.json", json.dumps(main))
    df = events.parse_submissions(zp, {320193})
    assert list(df["filing_date"].dt.strftime("%Y-%m-%d")) == ["2019-01-29", "2026-10-30"]


def test_parse_insider_quarter():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tFILING_DATE\tISSUERCIK\tDOCUMENT_TYPE\n"
                                     "a1\t15-MAY-2025\t320193\t4\na2\t16-MAY-2025\t320193\t3\n")
        z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\t"
                                         "TRANS_PRICEPERSHARE\tTRANS_ACQUIRED_DISP_CD\n"
                                         "a1\t13-MAY-2025\tP\t1000\t20.5\tA\na1\t13-MAY-2025\tM\t5\t1\tA\n"
                                         "a2\t14-MAY-2025\tS\t10\t20\tD\n")
        z.writestr("REPORTINGOWNER.tsv", "ACCESSION_NUMBER\tRPTOWNERCIK\na1\t99\n")
    df = insiders.parse_quarter(buf.getvalue(), "2025q2", pd.Timestamp("2025-08-14"))
    assert len(df) == 1
    r = df.iloc[0]
    assert r["code"] == "P" and r["value"] == 20500 and r["owner_cik"] == 99
    assert r["avail"] == pd.Timestamp("2025-08-14") and r["filing_date"] == pd.Timestamp("2025-05-15")
