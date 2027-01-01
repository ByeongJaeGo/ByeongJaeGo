#!/usr/bin/env python3
"""Download the inputs used by build_up10_features.py into /tmp/krx.

python3 backtest/fetch_up10_data.py prices   # universe, Yahoo KRX prices, indices
python3 backtest/fetch_up10_data.py extra    # Daum size/flows/disclosures and Naver themes for hit stocks
"""

from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd
import requests
import yfinance as yf

CACHE = Path("/tmp/krx")
HEAD = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.daum.net/"}
END = "2026-12-26"


def get(url):
    for a in range(4):
        try:
            r = requests.get(url, headers=HEAD, timeout=40)
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1 + 2 * a)
    return None


def members(kind, no):
    out, page = [], 1
    while True:
        js = get(f"https://m.stock.naver.com/api/stocks/{kind}/{no}?page={page}&pageSize=100")
        s = (js or {}).get("stocks") or []
        out += s
        if not s or len(out) >= (js.get("totalCount") or 0):
            return out
        page += 1


def groups(kind):
    out, page = [], 1
    while True:
        js = get(f"https://m.stock.naver.com/api/stocks/{kind}?page={page}&pageSize=100")
        out += js["groups"]
        if len(out) >= js["totalCount"]:
            return out
        page += 1


def prices():
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    (CACHE / "y").mkdir(parents=True, exist_ok=True)
    gs = groups("industry")
    with ThreadPoolExecutor(8) as ex:
        lists = list(ex.map(lambda g: members("industry", g["no"]), gs))
    rows = [dict(industry_no=g["no"], industry=g["name"], code=s["itemCode"], name=s["stockName"],
                 endType=s["stockEndType"], sosok=int(s["sosok"])) for g, l in zip(gs, lists) for s in l]
    u = pd.DataFrame(rows).drop_duplicates("code")
    u = u[(u.endType == "stock") & ~u.name.str.contains("스팩") & u.code.str.endswith("0") & u.sosok.isin([0, 1])].copy()
    u["tk"] = u.code + u.sosok.map({0: ".KS", 1: ".KQ"})
    u.to_csv(CACHE / "universe.csv", index=False)
    tks = u.tk.tolist()
    for i in range(0, len(tks), 100):
        b = tks[i:i + 100]
        d = yf.download(b, start="2016-01-01", end=END, auto_adjust=True, progress=False, group_by="ticker")
        for t in b:
            if t in d.columns.get_level_values(0):
                x = d[t][["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
                if len(x):
                    x.to_parquet(CACHE / "y" / f"{t[:6]}.parquet")
    for t in ("^GSPC", "^IXIC", "^SOX", "^VIX", "KRW=X", "^TNX", "CL=F", "GC=F"):
        d = yf.download(t, start="2016-01-01", end=END, auto_adjust=True, progress=False)
        d.columns = d.columns.get_level_values(0)
        d.to_parquet(CACHE / f"m_{t.strip('^').replace('=', '')}.parquet")
    for t in ("KS11", "KQ11"):
        fdr.DataReader(t, "2016-01-01", "2026-12-24").to_parquet(CACHE / f"f_{t}.parquet")
    fdr.StockListing("KRX-DESC").to_csv(CACHE / "desc.csv", index=False)


def daum(c):
    q = get(f"https://finance.daum.net/api/quote/A{c}/days?symbolCode=A{c}&page=1&perPage=3000&pagination=true")
    if q and q.get("data"):
        x = pd.DataFrame(q["data"])[["date", "tradePrice", "prevClosingPrice", "accTradePrice", "accTradeVolume", "listedSharesCount"]]
        x.index = pd.to_datetime(x.pop("date"))
        x.sort_index().to_parquet(CACHE / "d" / f"{c}.parquet")
    i = get(f"https://finance.daum.net/api/investor/days?page=1&perPage=3000&symbolCode=A{c}&pagination=true")
    if i and i.get("data"):
        x = pd.DataFrame(i["data"])[["date", "foreignOwnSharesRate", "foreignStraightPurchaseVolume",
                                     "institutionStraightPurchaseVolume", "accTradeVolume"]]
        x.index = pd.to_datetime(x.pop("date"))
        x.astype(float).sort_index().to_parquet(CACHE / "i" / f"{c}.parquet")
    d = get(f"https://finance.daum.net/api/disclosures?symbolCode=A{c}&page=1&perPage=2000&pagination=true")
    return [(c, x["createdAt"], x["title"]) for x in (d or {}).get("data") or []]


def extra():
    (CACHE / "d").mkdir(exist_ok=True)
    (CACHE / "i").mkdir(exist_ok=True)
    codes = pd.read_pickle(CACHE / "hits_base.pkl")["코드"].unique()
    with ThreadPoolExecutor(12) as ex:
        rows = [r for l in ex.map(daum, codes) for r in l]
    pd.DataFrame(rows, columns=["code", "time", "title"]).to_parquet(CACHE / "disc.parquet")
    gs = groups("theme")
    with ThreadPoolExecutor(8) as ex:
        lists = list(ex.map(lambda g: members("theme", g["no"]), gs))
    pd.DataFrame([(g["name"], s["itemCode"]) for g, l in zip(gs, lists) for s in l], columns=["theme", "code"]).to_csv(
        CACHE / "themes.csv", index=False)


if __name__ == "__main__":
    {"prices": prices, "extra": extra}[sys.argv[1]]()
