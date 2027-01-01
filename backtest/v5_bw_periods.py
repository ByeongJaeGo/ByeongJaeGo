#!/usr/bin/env python3
"""BandWidth for periods 3..10 on the signal week of v5 hits with next-week close >= +5%."""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.indicators import bollinger_bands  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
PERIODS = range(3, 11)


def bw(close: pd.Series, n: int) -> float:
    b = bollinger_bands(close.tail(n), n, 2.0).iloc[-1]
    return round(float((b.bb_upper - b.bb_lower) / b.bb_middle * 100), 2)


def main():
    V = pd.read_csv(RES / "v5_no_mpbup_open_close_hits_2020.csv")
    V = V[V["종가수익pct"] >= 5].sort_values("충족주", kind="stable")
    U = pd.read_csv(RES / "universe_kospi100_kosdaq100_mcap.csv", dtype={"code": str})
    ymap = dict(zip(U.name, U.yahoo))
    tks = sorted({ymap[n] for n in V["종목"]})
    raw = yf.download(tks, start="2018-01-01", end="2026-12-03", auto_adjust=True, progress=False, group_by="ticker")
    rows = []
    for _, r in V.iterrows():
        c = raw[ymap[r["종목"]]]["Close"].dropna()
        c.index = pd.to_datetime(c.index).tz_localize(None)
        c = c[c.index <= pd.Timestamp(r["충족주"])]
        series = {"일": c, "주": c.resample("W-FRI").last().dropna(), "월": c.resample("ME").last().dropna()}
        row = {"구분": "10%이상" if r["종가수익pct"] >= 10 else "5~10%", "시장": r["시장"], "종목": r["종목"],
               "충족주": r["충족주"], "종가수익pct": r["종가수익pct"]}
        for tf, s in series.items():
            for n in PERIODS:
                row[f"{tf}_bw{n}"] = bw(s, n)
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "v5_bw3_to_10.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
