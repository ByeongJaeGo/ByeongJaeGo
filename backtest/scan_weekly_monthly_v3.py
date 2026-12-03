"""Weekly+monthly condition scan (v3).

Weekly: MFI(6)<=45, MFI(10) rising, %b in [0.15,0.30] and rising,
        BandWidth(20,2)=(upper-lower)/middle, its 3-week mean BW(3) <= 0.20.
Monthly (last closed month before signal week): %b<=0.45 and rising
        vs prior month, MFI(6)<=40.
Entry: signal-week Friday close. Outcomes: next week close/high, week+2 close.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.indicators import bollinger_bands, money_flow_index  # noqa: E402

BW3_MAX = 0.20
MONTHLY_PB_MAX = 0.45
MONTHLY_MFI6_MAX = 40.0
WEEKLY_PB_LO, WEEKLY_PB_HI = 0.15, 0.30
WEEKLY_MFI6_MAX = 45.0


def prepare(raw: pd.DataFrame):
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(how="all")

    weekly = df.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(how="any")
    monthly = df.resample("ME").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(how="any")

    wb = bollinger_bands(weekly["Close"], 20, 2.0)
    weekly = weekly.copy()
    weekly["pb"] = wb["percent_b"]
    weekly["pb_up"] = weekly["pb"] > weekly["pb"].shift(1)
    weekly["bw"] = (wb["bb_upper"] - wb["bb_lower"]) / wb["bb_middle"]
    weekly["bw3"] = weekly["bw"].rolling(3).mean()
    weekly["mfi6"] = money_flow_index(weekly["High"], weekly["Low"], weekly["Close"], weekly["Volume"], 6)
    weekly["mfi10"] = money_flow_index(weekly["High"], weekly["Low"], weekly["Close"], weekly["Volume"], 10)
    weekly["mfi10_up"] = weekly["mfi10"] > weekly["mfi10"].shift(1)

    mb = bollinger_bands(monthly["Close"], 20, 2.0)
    monthly = monthly.copy()
    monthly["pb"] = mb["percent_b"]
    monthly["pb_up"] = monthly["pb"] > monthly["pb"].shift(1)
    monthly["mfi6"] = money_flow_index(monthly["High"], monthly["Low"], monthly["Close"], monthly["Volume"], 6)

    prev_month_end = weekly.index.to_period("M").to_timestamp() - pd.offsets.MonthEnd(1)
    m_pb, m_pb_up, m_mfi6 = [], [], []
    for pme in prev_month_end:
        sub = monthly[monthly.index <= pme]
        if len(sub) == 0:
            m_pb.append(np.nan); m_pb_up.append(False); m_mfi6.append(np.nan)
        else:
            last = sub.iloc[-1]
            m_pb.append(float(last["pb"])); m_pb_up.append(bool(last["pb_up"])); m_mfi6.append(float(last["mfi6"]))
    weekly["m_pb"] = m_pb
    weekly["m_pb_up"] = m_pb_up
    weekly["m_mfi6"] = m_mfi6
    return weekly, df


def scan(name: str, yahoo: str, market: str, start="2020-01-01", end="2026-12-02", use_bw3: bool = True, use_m_pb_up: bool = True):
    raw = yf.download(yahoo, start="2015-01-01", end=end, progress=False, auto_adjust=True, threads=False)
    if raw is None or raw.empty:
        return [], f"{name}: no data"
    weekly, daily = prepare(raw)
    w = weekly[(weekly.index >= pd.Timestamp(start)) & (weekly.index <= pd.Timestamp(end))]
    cond = (
        (w["mfi6"] <= WEEKLY_MFI6_MAX)
        & w["mfi10_up"]
        & (w["pb"] >= WEEKLY_PB_LO) & (w["pb"] <= WEEKLY_PB_HI)
        & w["pb_up"]
        & (w["m_pb"] <= MONTHLY_PB_MAX)
        & (w["m_mfi6"] <= MONTHLY_MFI6_MAX)
    )
    if use_m_pb_up:
        cond = cond & w["m_pb_up"]
    if use_bw3:
        cond = cond & (w["bw3"] <= BW3_MAX)
    rows = []
    for wdate, wr in w[cond].iterrows():
        loc = weekly.index.get_loc(wdate)
        if loc + 1 >= len(weekly):
            continue
        w1 = weekly.index[loc + 1]
        if w1 >= pd.Timestamp("2026-12-04"):
            continue
        r1 = weekly.iloc[loc + 1]
        cur = float(wr["Close"])
        d1 = daily[(daily.index > wdate) & (daily.index <= w1)]
        if len(d1) == 0:
            continue
        hi_idx = int(d1["High"].values.argmax())
        row = dict(
            시장=market, 종목=name, 충족주=str(wdate.date()), 당주종가=round(cur, 0),
            주_mfi6=round(float(wr["mfi6"]), 1), 주_mfi10=round(float(wr["mfi10"]), 1),
            주_pb=round(float(wr["pb"]), 3), 주_bw3=round(float(wr["bw3"]), 3),
            월_pb=round(float(wr["m_pb"]), 3), 월_pb_up=bool(wr["m_pb_up"]), 월_mfi6=round(float(wr["m_mfi6"]), 1),
            다음주=str(w1.date()), 다음주종가=round(float(r1["Close"]), 0), 다음주고가=round(float(r1["High"]), 0),
            다음주시가=round(float(d1["Open"].iloc[0]), 0),
            시가수익pct=round((float(d1["Open"].iloc[0]) / cur - 1) * 100, 2),
            종가수익pct=round((float(r1["Close"]) / cur - 1) * 100, 2),
            고점수익pct=round((float(r1["High"]) / cur - 1) * 100, 2),
            종가상승=bool(float(r1["Close"]) > cur),
            고점순번=hi_idx + 1,
            고점요일=["월", "화", "수", "목", "금"][d1.index[hi_idx].weekday()],
        )
        if loc + 2 < len(weekly):
            r2 = weekly.iloc[loc + 2]
            row["다다음주종가pct"] = round((float(r2["Close"]) / cur - 1) * 100, 2)
        rows.append(row)
    return rows, None


if __name__ == "__main__":
    out = []
    focus = [("앱클론", "174900.KQ", "KOSDAQ"), ("LG디스플레이", "034220.KS", "KOSPI")]
    for n, tk, mk in focus:
        r, err = scan(n, tk, mk)
        out.extend(r)
        if err:
            print(err)
    fdf = pd.DataFrame(out)
    fdf.to_csv("backtest/results/v3_focus_hits_2020.csv", index=False, encoding="utf-8-sig")
    print("=== 앱클론+LGD v3 ===", len(fdf))
    if len(fdf):
        print(fdf[["종목", "충족주", "당주종가", "주_pb", "주_mfi6", "주_bw3", "월_pb", "월_pb_up", "월_mfi6", "다음주종가", "종가수익pct", "고점수익pct", "고점요일", "다다음주종가pct"]].to_string(index=False))
        print(f"종가↑ {fdf.종가상승.mean()*100:.0f}% 평균종가 {fdf.종가수익pct.mean():+.2f}% 평균고점 {fdf.고점수익pct.mean():+.2f}%")

    uni = pd.read_csv("backtest/results/universe_kospi100_kosdaq100_mcap.csv", dtype={"code": str})
    top_rows, errors = [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(scan, r["name"], r["yahoo"], r["market"]): r["name"]
            for _, r in uni.iterrows()
        }
        for fut in as_completed(futs):
            try:
                rows, err = fut.result()
                top_rows.extend(rows)
                if err:
                    errors.append(err)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{futs[fut]}: {exc}")
    tdf = pd.DataFrame(top_rows)
    tdf.to_csv("backtest/results/v3_top100_hits_2020.csv", index=False, encoding="utf-8-sig")
    print(f"=== top100 v3 === hits={len(tdf)} tickers={tdf['종목'].nunique() if len(tdf) else 0} errors={len(errors)}")
    if len(tdf):
        print(f"종가↑ {tdf.종가상승.mean()*100:.1f}% 고점평균 {tdf.고점수익pct.mean():+.2f}% 종가평균 {tdf.종가수익pct.mean():+.2f}%")
        print(f"다다음주종가 평균 {tdf.다다음주종가pct.mean():+.2f}%  (n={tdf.다다음주종가pct.notna().sum()})")
        print(tdf.groupby("시장")[["종가상승", "종가수익pct", "고점수익pct"]].agg({"종가상승": "mean", "종가수익pct": "mean", "고점수익pct": "mean"}).round(3).to_string())
    if errors:
        print("errors sample:", errors[:5])
