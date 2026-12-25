#!/usr/bin/env python3
"""December 2026 +10% next-week scan vs user's swing conditions, with industry %b/MFI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.indicators import bollinger_bands, money_flow_index  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OHLCV_DIR = Path("/tmp/ohlcv_kr")
MAP_PATH = Path("/tmp/naver_industry_map.csv")
OUT_DIR = ROOT / "backtest" / "results"

# User rules (as of last confirmation)
DAILY_BW3_MAX = 10.0
WEEKLY_MFI6_MAX = 45.0
WEEKLY_MFI10_MAX = 50.0
WEEKLY_PB_LO, WEEKLY_PB_HI = 0.15, 0.30
WEEKLY_BW3_MAX = 15.0
MONTHLY_PB_MAX = 0.45
MONTHLY_MFI6_MAX = 40.0

# Next week of these signal Fridays falls in / around Dec 2026
SIGNAL_WEEKS = [
    pd.Timestamp("2026-11-27"),  # next week 12/04
    pd.Timestamp("2026-12-04"),  # next week 12/11
    pd.Timestamp("2026-12-11"),  # next week 12/18
    pd.Timestamp("2026-12-18"),  # next week 12/25 — last session 12/24
]
COMPLETE_NEXT = {
    pd.Timestamp("2026-11-27"): True,
    pd.Timestamp("2026-12-04"): True,
    pd.Timestamp("2026-12-11"): True,
    pd.Timestamp("2026-12-18"): False,  # Fri 12/25 holiday, week through 12/24
}


def bw3_pct(close: pd.Series) -> pd.Series:
    bb = bollinger_bands(close, 3, 2.0)
    mid = bb["bb_middle"]
    width = bb["bb_upper"] - bb["bb_lower"]
    return pd.Series(np.where(mid == 0, np.nan, width / mid * 100.0), index=close.index)


def load_daily(code: str) -> pd.DataFrame | None:
    path = OHLCV_DIR / f"{code}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    need = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in need):
        return None
    df = df[need].dropna(how="any").sort_index()
    df = df[df["Volume"] >= 0]
    if len(df) < 80:
        return None
    return df


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = (
        df.resample(rule)
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna(how="any")
    )
    return out


def add_tf_features(bars: pd.DataFrame) -> pd.DataFrame:
    out = bars.copy()
    bb = bollinger_bands(out["Close"], 20, 2.0)
    out["pb"] = bb["percent_b"]
    out["pb_up"] = out["pb"] > out["pb"].shift(1)
    out["pb_delta"] = out["pb"] - out["pb"].shift(1)
    out["bw20"] = np.where(
        bb["bb_middle"] == 0,
        np.nan,
        (bb["bb_upper"] - bb["bb_lower"]) / bb["bb_middle"] * 100.0,
    )
    out["bw3"] = bw3_pct(out["Close"])
    out["mfi6"] = money_flow_index(out["High"], out["Low"], out["Close"], out["Volume"], 6)
    out["mfi10"] = money_flow_index(out["High"], out["Low"], out["Close"], out["Volume"], 10)
    out["mfi6_up"] = out["mfi6"] > out["mfi6"].shift(1)
    out["mfi10_up"] = out["mfi10"] > out["mfi10"].shift(1)
    out["mfi6_delta"] = out["mfi6"] - out["mfi6"].shift(1)
    out["mfi10_delta"] = out["mfi10"] - out["mfi10"].shift(1)
    out["ret"] = out["Close"].pct_change() * 100.0
    return out


def last_closed_month_row(monthly: pd.DataFrame, week_end: pd.Timestamp) -> pd.Series | None:
    # Prior confirmed month: month-end strictly before the signal week's month start
    # Signal on Friday; use last month whose end < first day of signal month.
    month_start = week_end.to_period("M").to_timestamp()
    sub = monthly[monthly.index < month_start]
    if sub.empty:
        return None
    return sub.iloc[-1]


def condition_flags(daily_row, weekly_row, month_row) -> dict:
    flags = {
        "일_bw3_ok": bool(pd.notna(daily_row["bw3"]) and daily_row["bw3"] <= DAILY_BW3_MAX),
        "주_mfi6_ok": bool(pd.notna(weekly_row["mfi6"]) and weekly_row["mfi6"] <= WEEKLY_MFI6_MAX),
        "주_mfi10_ok": bool(
            pd.notna(weekly_row["mfi10"])
            and weekly_row["mfi10"] < WEEKLY_MFI10_MAX
            and bool(weekly_row["mfi10_up"])
        ),
        "주_pb_ok": bool(
            pd.notna(weekly_row["pb"])
            and WEEKLY_PB_LO <= weekly_row["pb"] <= WEEKLY_PB_HI
            and bool(weekly_row["pb_up"])
        ),
        "주_bw3_ok": bool(pd.notna(weekly_row["bw3"]) and weekly_row["bw3"] <= WEEKLY_BW3_MAX),
        "월_pb_ok": bool(
            month_row is not None
            and pd.notna(month_row["pb"])
            and month_row["pb"] <= MONTHLY_PB_MAX
            and bool(month_row["pb_up"])
        ),
        "월_mfi6_ok": bool(
            month_row is not None
            and pd.notna(month_row["mfi6"])
            and month_row["mfi6"] <= MONTHLY_MFI6_MAX
        ),
    }
    flags["조건충족"] = all(flags.values())
    flags["미충족수"] = int(sum(1 for k, v in flags.items() if k.endswith("_ok") and not v))
    return flags


def build_industry_index(members: dict[str, list[str]], daily_map: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Equal-weight synthetic OHLCV per Naver industry. Needs >=5 names."""
    indices = {}
    for industry, codes in members.items():
        frames = []
        for c in codes:
            df = daily_map.get(c)
            if df is None:
                continue
            frames.append(df[["Open", "High", "Low", "Close", "Volume"]].add_prefix(c + "_"))
        if len(frames) < 5:
            continue
        wide = pd.concat(frames, axis=1).sort_index()
        closes = wide.filter(like="_Close")
        opens = wide.filter(like="_Open")
        highs = wide.filter(like="_High")
        lows = wide.filter(like="_Low")
        vols = wide.filter(like="_Volume")
        prev = closes.shift(1)
        # skip days with too few names
        n_ok = closes.notna().sum(axis=1)
        ret = (closes / prev - 1.0).mean(axis=1, skipna=True)
        # synthetic OHLC from cross-section averages of ratios vs prior close
        high_r = (highs.to_numpy() / prev.to_numpy())
        low_r = (lows.to_numpy() / prev.to_numpy())
        open_r = (opens.to_numpy() / prev.to_numpy())
        high_m = np.nanmean(high_r, axis=1)
        low_m = np.nanmean(low_r, axis=1)
        open_m = np.nanmean(open_r, axis=1)
        idx_close = (1.0 + ret.fillna(0.0)).cumprod() * 100.0
        idx_close[n_ok < 5] = np.nan
        idx_close = idx_close.ffill()
        prev_idx = idx_close.shift(1)
        out = pd.DataFrame(
            {
                "Open": prev_idx * open_m,
                "High": prev_idx * high_m,
                "Low": prev_idx * low_m,
                "Close": idx_close,
                "Volume": vols.sum(axis=1, skipna=True),
                "n": n_ok,
            },
            index=wide.index,
        )
        out = out.dropna(subset=["Close", "High", "Low", "Open"])
        out = out[out["n"] >= 5]
        if len(out) >= 80:
            indices[industry] = out
    return indices


def market_index_from_members(daily_map: dict[str, pd.DataFrame], codes: list[str], min_n: int = 50) -> pd.DataFrame | None:
    members = {"_mkt": codes}
    built = build_industry_index(members, daily_map)
    # reuse builder with min 5; market needs more names — rebuild check
    if "_mkt" not in built:
        return None
    df = built["_mkt"]
    return df[df["n"] >= min_n]


def nearest_row(feat: pd.DataFrame, ts: pd.Timestamp) -> pd.Series | None:
    if feat is None or feat.empty:
        return None
    if ts in feat.index:
        return feat.loc[ts]
    sub = feat[feat.index <= ts]
    if sub.empty:
        return None
    # only accept if within 4 calendar days (same week)
    if (ts - sub.index[-1]).days > 4:
        return None
    return sub.iloc[-1]


def daily_asof(daily_feat: pd.DataFrame, week_end: pd.Timestamp) -> pd.Series | None:
    sub = daily_feat[daily_feat.index <= week_end]
    if sub.empty:
        return None
    return sub.iloc[-1]


def outcome_group(close_pct: float) -> str:
    if pd.isna(close_pct):
        return "미완"
    if close_pct >= 10:
        return "종가+10%이상"
    if close_pct >= 3:
        return "조금상승(3~10%)"
    if close_pct > 0:
        return "소폭상승(0~3%)"
    return "하락/보합"


def main() -> None:
    mp = pd.read_csv(MAP_PATH, dtype={"code": str})
    mp["code"] = mp["code"].str.zfill(6)
    stocks = mp[mp["endType"] == "stock"].copy()
    stocks = stocks[~stocks["name"].astype(str).str.contains("스팩", regex=True)]
    code_to_name = dict(zip(stocks["code"], stocks["name"]))
    code_to_ind = dict(zip(stocks["code"], stocks["industry"]))
    code_to_ind_no = dict(zip(stocks["code"], stocks["industry_no"]))
    members: dict[str, list[str]] = {}
    for ind, g in stocks.groupby("industry"):
        members[str(ind)] = sorted(g["code"].unique())

    daily_map: dict[str, pd.DataFrame] = {}
    for code in stocks["code"].unique():
        df = load_daily(code)
        if df is not None:
            daily_map[code] = df
    print(f"loaded daily {len(daily_map)} / {stocks['code'].nunique()}")

    print("building industry indices...")
    ind_idx = build_industry_index(members, daily_map)
    print(f"industry indices {len(ind_idx)}")

    # market proxies
    kospi_codes = [c for c in daily_map if c in set(mp.loc[mp["sosok"] == 0, "code"])]
    kosdaq_codes = [c for c in daily_map if c in set(mp.loc[mp["sosok"] == 1, "code"])]
    # sosok: 0 KOSPI, 1 KOSDAQ in naver map? Classys sosok 1 = KOSDAQ. Confirm via mp.
    print("sosok counts", stocks["sosok"].value_counts().to_dict())

    mkt = {}
    for label, codes, mn in (("KOSPI", kospi_codes, 80), ("KOSDAQ", kosdaq_codes, 80)):
        built = build_industry_index({label: codes}, daily_map)
        if label in built:
            mkt[label] = built[label]
            print(label, "bars", len(built[label]), "n median", int(built[label]["n"].median()))

    # precompute features
    stock_feat = {}
    for code, df in daily_map.items():
        daily = add_tf_features(df)
        weekly = add_tf_features(resample_ohlcv(df, "W-FRI"))
        monthly = add_tf_features(resample_ohlcv(df, "ME"))
        stock_feat[code] = (daily, weekly, monthly, df)

    ind_feat = {}
    for ind, df in ind_idx.items():
        daily = add_tf_features(df)
        weekly = add_tf_features(resample_ohlcv(df[["Open", "High", "Low", "Close", "Volume"]], "W-FRI"))
        monthly = add_tf_features(resample_ohlcv(df[["Open", "High", "Low", "Close", "Volume"]], "ME"))
        ind_feat[ind] = (daily, weekly, monthly)

    mkt_feat = {}
    for label, df in mkt.items():
        daily = add_tf_features(df)
        weekly = add_tf_features(resample_ohlcv(df[["Open", "High", "Low", "Close", "Volume"]], "W-FRI"))
        monthly = add_tf_features(resample_ohlcv(df[["Open", "High", "Low", "Close", "Volume"]], "ME"))
        mkt_feat[label] = (daily, weekly, monthly)

    rows = []
    for code, (daily, weekly, monthly, raw) in stock_feat.items():
        name = code_to_name.get(code, code)
        industry = code_to_ind.get(code, "")
        sosok = int(stocks.loc[stocks["code"] == code, "sosok"].iloc[0]) if (stocks["code"] == code).any() else -1
        market = "KOSPI" if sosok == 0 else "KOSDAQ" if sosok == 1 else ""
        for wdate in SIGNAL_WEEKS:
            wr = nearest_row(weekly, wdate)
            if wr is None:
                continue
            # require the weekly bar to be that Friday (or last session of that week)
            actual_w = weekly.index[weekly.index <= wdate]
            if len(actual_w) == 0:
                continue
            w_used = actual_w[-1]
            if w_used.to_period("W-FRI") != wdate.to_period("W-FRI"):
                continue
            loc = weekly.index.get_loc(w_used)
            if isinstance(loc, slice):
                continue
            if loc + 1 >= len(weekly):
                # next week incomplete: use last available daily after signal
                nxt = None
            else:
                nxt = weekly.iloc[loc + 1]
                nxt_date = weekly.index[loc + 1]
            drow = daily_asof(daily, w_used)
            mrow = last_closed_month_row(monthly, w_used)
            if drow is None:
                continue
            flags = condition_flags(drow, wr, mrow)
            cur = float(wr["Close"])
            if nxt is None:
                # partial next week
                after = raw[raw.index > w_used]
                if after.empty:
                    continue
                nxt_close = float(after["Close"].iloc[-1])
                nxt_high = float(after["High"].max())
                nxt_open = float(after["Open"].iloc[0])
                next_label = str(after.index.max().date()) + "(부분)"
                complete = False
            else:
                nxt_close = float(nxt["Close"])
                nxt_high = float(nxt["High"])
                # next week open: first daily after signal week
                after = raw[(raw.index > w_used) & (raw.index <= weekly.index[loc + 1])]
                nxt_open = float(after["Open"].iloc[0]) if len(after) else np.nan
                next_label = str(weekly.index[loc + 1].date())
                complete = COMPLETE_NEXT.get(wdate, True) and weekly.index[loc + 1] <= pd.Timestamp("2026-12-18")
                if wdate == pd.Timestamp("2026-12-18"):
                    complete = False

            close_pct = (nxt_close / cur - 1.0) * 100.0
            high_pct = (nxt_high / cur - 1.0) * 100.0
            open_pct = (nxt_open / cur - 1.0) * 100.0 if pd.notna(nxt_open) else np.nan

            rec = {
                "시장": market,
                "종목": name,
                "코드": code,
                "업종": industry,
                "업종번호": code_to_ind_no.get(code, np.nan),
                "충족주": str(pd.Timestamp(wdate).date()),
                "주봉사용일": str(pd.Timestamp(w_used).date()),
                "당주종가": round(cur, 2),
                "다음주": next_label,
                "다음주완료": complete,
                "다음주종가": round(nxt_close, 2),
                "다음주고가": round(nxt_high, 2),
                "시가pct": round(open_pct, 2) if pd.notna(open_pct) else np.nan,
                "종가pct": round(close_pct, 2),
                "고점pct": round(high_pct, 2),
                "결과그룹": outcome_group(close_pct) if complete or wdate != pd.Timestamp("2026-12-18") else outcome_group(close_pct),
                "일_bw3": round(float(drow["bw3"]), 2) if pd.notna(drow["bw3"]) else np.nan,
                "일_pb": round(float(drow["pb"]), 3) if pd.notna(drow["pb"]) else np.nan,
                "일_mfi6": round(float(drow["mfi6"]), 1) if pd.notna(drow["mfi6"]) else np.nan,
                "일_mfi10": round(float(drow["mfi10"]), 1) if pd.notna(drow["mfi10"]) else np.nan,
                "주_pb": round(float(wr["pb"]), 3) if pd.notna(wr["pb"]) else np.nan,
                "주_pb_up": bool(wr["pb_up"]) if pd.notna(wr["pb_up"]) else False,
                "주_pb_delta": round(float(wr["pb_delta"]), 3) if pd.notna(wr["pb_delta"]) else np.nan,
                "주_mfi6": round(float(wr["mfi6"]), 1) if pd.notna(wr["mfi6"]) else np.nan,
                "주_mfi10": round(float(wr["mfi10"]), 1) if pd.notna(wr["mfi10"]) else np.nan,
                "주_mfi10_up": bool(wr["mfi10_up"]) if pd.notna(wr["mfi10_up"]) else False,
                "주_mfi6_delta": round(float(wr["mfi6_delta"]), 1) if pd.notna(wr["mfi6_delta"]) else np.nan,
                "주_mfi10_delta": round(float(wr["mfi10_delta"]), 1) if pd.notna(wr["mfi10_delta"]) else np.nan,
                "주_bw3": round(float(wr["bw3"]), 2) if pd.notna(wr["bw3"]) else np.nan,
                "주_ret": round(float(wr["ret"]), 2) if pd.notna(wr["ret"]) else np.nan,
                "월_pb": round(float(mrow["pb"]), 3) if mrow is not None and pd.notna(mrow["pb"]) else np.nan,
                "월_pb_up": bool(mrow["pb_up"]) if mrow is not None and pd.notna(mrow["pb_up"]) else False,
                "월_mfi6": round(float(mrow["mfi6"]), 1) if mrow is not None and pd.notna(mrow["mfi6"]) else np.nan,
            }
            rec.update(flags)

            # industry
            if industry in ind_feat:
                idaily, iweekly, imonthly = ind_feat[industry]
                iw = nearest_row(iweekly, w_used)
                idy = daily_asof(idaily, w_used)
                im = last_closed_month_row(imonthly, w_used)
                if iw is not None:
                    rec.update(
                        {
                            "업_주_pb": round(float(iw["pb"]), 3) if pd.notna(iw["pb"]) else np.nan,
                            "업_주_pb_up": bool(iw["pb_up"]) if pd.notna(iw["pb_up"]) else False,
                            "업_주_pb_delta": round(float(iw["pb_delta"]), 3) if pd.notna(iw["pb_delta"]) else np.nan,
                            "업_주_mfi6": round(float(iw["mfi6"]), 1) if pd.notna(iw["mfi6"]) else np.nan,
                            "업_주_mfi10": round(float(iw["mfi10"]), 1) if pd.notna(iw["mfi10"]) else np.nan,
                            "업_주_mfi6_up": bool(iw["mfi6_up"]) if pd.notna(iw["mfi6_up"]) else False,
                            "업_주_mfi10_up": bool(iw["mfi10_up"]) if pd.notna(iw["mfi10_up"]) else False,
                            "업_주_mfi10_delta": round(float(iw["mfi10_delta"]), 1) if pd.notna(iw["mfi10_delta"]) else np.nan,
                            "업_주_bw3": round(float(iw["bw3"]), 2) if pd.notna(iw["bw3"]) else np.nan,
                            "업_주_ret": round(float(iw["ret"]), 2) if pd.notna(iw["ret"]) else np.nan,
                            "업_종목수": int(ind_idx[industry].loc[:w_used, "n"].iloc[-1]) if len(ind_idx[industry].loc[:w_used]) else np.nan,
                        }
                    )
                if idy is not None:
                    rec.update(
                        {
                            "업_일_pb": round(float(idy["pb"]), 3) if pd.notna(idy["pb"]) else np.nan,
                            "업_일_mfi6": round(float(idy["mfi6"]), 1) if pd.notna(idy["mfi6"]) else np.nan,
                            "업_일_mfi10": round(float(idy["mfi10"]), 1) if pd.notna(idy["mfi10"]) else np.nan,
                            "업_일_bw3": round(float(idy["bw3"]), 2) if pd.notna(idy["bw3"]) else np.nan,
                        }
                    )
                if im is not None:
                    rec.update(
                        {
                            "업_월_pb": round(float(im["pb"]), 3) if pd.notna(im["pb"]) else np.nan,
                            "업_월_pb_up": bool(im["pb_up"]) if pd.notna(im["pb_up"]) else False,
                            "업_월_mfi6": round(float(im["mfi6"]), 1) if pd.notna(im["mfi6"]) else np.nan,
                        }
                    )
                # next-week industry return
                iloc = iweekly.index.get_loc(iweekly.index[iweekly.index <= w_used][-1])
                if not isinstance(iloc, slice) and iloc + 1 < len(iweekly):
                    rec["업_다음주종가pct"] = round((float(iweekly.iloc[iloc + 1]["Close"]) / float(iw["Close"]) - 1) * 100, 2)
                rec["종목_업_주pb차이"] = (
                    round(float(wr["pb"]) - float(iw["pb"]), 3) if iw is not None and pd.notna(wr["pb"]) and pd.notna(iw["pb"]) else np.nan
                )
                rec["종목_업_주mfi10차이"] = (
                    round(float(wr["mfi10"]) - float(iw["mfi10"]), 1)
                    if iw is not None and pd.notna(wr["mfi10"]) and pd.notna(iw["mfi10"])
                    else np.nan
                )

            if market in mkt_feat:
                _, mw, _ = mkt_feat[market]
                mr = nearest_row(mw, w_used)
                if mr is not None:
                    rec.update(
                        {
                            "시장_주_pb": round(float(mr["pb"]), 3) if pd.notna(mr["pb"]) else np.nan,
                            "시장_주_mfi6": round(float(mr["mfi6"]), 1) if pd.notna(mr["mfi6"]) else np.nan,
                            "시장_주_mfi10": round(float(mr["mfi10"]), 1) if pd.notna(mr["mfi10"]) else np.nan,
                            "시장_주_mfi10_up": bool(mr["mfi10_up"]) if pd.notna(mr["mfi10_up"]) else False,
                            "시장_주_pb_up": bool(mr["pb_up"]) if pd.notna(mr["pb_up"]) else False,
                            "시장_주_ret": round(float(mr["ret"]), 2) if pd.notna(mr["ret"]) else np.nan,
                        }
                    )
            rows.append(rec)

    all_df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_path = OUT_DIR / "dec2026_universe_week_outcomes_sector.csv"
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print("saved", all_path, "rows", len(all_df))

    # summaries
    complete = all_df[all_df["다음주완료"] == True].copy()
    up10 = complete[complete["종가pct"] >= 10].sort_values(["충족주", "종가pct"], ascending=[True, False])
    up10.to_csv(OUT_DIR / "dec2026_nextweek_close_ge10.csv", index=False, encoding="utf-8-sig")
    print("complete rows", len(complete), "close>=10", len(up10), "unique names", up10["종목"].nunique())

    cond = complete[complete["조건충족"] == True].copy()
    cond.to_csv(OUT_DIR / "dec2026_condition_hits_sector.csv", index=False, encoding="utf-8-sig")
    print("condition hits", len(cond), "close>=10", int((cond["종가pct"] >= 10).sum()))

    # historical same-condition scan 2020-01 .. 2026-11 for robustness
    print("historical scan...")
    hist_rows = []
    start_w = pd.Timestamp("2020-01-03")
    end_w = pd.Timestamp("2026-11-20")
    for code, (daily, weekly, monthly, raw) in stock_feat.items():
        name = code_to_name.get(code, code)
        industry = code_to_ind.get(code, "")
        wsub = weekly[(weekly.index >= start_w) & (weekly.index <= end_w)]
        for w_used, wr in wsub.iterrows():
            loc = weekly.index.get_loc(w_used)
            if isinstance(loc, slice) or loc + 1 >= len(weekly):
                continue
            drow = daily_asof(daily, w_used)
            mrow = last_closed_month_row(monthly, w_used)
            if drow is None:
                continue
            flags = condition_flags(drow, wr, mrow)
            if not flags["조건충족"]:
                continue
            nxt = weekly.iloc[loc + 1]
            cur = float(wr["Close"])
            close_pct = (float(nxt["Close"]) / cur - 1.0) * 100.0
            high_pct = (float(nxt["High"]) / cur - 1.0) * 100.0
            rec = {
                "종목": name,
                "코드": code,
                "업종": industry,
                "충족주": str(pd.Timestamp(w_used).date()),
                "종가pct": round(close_pct, 2),
                "고점pct": round(high_pct, 2),
                "결과그룹": outcome_group(close_pct),
                "일_bw3": round(float(drow["bw3"]), 2) if pd.notna(drow["bw3"]) else np.nan,
                "주_pb": round(float(wr["pb"]), 3) if pd.notna(wr["pb"]) else np.nan,
                "주_mfi6": round(float(wr["mfi6"]), 1) if pd.notna(wr["mfi6"]) else np.nan,
                "주_mfi10": round(float(wr["mfi10"]), 1) if pd.notna(wr["mfi10"]) else np.nan,
                "주_bw3": round(float(wr["bw3"]), 2) if pd.notna(wr["bw3"]) else np.nan,
                "월_pb": round(float(mrow["pb"]), 3) if mrow is not None and pd.notna(mrow["pb"]) else np.nan,
                "월_mfi6": round(float(mrow["mfi6"]), 1) if mrow is not None and pd.notna(mrow["mfi6"]) else np.nan,
            }
            if industry in ind_feat:
                _, iweekly, imonthly = ind_feat[industry]
                iw = nearest_row(iweekly, w_used)
                im = last_closed_month_row(imonthly, w_used)
                if iw is not None:
                    rec.update(
                        {
                            "업_주_pb": round(float(iw["pb"]), 3) if pd.notna(iw["pb"]) else np.nan,
                            "업_주_pb_up": bool(iw["pb_up"]) if pd.notna(iw["pb_up"]) else False,
                            "업_주_mfi6": round(float(iw["mfi6"]), 1) if pd.notna(iw["mfi6"]) else np.nan,
                            "업_주_mfi10": round(float(iw["mfi10"]), 1) if pd.notna(iw["mfi10"]) else np.nan,
                            "업_주_mfi10_up": bool(iw["mfi10_up"]) if pd.notna(iw["mfi10_up"]) else False,
                            "업_주_bw3": round(float(iw["bw3"]), 2) if pd.notna(iw["bw3"]) else np.nan,
                            "업_주_ret": round(float(iw["ret"]), 2) if pd.notna(iw["ret"]) else np.nan,
                            "종목_업_주pb차이": round(float(wr["pb"]) - float(iw["pb"]), 3)
                            if pd.notna(wr["pb"]) and pd.notna(iw["pb"])
                            else np.nan,
                            "종목_업_주mfi10차이": round(float(wr["mfi10"]) - float(iw["mfi10"]), 1)
                            if pd.notna(wr["mfi10"]) and pd.notna(iw["mfi10"])
                            else np.nan,
                        }
                    )
                    iloc = iweekly.index.get_loc(iweekly.index[iweekly.index <= w_used][-1])
                    if not isinstance(iloc, slice) and iloc + 1 < len(iweekly):
                        rec["업_다음주종가pct"] = round(
                            (float(iweekly.iloc[iloc + 1]["Close"]) / float(iw["Close"]) - 1) * 100, 2
                        )
                if im is not None:
                    rec["업_월_pb"] = round(float(im["pb"]), 3) if pd.notna(im["pb"]) else np.nan
                    rec["업_월_mfi6"] = round(float(im["mfi6"]), 1) if pd.notna(im["mfi6"]) else np.nan
            hist_rows.append(rec)
    hist = pd.DataFrame(hist_rows)
    hist.to_csv(OUT_DIR / "hist_condition_hits_sector_2020.csv", index=False, encoding="utf-8-sig")
    print("hist hits", len(hist), "close>=10", int((hist["종가pct"] >= 10).sum()) if len(hist) else 0)

    # industry snapshot on Classys/Quro weeks
    snap = []
    for ind, (_, iweekly, imonthly) in ind_feat.items():
        for wdate in SIGNAL_WEEKS:
            iw = nearest_row(iweekly, wdate)
            if iw is None:
                continue
            snap.append(
                {
                    "업종": ind,
                    "주": str(wdate.date()),
                    "업_주_pb": round(float(iw["pb"]), 3) if pd.notna(iw["pb"]) else np.nan,
                    "업_주_pb_up": bool(iw["pb_up"]) if pd.notna(iw["pb_up"]) else False,
                    "업_주_mfi6": round(float(iw["mfi6"]), 1) if pd.notna(iw["mfi6"]) else np.nan,
                    "업_주_mfi10": round(float(iw["mfi10"]), 1) if pd.notna(iw["mfi10"]) else np.nan,
                    "업_주_mfi10_up": bool(iw["mfi10_up"]) if pd.notna(iw["mfi10_up"]) else False,
                    "업_주_ret": round(float(iw["ret"]), 2) if pd.notna(iw["ret"]) else np.nan,
                    "업_주_bw3": round(float(iw["bw3"]), 2) if pd.notna(iw["bw3"]) else np.nan,
                }
            )
    pd.DataFrame(snap).to_csv(OUT_DIR / "dec2026_industry_weekly_indicators.csv", index=False, encoding="utf-8-sig")

    meta = {
        "n_stocks_loaded": len(daily_map),
        "n_industries": len(ind_idx),
        "complete_universe_rows": int(len(complete)),
        "dec_close_ge10": int(len(up10)),
        "dec_condition_hits": int(len(cond)),
        "hist_hits": int(len(hist)),
    }
    (OUT_DIR / "dec2026_sector_analysis_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
