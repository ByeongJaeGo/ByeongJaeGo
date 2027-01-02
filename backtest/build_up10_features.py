#!/usr/bin/env python3
"""Build a feature table for every weekly hit of the user's swing conditions.

Inputs are cached under CACHE:
  y/<code>.parquet   Yahoo auto-adjusted daily OHLCV (KRX regular session)
  d/<code>.parquet   Daum unadjusted close, trading value, listed shares
  i/<code>.parquet   Daum foreign / institution net buying
  universe.csv       code, name, industry, sosok
  themes.csv         Naver theme membership
  disc.parquet       Daum disclosure titles and times
  f_*.parquet, m_*.parquet  Korean and overseas indices
All features use information available at the signal week's close.
"""

from __future__ import annotations

import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.indicators import bollinger_bands, money_flow_index  # noqa: E402

warnings.filterwarnings("ignore")

CACHE = Path("/tmp/krx")
START = pd.Timestamp("2020-01-01")
LAST_SIGNAL = pd.Timestamp("2026-12-18")  # next week ended 2026-12-24 (12/25 holiday)
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


def load(code: str) -> pd.DataFrame | None:
    p = CACHE / "y" / f"{code}.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p).dropna(how="any")
    d = d[d["Close"] > 0]
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return d if len(d) >= 250 else None


def bw(close: pd.Series, n: int) -> pd.Series:
    b = bollinger_bands(close, n, 2.0)
    return (b["bb_upper"] - b["bb_lower"]) / b["bb_middle"] * 100


def pb(close: pd.Series, n: int = 20) -> pd.Series:
    return bollinger_bands(close, n, 2.0)["percent_b"]


def mfi(df: pd.DataFrame, n: int) -> pd.Series:
    return money_flow_index(df["High"], df["Low"], df["Close"], df["Volume"], n)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def bars(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    return d.resample(rule).agg(AGG).dropna(how="any")


def month_to_date(d: pd.DataFrame, monthly: pd.DataFrame, weeks: pd.DatetimeIndex):
    """Monthly indicators on the in-progress month bar as of each signal week."""
    rows = []
    cache = {}
    for wk in weeks:
        if wk < START - pd.Timedelta(days=7) or wk > LAST_SIGNAL:
            rows.append(None)
            continue
        day = d.index[d.index <= wk]
        if len(day) == 0:
            rows.append(None)
            continue
        day = day[-1]
        start = day.to_period("M").to_timestamp()
        prior = monthly[monthly.index < start]
        cur = d.loc[start:day]
        if len(prior) < 2 or cur.empty:
            rows.append(None)
            continue
        bar = pd.DataFrame(
            {"Open": [cur.Open.iloc[0]], "High": [cur.High.max()], "Low": [cur.Low.min()],
             "Close": [cur.Close.iloc[-1]], "Volume": [cur.Volume.sum()]},
            index=[day],
        )
        hist = pd.concat([prior[["Open", "High", "Low", "Close", "Volume"]], bar])
        feat = tf_core(hist)
        rows.append({
            "pb": feat.pb.iloc[-1], "pb_prev": feat.pb.iloc[-2], "pb_prev2": feat.pb.iloc[-3] if len(feat) >= 3 else np.nan,
            "mfi6": feat.mfi6.iloc[-1], "mfi6_prev": feat.mfi6.iloc[-2], "mfi10": feat.mfi10.iloc[-1],
            "bw20": feat.bw20.iloc[-1], "bw3": feat.bw3.iloc[-1],
            "ret": (feat.Close.iloc[-1] / feat.Close.iloc[-2] - 1) * 100,
            "Close": feat.Close.iloc[-1], "Open": hist.Open.iloc[-1], "High": hist.High.iloc[-1], "Low": hist.Low.iloc[-1],
        })
    F = pd.DataFrame([r if r else {} for r in rows], index=weeks)
    mm = F.rename(columns={})
    mm = pd.DataFrame({
        "pb": F.get("pb"), "mfi6": F.get("mfi6"), "mfi10": F.get("mfi10"),
        "bw20": F.get("bw20"), "bw3": F.get("bw3"),
        "Close": F.get("Close"), "Open": F.get("Open"), "High": F.get("High"), "Low": F.get("Low"),
    }, index=weeks)
    return mm, F.get("pb_prev"), F.get("pb_prev2"), F.get("mfi6_prev"), F.get("ret")


def tf_core(x: pd.DataFrame) -> pd.DataFrame:
    x = x.copy()
    c = x["Close"]
    x["pb"] = pb(c)
    x["bw3"] = bw(c, 3)
    x["bw20"] = bw(c, 20)
    x["mfi6"] = mfi(x, 6)
    x["mfi10"] = mfi(x, 10)
    return x


def loc(x: pd.DataFrame) -> pd.Series:
    rng = (x["High"] - x["Low"]).replace(0, np.nan)
    return (x["Close"] - x["Low"]) / rng


def stock_features(code: str):
    d = load(code)
    if d is None:
        return None
    w = tf_core(bars(d, "W-FRI"))
    m = tf_core(bars(d, "ME"))
    if len(w) < 30 or len(m) < 22:
        return None

    # month-to-date monthly bar as of each signal week, compared with the prior month
    mm, m_prev_pb, m_prev2_pb, m_prev_mfi, m_ret = month_to_date(d, m, w.index)

    dpos = d.index.searchsorted(w.index, side="right") - 1
    c = d["Close"]
    d_bw3 = bw(c, 3)
    wb3_d = pd.Series(d_bw3.values[dpos], index=w.index)

    cond = (
        (w.index >= START) & (w.index <= LAST_SIGNAL)
        & (wb3_d <= 20) & (w["bw20"] >= 55) & (w["mfi6"] <= 45) & (w["mfi10"] > w["mfi10"].shift(1))
        & (w["pb"] >= 0.15) & (w["pb"] <= 0.30) & (w["pb"] > w["pb"].shift(1)) & (w["bw3"] <= 15)
        & (mm["pb"] <= 0.45) & (mm["pb"] > m_prev_pb) & (mm["mfi6"] <= 40)
    )
    idx = np.where(cond.values)[0]
    idx = idx[idx + 1 < len(w)]
    if len(idx) == 0:
        return None

    # daily features
    D = pd.DataFrame(index=d.index)
    r1 = c.pct_change() * 100
    D["일_pb20"] = pb(c, 20)
    D["일_pb10"] = pb(c, 10)
    D["일_pb20변화"] = D["일_pb20"].diff()
    D["일_bw3"] = d_bw3
    D["일_bw20"] = bw(c, 20)
    D["일_bw20_120일순위"] = D["일_bw20"].rolling(120).rank(pct=True)
    D["일_mfi6"] = mfi(d, 6)
    D["일_mfi10"] = mfi(d, 10)
    D["일_mfi14"] = mfi(d, 14)
    D["일_mfi6변화"] = D["일_mfi6"].diff()
    D["일_rsi14"] = rsi(c)
    D["일_rsi6"] = rsi(c, 6)
    D["일_수익률"] = r1
    D["일_3일수익률"] = c.pct_change(3) * 100
    D["일_10일수익률"] = c.pct_change(10) * 100
    D["일_20일수익률"] = c.pct_change(20) * 100
    D["일_60일수익률"] = c.pct_change(60) * 100
    D["일_120일수익률"] = c.pct_change(120) * 100
    D["일_250일수익률"] = c.pct_change(250) * 100
    D["일_종가위치"] = loc(d)
    D["일_변동폭"] = (d["High"] - d["Low"]) / c * 100
    D["일_윗꼬리"] = (d["High"] - d[["Open", "Close"]].max(axis=1)) / c * 100
    D["일_아랫꼬리"] = (d[["Open", "Close"]].min(axis=1) - d["Low"]) / c * 100
    D["일_갭"] = (d["Open"] / c.shift(1) - 1) * 100
    vol = d["Volume"].astype(float)
    D["일_거래량비20"] = vol / vol.rolling(20).mean().replace(0, np.nan)
    D["일_거래량5_20"] = vol.rolling(5).mean() / vol.rolling(20).mean().replace(0, np.nan)
    D["일_거래량20_120"] = vol.rolling(20).mean() / vol.rolling(120).mean().replace(0, np.nan)
    D["일_변동성20"] = r1.rolling(20).std()
    D["일_변동성60"] = r1.rolling(60).std()
    D["일_변동성250"] = r1.rolling(250, min_periods=120).std()
    D["일_변동성비20_250"] = D["일_변동성20"] / D["일_변동성250"]
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(), (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    D["일_ATR14"] = tr.rolling(14).mean() / c * 100
    D["일_평균변동폭20"] = D["일_변동폭"].rolling(20).mean()
    D["일_평균변동폭250"] = D["일_변동폭"].rolling(250, min_periods=120).mean()
    D["일_변동폭비20_250"] = D["일_평균변동폭20"] / D["일_평균변동폭250"]
    D["일_왜도60"] = r1.rolling(60).skew()
    for n in (5, 10, 20, 60, 120, 240):
        ma = c.rolling(n).mean()
        D[f"일_이격{n}"] = (c / ma - 1) * 100
    D["일_MA20기울기"] = c.rolling(20).mean().pct_change(5) * 100
    D["일_MA60기울기"] = c.rolling(60).mean().pct_change(10) * 100
    e12, e26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = e12 - e26
    D["일_MACD히스토"] = (macd - macd.ewm(span=9).mean()) / c * 100
    lo14, hi14 = d["Low"].rolling(14).min(), d["High"].rolling(14).max()
    D["일_스토캐스틱"] = (c - lo14) / (hi14 - lo14).replace(0, np.nan) * 100
    obv = (np.sign(c.diff()).fillna(0) * vol).cumsum()
    D["일_OBV20"] = (obv - obv.shift(20)) / vol.rolling(20).sum().replace(0, np.nan)
    D["일_52주고점대비"] = (c / d["High"].rolling(250, min_periods=120).max() - 1) * 100
    D["일_52주저점대비"] = (c / d["Low"].rolling(250, min_periods=120).min() - 1) * 100
    D["일_20일저점대비"] = (c / d["Low"].rolling(20).min() - 1) * 100
    D["일_급등10횟수250"] = (r1 >= 10).rolling(250, min_periods=120).sum()
    D["일_급등5횟수60"] = (r1 >= 5).rolling(60).sum()
    D["일_최대일수익250"] = r1.rolling(250, min_periods=120).max()
    D["일_상승일비율20"] = (r1 > 0).rolling(20).mean()
    D["일_거래대금20"] = (c * vol).rolling(20).mean()
    D["일_무거래일20"] = (vol == 0).rolling(20).sum()
    D["일_아미후드"] = (r1.abs() / (c * vol).replace(0, np.nan)).rolling(20).mean() * 1e9

    W = pd.DataFrame(index=w.index)
    wc = w["Close"]
    W["주_pb"] = w["pb"]
    W["주_pb변화"] = w["pb"].diff()
    W["주_pb전주"] = w["pb"].shift(1)
    W["주_pb4주최저"] = w["pb"].rolling(4).min()
    W["주_pb10"] = pb(wc, 10)
    W["주_bw3"] = w["bw3"]
    W["주_bw3변화"] = w["bw3"].diff()
    W["주_bw20"] = w["bw20"]
    W["주_bw20변화"] = w["bw20"].diff()
    W["주_bw20_52주순위"] = w["bw20"].rolling(52, min_periods=26).rank(pct=True)
    W["주_mfi6"] = w["mfi6"]
    W["주_mfi10"] = w["mfi10"]
    W["주_mfi6변화"] = w["mfi6"].diff()
    W["주_mfi10변화"] = w["mfi10"].diff()
    W["주_mfi10전주"] = w["mfi10"].shift(1)
    W["주_mfi6_10차"] = w["mfi6"] - w["mfi10"]
    W["주_mfi14"] = mfi(w, 14)
    W["주_rsi14"] = rsi(wc)
    W["주_수익률"] = wc.pct_change() * 100
    W["주_전주수익률"] = W["주_수익률"].shift(1)
    W["주_4주수익률"] = wc.pct_change(4) * 100
    W["주_12주수익률"] = wc.pct_change(12) * 100
    W["주_종가위치"] = loc(w)
    W["주_변동폭"] = (w["High"] - w["Low"]) / wc * 100
    W["주_윗꼬리"] = (w["High"] - w[["Open", "Close"]].max(axis=1)) / wc * 100
    W["주_아랫꼬리"] = (w[["Open", "Close"]].min(axis=1) - w["Low"]) / wc * 100
    W["주_몸통"] = (wc / w["Open"] - 1) * 100
    wv = w["Volume"].astype(float)
    W["주_거래량비10"] = wv / wv.rolling(10).mean().replace(0, np.nan)
    W["주_거래량비52"] = wv / wv.rolling(52, min_periods=26).mean().replace(0, np.nan)
    W["주_변동성52"] = W["주_수익률"].rolling(52, min_periods=26).std()
    W["주_급등10횟수52"] = (W["주_수익률"] >= 10).rolling(52, min_periods=26).sum()
    W["주_고가급등10횟수52"] = ((w["High"] / wc.shift(1) - 1) >= 0.10).rolling(52, min_periods=26).sum()
    W["주_MA5이격"] = (wc / wc.rolling(5).mean() - 1) * 100
    W["주_MA60이격"] = (wc / wc.rolling(60).mean() - 1) * 100
    W["주_MA20기울기"] = wc.rolling(20).mean().pct_change(4) * 100
    W["주_연속하락주"] = (W["주_수익률"] < 0).groupby((W["주_수익률"] >= 0).cumsum()).cumsum().shift(1)
    W["주_이전조건횟수"] = cond.astype(int).cumsum().shift(1).fillna(0)

    M = pd.DataFrame(index=w.index)
    M["월_pb"] = mm["pb"]
    M["월_pb변화"] = mm["pb"] - m_prev_pb
    M["월_pb전월"] = m_prev_pb
    M["월_반전"] = ((m_prev_pb < m_prev2_pb)).astype(float)
    M["월_mfi6"] = mm["mfi6"]
    M["월_mfi6변화"] = mm["mfi6"] - m_prev_mfi
    M["월_mfi10"] = mm["mfi10"]
    M["월_bw20"] = mm["bw20"]
    M["월_bw3"] = mm["bw3"]
    M["월_수익률"] = m_ret
    M["월_당월진행수익률"] = (wc / mm["Close"] - 1) * 100
    M["월_종가위치"] = loc(mm)

    out = pd.concat([W.iloc[idx], M.iloc[idx], D.iloc[dpos[idx]].set_axis(w.index[idx])], axis=1)
    out["코드"] = code
    out["충족주"] = w.index[idx]
    out["신호일"] = d.index[dpos[idx]]
    out["당주종가"] = wc.values[idx]

    nxt = w.iloc[idx + 1]
    base = wc.values[idx]
    out["다음주"] = w.index[idx + 1]
    out["다음주종가pct"] = (nxt["Close"].values / base - 1) * 100
    out["다음주고가pct"] = (nxt["High"].values / base - 1) * 100
    out["다음주저가pct"] = (nxt["Low"].values / base - 1) * 100
    out["다음주시가pct"] = (nxt["Open"].values / base - 1) * 100
    nd = d.iloc[dpos[idx] + 1]
    out["다음날종가pct"] = (nd["Close"].values / base - 1) * 100
    out["다음날고가pct"] = (nd["High"].values / base - 1) * 100
    out["다음날거래량"] = nd["Volume"].values
    out["신호일거래량"] = d["Volume"].values[dpos[idx]]
    out["다음주거래량"] = nxt["Volume"].values
    out["주간거래일"] = d["Close"].resample("W-FRI").count().reindex(w.index[idx]).values
    out["다음주거래일"] = d["Close"].resample("W-FRI").count().reindex(w.index[idx + 1]).values
    # post-hoc diagnostics only (not features)
    out["사후_다음주거래량비"] = nxt["Volume"].values / wv.rolling(10).mean().values[idx]
    return out.reset_index(drop=True)


def panel_index(members: list[str], panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight synthetic index; volume = total trading value."""
    C = panel["Close"][members]
    prev = C.shift(1)
    ok = prev.notna() & C.notna() & (panel["Volume"][members] > 0)

    def ratio(k):
        r = (panel[k][members] / prev).where(ok)
        return r.clip(0.7, 1.3).mean(axis=1)

    rc, ro, rh, rl = ratio("Close"), ratio("Open"), ratio("High"), ratio("Low")
    n = ok.sum(axis=1)
    keep = n >= 5
    rc, ro, rh, rl = rc[keep], ro[keep], rh[keep], rl[keep]
    close = rc.cumprod() * 100
    base = close.shift(1).fillna(100)
    val = (C * panel["Volume"][members]).sum(axis=1)[keep]
    return pd.DataFrame({"Open": base * ro, "High": base * rh, "Low": base * rl, "Close": close,
                         "Volume": val / close})


def context_features(x: pd.DataFrame, prefix: str) -> pd.DataFrame:
    w = tf_core(bars(x, "W-FRI"))
    m = tf_core(bars(x, "ME"))
    c = x["Close"]
    dpos = x.index.searchsorted(w.index, side="right") - 1
    mpos = m.index.searchsorted(w.index.to_period("M").to_timestamp(), side="left") - 1
    mm = m.iloc[np.clip(mpos, 0, None)].set_axis(w.index)
    mm[mpos < 0] = np.nan
    mp = m["pb"].shift(1).iloc[np.clip(mpos, 0, None)].set_axis(w.index)
    F = pd.DataFrame(index=w.index)
    F["주_pb"] = w["pb"]
    F["주_pb변화"] = w["pb"].diff()
    F["주_mfi6"] = w["mfi6"]
    F["주_mfi10"] = w["mfi10"]
    F["주_mfi6변화"] = w["mfi6"].diff()
    F["주_mfi10변화"] = w["mfi10"].diff()
    F["주_bw3"] = w["bw3"]
    F["주_bw20"] = w["bw20"]
    F["주_수익률"] = w["Close"].pct_change() * 100
    F["주_4주수익률"] = w["Close"].pct_change(4) * 100
    F["주_12주수익률"] = w["Close"].pct_change(12) * 100
    F["주_거래대금비10"] = w["Volume"] / w["Volume"].rolling(10).mean()
    F["주_변동성12"] = F["주_수익률"].rolling(12).std()
    F["월_pb"] = mm["pb"]
    F["월_pb변화"] = mm["pb"] - mp
    F["월_mfi6"] = mm["mfi6"]
    F["월_mfi10"] = mm["mfi10"]
    for name, s in (("일_pb", pb(c)), ("일_mfi6", mfi(x, 6)), ("일_mfi10", mfi(x, 10)),
                    ("일_수익률", c.pct_change() * 100), ("일_bw20", bw(c, 20))):
        F[name] = s.values[dpos]
    F["사후_다음주수익률"] = F["주_수익률"].shift(-1)
    return F.add_prefix(prefix)


def breadth(members, panel, prefix):
    C = panel["Close"][members]
    wc = C.resample("W-FRI").last()
    wr = wc.pct_change(fill_method=None) * 100
    F = pd.DataFrame(index=wc.index)
    F["상승종목비율"] = (wr > 0).sum(axis=1) / wr.notna().sum(axis=1)
    F["급등10종목비율"] = (wr >= 10).sum(axis=1) / wr.notna().sum(axis=1)
    F["종목분산"] = wr.clip(-30, 50).std(axis=1)
    ma = C.rolling(20).mean()
    above = ((C > ma).sum(axis=1) / ma.notna().sum(axis=1)).resample("W-FRI").last()
    F["MA20위비율"] = above
    F["MA20위비율변화"] = above.diff()
    return F.add_prefix(prefix)


def flow_features(code: str, rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=rows.index)
    days = pd.DatetimeIndex(rows["신호일"])
    p = CACHE / "d" / f"{code}.parquet"
    if p.exists():
        q = pd.read_parquet(p)
        q = q[q["tradePrice"] > 0]
        cap = q["tradePrice"] * q["listedSharesCount"]
        val = q["accTradePrice"]
        turn = q["accTradeVolume"] / q["listedSharesCount"] * 100
        F = pd.DataFrame({
            "규모_시가총액억": cap / 1e8,
            "규모_주가": q["tradePrice"],
            "규모_거래대금20억": val.rolling(20).mean() / 1e8,
            "규모_회전율20": turn.rolling(20).mean(),
            "규모_회전율5": turn.rolling(5).mean(),
            "규모_회전율120": turn.rolling(120).mean(),
            "규모_주식수변화250": q["listedSharesCount"].pct_change(250) * 100,
        })
        F["규모_회전율비5_120"] = F["규모_회전율5"] / F["규모_회전율120"]
        out = out.join(F.reindex(days, method="ffill", tolerance=pd.Timedelta("7D")).set_axis(rows.index))
    p = CACHE / "i" / f"{code}.parquet"
    if p.exists():
        q = pd.read_parquet(p)
        q = q[~q.index.duplicated()]
        v = q["accTradeVolume"]
        f, i = q["foreignStraightPurchaseVolume"].fillna(0), q["institutionStraightPurchaseVolume"].fillna(0)
        F = pd.DataFrame(index=q.index)
        for n in (1, 5, 20):
            vs = v.rolling(n).sum().replace(0, np.nan)
            F[f"수급_외국인{n}"] = f.rolling(n).sum() / vs * 100
            F[f"수급_기관{n}"] = i.rolling(n).sum() / vs * 100
            F[f"수급_외국인기관{n}"] = F[f"수급_외국인{n}"] + F[f"수급_기관{n}"]
        F["수급_외국인보유율"] = q["foreignOwnSharesRate"] * 100
        F["수급_외국인보유율변화20"] = q["foreignOwnSharesRate"].diff(20) * 100
        out = out.join(F.reindex(days, method="ffill", tolerance=pd.Timedelta("7D")).set_axis(rows.index))
    return out


def macro_features(weeks: pd.DatetimeIndex) -> pd.DataFrame:
    F = pd.DataFrame(index=weeks)
    for name, key in (("코스피", "KS11"), ("코스닥", "KQ11")):
        x = pd.read_parquet(CACHE / f"f_{key}.parquet")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        x = x[x["Volume"] > 0]
        cf = context_features(x, f"{name}_")
        F = F.join(cf)
    for name, key in (("나스닥", "IXIC"), ("S&P", "GSPC"), ("필라델피아반도체", "SOX"), ("VIX", "VIX"),
                      ("환율", "KRWX"), ("미10년금리", "TNX"), ("유가", "CLF"), ("금", "GCF")):
        s = pd.read_parquet(CACHE / f"m_{key}.parquet")["Close"].dropna()
        # use the last US close strictly before the Korean signal Friday close
        s.index = s.index + pd.Timedelta(days=1)
        wk = s.reindex(weeks, method="ffill")
        F[f"해외_{name}_1주"] = wk.pct_change() * 100
        F[f"해외_{name}_4주"] = wk.pct_change(4) * 100
        if key == "VIX":
            F["해외_VIX"] = wk
    return F


def main():
    u = pd.read_csv(CACHE / "universe.csv", dtype={"code": str})
    u = u[u["industry"] != "기타"]
    codes = u["code"].tolist()
    with Pool(4) as pool:
        res = pool.map(stock_features, codes, chunksize=20)
    T = pd.concat([r for r in res if r is not None], ignore_index=True)
    T = T.merge(u[["code", "name", "industry", "sosok"]].rename(columns={"code": "코드", "name": "종목", "industry": "업종"}), on="코드")
    T["시장"] = T.pop("sosok").map({0: "KOSPI", 1: "KOSDAQ"})
    print("raw hits", len(T), flush=True)

    data = {c: load(c) for c in codes}
    data = {c: d for c, d in data.items() if d is not None}
    panel = {k: pd.DataFrame({c: d[k] for c, d in data.items()}).astype("float32") for k in AGG}
    del data

    weeks = pd.DatetimeIndex(sorted(T["충족주"].unique()))
    allw = pd.date_range("2016-01-08", "2026-12-25", freq="W-FRI")
    ctx = macro_features(allw)
    allc = list(panel["Close"].columns)
    ctx = ctx.join(breadth(allc, panel, "전체_"))
    ctx = ctx.join(context_features(panel_index(allc, panel), "동일가중_"))
    T = T.join(ctx, on="충족주")

    parts = []
    for ind, g in u.groupby("industry"):
        mem = [c for c in g["code"] if c in panel["Close"].columns]
        if len(mem) < 8:
            continue
        F = context_features(panel_index(mem, panel), "업종_").join(breadth(mem, panel, "업종_"))
        F["업종"] = ind
        parts.append(F.rename_axis("충족주").reset_index())
    I = pd.concat(parts)
    I["업종_주수익률순위"] = I.groupby("충족주")["업종_주_수익률"].rank(pct=True)
    I["업종_4주수익률순위"] = I.groupby("충족주")["업종_주_4주수익률"].rank(pct=True)
    I["업종_주pb순위"] = I.groupby("충족주")["업종_주_pb"].rank(pct=True)
    T = T.merge(I, on=["업종", "충족주"], how="left")
    T["상대_주pb차"] = T["주_pb"] - T["업종_주_pb"]
    T["상대_주mfi10차"] = T["주_mfi10"] - T["업종_주_mfi10"]
    T["상대_주수익률차"] = T["주_수익률"] - T["업종_주_수익률"]
    T["상대_4주수익률차"] = T["주_4주수익률"] - T["업종_주_4주수익률"]
    T["상대_시장4주차"] = T["주_4주수익률"] - T["동일가중_주_4주수익률"]

    T["군집_같은주신호수"] = T.groupby("충족주")["코드"].transform("size")
    T["군집_같은업종신호수"] = T.groupby(["충족주", "업종"])["코드"].transform("size")
    T["달력_월"] = T["충족주"].dt.month
    T["달력_월내주차"] = (T["충족주"].dt.day - 1) // 7 + 1
    T["시장_코스닥"] = (T["시장"] == "KOSDAQ").astype(float)

    desc = pd.read_csv(CACHE / "desc.csv", dtype={"Code": str}).set_index("Code")
    T["규모_상장연수"] = (T["충족주"] - pd.to_datetime(T["코드"].map(desc["ListingDate"]))).dt.days / 365.25
    T.to_pickle(CACHE / "hits_base.pkl")
    print("saved base", T.shape)


def theme_features(T: pd.DataFrame) -> pd.DataFrame:
    """Theme momentum from current Naver theme membership (membership is today's, so mildly look-ahead)."""
    th = pd.read_csv(CACHE / "themes.csv", dtype=str)
    closes = {}
    for c in th["code"].unique():
        d = load(c)
        if d is not None:
            closes[c] = d["Close"].resample("W-FRI").last()
    W = pd.DataFrame(closes)
    r1 = (W.pct_change(fill_method=None) * 100).clip(-30, 50)
    r4 = (W.pct_change(4, fill_method=None) * 100).clip(-50, 100)
    t1, t4, tb = {}, {}, {}
    for name, g in th.groupby("theme"):
        mem = [c for c in g["code"] if c in W.columns]
        if len(mem) < 5:
            continue
        t1[name] = r1[mem].mean(axis=1)
        t4[name] = r4[mem].mean(axis=1)
        tb[name] = (r1[mem] >= 10).sum(axis=1) / r1[mem].notna().sum(axis=1)
    t1, t4, tb = pd.DataFrame(t1), pd.DataFrame(t4), pd.DataFrame(tb)
    by = th[th["theme"].isin(t1.columns)].groupby("code")["theme"].apply(list).to_dict()
    rows = []
    for c, wk in zip(T["코드"], T["충족주"]):
        names = by.get(c, [])
        if not names or wk not in t1.index:
            rows.append((0, np.nan, np.nan, np.nan, np.nan))
            continue
        a, b, k = t1.loc[wk, names], t4.loc[wk, names], tb.loc[wk, names]
        rows.append((len(names), a.mean(), a.max(), b.mean(), k.max()))
    return pd.DataFrame(rows, index=T.index, columns=["테마_개수", "테마_1주평균", "테마_1주최고", "테마_4주평균", "테마_급등비율최고"])


DISC_KW = {
    "공시_공급계약": "공급계약|수주",
    "공시_실적": "실적|잠정",
    "공시_자사주": "자기주식",
    "공시_증자CB": "유상증자|전환사채|신주인수권|교환사채",
    "공시_지분변동": "대량보유|소유상황|최대주주",
    "공시_IR": "기업설명회",
    "공시_투자판단": "투자판단|임상|특허|허가",
}


def disclosure_features(T: pd.DataFrame) -> pd.DataFrame:
    D = pd.read_parquet(CACHE / "disc.parquet")
    D["time"] = pd.to_datetime(D["time"])
    g = {c: x for c, x in D.groupby("code")}
    rows = []
    for c, day, nxt in zip(T["코드"], T["신호일"], T["다음주"]):
        x = g.get(c)
        cut = day + pd.Timedelta(hours=15, minutes=30)
        if x is None:
            rows.append({"공시_7일": np.nan})
            continue
        past = x[x["time"] <= cut]
        p7 = past[past["time"] > cut - pd.Timedelta(days=7)]
        p30 = past[past["time"] > cut - pd.Timedelta(days=30)]
        fut = x[(x["time"] > cut) & (x["time"] <= nxt + pd.Timedelta(hours=15, minutes=30))]
        r = {"공시_7일": len(p7), "공시_30일": len(p30), "사후_공시수": len(fut)}
        for k, kw in DISC_KW.items():
            r[k] = float(p30["title"].str.contains(kw).any())
            r["사후_" + k] = float(fut["title"].str.contains(kw).any())
        rows.append(r)
    return pd.DataFrame(rows, index=T.index)


def add_flows():
    T = pd.read_pickle(CACHE / "hits_base.pkl")
    fl = pd.concat([flow_features(c, g) for c, g in T.groupby("코드")])
    T = T.join(fl).join(theme_features(T)).join(disclosure_features(T))
    T.to_pickle(CACHE / "hits_full.pkl")
    print("saved full", T.shape)


if __name__ == "__main__":
    add_flows() if len(sys.argv) > 1 and sys.argv[1] == "flows" else main()
