#!/usr/bin/env python3
"""Scan the user's current rules and record outcomes over the next five sessions.

Weekly MFI(10) only needs to rise. Monthly %b and MFI(6) use the in-progress
monthly bar as of the signal day. Daily BW(3) <= 20, weekly BW(20) >= 55.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.build_up10_features import CACHE, bars, bw, load, mfi, pb  # noqa: E402

START, END = pd.Timestamp("2020-01-01"), pd.Timestamp("2026-12-25")
KS = (3, 5, 10, 15, 20)


def bwn(a, k):
    x = a[-k:]
    return 400 * x.std() / x.mean()


def mfi_last(h, l, c, v, k=6):
    tp = (h + l + c)[-(k + 1):] / 3
    flow = tp[1:] * v[-k:]
    d = np.diff(tp)
    pos, neg = flow[d > 0].sum(), flow[d < 0].sum()
    return 100.0 if neg == 0 else 100 * pos / (pos + neg)


def pb_last(a):
    x = a[-20:]
    s = x.std()
    return (x[-1] - (x.mean() - 2 * s)) / (4 * s) if s > 0 else np.nan


def scan(code):
    d = load(code)
    if d is None:
        return []
    w, m = bars(d, "W-FRI"), bars(d, "ME")
    if len(w) < 30 or len(m) < 22:
        return []
    wpb, wm6, wm10, wb3 = pb(w.Close).values, mfi(w, 6).values, mfi(w, 10).values, bw(w.Close, 3).values
    wb20 = bw(w.Close, 20).values
    mpb = pb(m.Close).values
    dc, dh, dl, dv = (d[k].values.astype(float) for k in ("Close", "High", "Low", "Volume"))
    db3 = bw(d.Close, 3).values
    dpos = d.index.searchsorted(w.index, side="right") - 1
    dmon = d.index.to_period("M")
    mmon = m.index.to_period("M")
    mh, ml, mc, mv = (m[k].values.astype(float) for k in ("High", "Low", "Close", "Volume"))
    wc = w.Close.values
    out = []
    for i in range(21, len(w) - 1):
        wk = w.index[i]
        if wk < START or wk > END or (w.index[i + 1] - wk).days != 7:
            continue
        p = dpos[i]
        if p < 130 or not (db3[p] <= 20 and wb20[i] >= 55 and wm6[i] <= 45 and wm10[i] > wm10[i - 1]
                           and 0.15 <= wpb[i] <= 0.30 and wpb[i] > wpb[i - 1] and wb3[i] <= 15):
            continue
        if (dv[p - 19:p + 2] <= 0).any():
            continue
        j = mmon.get_loc(dmon[p])
        if j < 20:
            continue
        s0 = dmon.searchsorted(dmon[p])
        H = np.append(mh[j - 10:j], dh[s0:p + 1].max())
        L = np.append(ml[j - 10:j], dl[s0:p + 1].min())
        V = np.append(mv[j - 10:j], dv[s0:p + 1].sum())
        C = np.append(mc[j - 20:j], dc[p])
        mp = pb_last(C)
        if not (mp <= 0.45 and mp > mpb[j - 1]):
            continue
        mm6 = mfi_last(H, L, C[-11:], V)
        if mm6 > 40:
            continue
        q = dpos[i + 1]
        cur = dc[p]
        r = dict(code=code, wk=wk, dpb=pb_last(dc[:p + 1]), wpb=wpb[i], wpb_d=wpb[i] - wpb[i - 1], wm6=wm6[i],
                 wm10=wm10[i], wm10_d=wm10[i] - wm10[i - 1], mpb=mp, mpb_d=mp - mpb[j - 1], mm6=mm6,
                 off=(cur / dh[max(0, p - 249):p + 1].max() - 1) * 100,
                 ret60=(cur / dc[p - 60] - 1) * 100, ret5=(cur / dc[p - 5] - 1) * 100,
                 vol60=np.std(np.diff(dc[p - 60:p + 1]) / dc[p - 60:p], ddof=1) * 100,
                 bounce=(cur / dl[p - 19:p + 1].min() - 1) * 100,
                 val=(dc[p - 19:p + 1] * dv[p - 19:p + 1]).mean() / 1e8,
                 vr=dv[p - 4:p + 1].mean() / dv[p - 59:p + 1].mean(),
                 close=(dc[q] / cur - 1) * 100, high=(dh[p + 1:q + 1].max() / cur - 1) * 100,
                 low=(dl[p + 1:q + 1].min() / cur - 1) * 100,
                 maxc=(dc[p + 1:q + 1].max() / cur - 1) * 100)
        for tf, a in (("d", dc[:p + 1]), ("w", wc[:i + 1]), ("m", C)):
            for k in KS:
                r[f"{tf}{k}"] = bwn(a, k)
            r[f"{tf}r"] = r[f"{tf}3"] / r[f"{tf}20"]
        out.append(r)
    return out


if __name__ == "__main__":
    u = pd.read_csv(CACHE / "universe.csv", dtype={"code": str})
    u = u[u.industry != "기타"]
    with Pool(4) as pool:
        rows = [r for x in pool.map(scan, u.code.tolist(), chunksize=20) for r in x]
    T = pd.DataFrame(rows).merge(u[["code", "name", "industry", "sosok"]], on="code")
    T.to_pickle(CACHE / "current_hits.pkl")
    print(len(T))
