#!/usr/bin/env python3
"""Follow-up tables: upside vs downside, simple baselines, and combined filters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backtest.analyze_up10_vs_le5 import CACHE, OUT, family, features, models, score  # noqa: E402


def outcome(g: pd.DataFrame) -> pd.Series:
    s = g["다음주종가pct"]
    return pd.Series({
        "n": len(g), "주수": g["충족주"].nunique(),
        "다음주10이상": (s >= 10).mean() * 100, "다음주-5이하": (s <= -5).mean() * 100,
        "평균": s.mean(), "중앙": s.median(), "승률": (s > 0).mean() * 100,
        "다음주고가10이상": (g["다음주고가pct"] >= 10).mean() * 100,
        "다음날10이상": (g["다음날종가pct"] >= 10).mean() * 100,
        "다음날고가10이상": (g["다음날고가pct"] >= 10).mean() * 100,
    })


def main():
    T = pd.read_pickle(CACHE / "hits_scored.pkl").drop(columns="예측점수")
    cols = features(T)
    yr = T["충족주"].dt.year
    r = T["다음주종가pct"]

    rows = []
    for c in cols:
        x = T[[c, "다음주종가pct"]].dropna()
        y = x["다음주종가pct"]
        up, dn, pos = (roc_auc_score(m, x[c]) for m in (y >= 10, y <= -5, y > 0))
        rows.append(dict(지표=c, 분류=family(c), 급등AUC=up, 급락AUC=dn, 상승AUC=pos, 방향성=up - dn))
    pd.DataFrame(rows).sort_values("방향성", key=abs, ascending=False).to_csv(
        OUT / "up10_vs_le5_direction.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    S = T[(r >= 10) | (r <= 5)].copy()
    S["y"] = (S["다음주종가pct"] >= 10).astype(int)
    sy = S["충족주"].dt.year
    base = {"60일 변동성만": ["일_변동성60"], "변동성+월BW3": ["일_변동성60", "월_bw3"],
            "변동성+월BW3+시장폭": ["일_변동성60", "월_bw3", "전체_상승종목비율"], "전체 지표": cols}
    rows = []
    for name, cc in base.items():
        for Y in (2023, 2024, 2025, 2026):
            tr, te = S[sy < Y], S[sy == Y]
            m = models()["로지스틱(L2)"].fit(tr[cc], tr["y"])
            rows.append(dict(입력=name, 검증연도=Y, AUC=roc_auc_score(te["y"], score(m, te[cc]))))
    pd.DataFrame(rows).to_csv(OUT / "up10_vs_le5_baselines.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    T["예측점수"] = np.nan
    for Y in (2023, 2024, 2025, 2026):
        tr, te = S[sy < Y], yr == Y
        ps = [pd.Series(score(m.fit(tr[cols], tr["y"]), T.loc[te, cols])).rank(pct=True).values for m in models().values()]
        T.loc[te, "예측점수"] = np.mean(ps, axis=0)
    T["예측분위"] = T.groupby(yr)["예측점수"].transform(lambda s: pd.qcut(s, 5, labels=False) + 1 if s.notna().any() else s)

    T["월BW3_30초과"] = T["월_bw3"] > 30
    T["변동성60_2.4초과"] = T["일_변동성60"] > 2.4
    T["시장상승종목_50초과"] = T["전체_상승종목비율"] > 0.5
    parts = [T.groupby(["월BW3_30초과", "변동성60_2.4초과", "시장상승종목_50초과"]).apply(outcome).reset_index().assign(표="조합"),
             T.groupby("예측분위").apply(outcome).reset_index().assign(표="검증예측분위")]
    for c in ("일_변동성60", "일_60일수익률", "월_bw3", "규모_회전율20", "일_bw3", "월_mfi6", "전체_상승종목비율", "업종_주_수익률", "테마_1주최고"):
        q = T.groupby(pd.qcut(T[c], 5, duplicates="drop"), observed=True).apply(outcome).reset_index()
        q = q.rename(columns={c: "구간"}).assign(표=c)
        q["구간"] = q["구간"].astype(str)
        parts.append(q)
    pd.concat(parts).to_csv(OUT / "up10_vs_le5_groups.csv", index=False, encoding="utf-8-sig", float_format="%.2f")

    keep = ["시장", "종목", "코드", "업종", "충족주", "당주종가", "다음주시가pct", "다음날종가pct", "다음날고가pct",
            "다음주종가pct", "다음주고가pct", "다음주저가pct", "예측점수"] + cols + [c for c in T.columns if "사후" in c]
    T[keep].to_csv(OUT / "up10_vs_le5_hits.csv.gz", index=False, encoding="utf-8-sig", float_format="%.5g")


if __name__ == "__main__":
    main()
