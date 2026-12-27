#!/usr/bin/env python3
"""Compare condition hits that rose >= 10% with those that returned <= 5%."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "results"
CACHE = Path("/tmp/krx")

TARGETS = {
    "다음주종가": "다음주종가pct",
    "다음날종가": "다음날종가pct",
    "다음주고가": "다음주고가pct",
    "다음날고가": "다음날고가pct",
}
PREFIX = ("일_", "주_", "월_", "업종_", "상대_", "코스피_", "코스닥_", "전체_", "동일가중_", "해외_",
          "군집_", "달력_", "시장_", "규모_", "수급_", "테마_", "공시_")


def family(c: str) -> str:
    p = c.split("_")[0]
    if p in ("일", "주", "월"):
        return "종목 " + {"일": "일봉", "주": "주봉", "월": "월봉"}[p]
    if p in ("업종", "상대"):
        return "업종"
    if p in ("코스피", "코스닥", "전체", "동일가중", "해외", "군집", "달력", "시장"):
        return "시장·거시"
    return p


def clean(T: pd.DataFrame) -> pd.DataFrame:
    ok = ((T["신호일거래량"] > 0) & (T["일_무거래일20"] == 0) & (T["다음날거래량"] > 0) & (T["다음주거래량"] > 0)
          & ((T["다음주"] - T["충족주"]).dt.days == 7))
    T = T[ok].copy()
    T = T.replace([np.inf, -np.inf], np.nan)
    return T.sort_values("충족주").reset_index(drop=True)


def features(T: pd.DataFrame) -> list[str]:
    cols = [c for c in T.columns if c.startswith(PREFIX) and "사후" not in c and c != "일_무거래일20"]
    return [c for c in cols if T[c].notna().mean() > 0.5 and T[c].nunique() > 1]


def auc(y, x):
    m = ~np.isnan(x)
    if m.sum() < 30 or y[m].sum() < 5:
        return np.nan
    return roc_auc_score(y[m], x[m])


def within_week_auc(S: pd.DataFrame, c: str) -> float:
    """Probability that a winner ranks above a loser in the same signal week."""
    num = den = 0.0
    for _, g in S[["충족주", "y", c]].dropna().groupby("충족주"):
        a, b = g.loc[g.y == 1, c].values, g.loc[g.y == 0, c].values
        if len(a) and len(b):
            diff = a[:, None] - b[None, :]
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += diff.size
    return num / den if den else np.nan


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def univariate(S: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    y = S["y"].values
    yr = S["충족주"].dt.year.values
    rows = []
    for c in cols:
        x = S[c].values.astype(float)
        a, b = x[(y == 1) & ~np.isnan(x)], x[(y == 0) & ~np.isnan(x)]
        if len(a) < 8:
            continue
        p = stats.mannwhitneyu(a, b).pvalue
        rows.append(dict(지표=c, 분류=family(c), AUC=auc(y, x), p값=p,
                         급등중앙값=np.median(a), 저조중앙값=np.median(b), 급등평균=a.mean(), 저조평균=b.mean(),
                         AUC_2020_23=auc(y[yr <= 2023], x[yr <= 2023]),
                         AUC_2024_25=auc(y[(yr >= 2024) & (yr <= 2025)], x[(yr >= 2024) & (yr <= 2025)]),
                         AUC_2026=auc(y[yr == 2026], x[yr == 2026])))
    U = pd.DataFrame(rows)
    U["q값"] = bh(U["p값"])
    U["강도"] = (U["AUC"] - 0.5).abs()
    U = U.sort_values("강도", ascending=False).reset_index(drop=True)
    U["같은주내AUC"] = np.nan
    for i in range(min(60, len(U))):
        U.loc[i, "같은주내AUC"] = within_week_auc(S, U.loc[i, "지표"])
    per = U[["AUC_2020_23", "AUC_2024_25", "AUC_2026"]].sub(0.5)
    U["기간일관"] = (np.sign(per).eq(np.sign(U["AUC"] - 0.5), axis=0)).all(axis=1)
    return U


def models():
    prep = lambda: [SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, output_distribution="normal")]
    return {
        "로지스틱(L2)": make_pipeline(*prep(), LogisticRegression(C=0.02, class_weight="balanced", max_iter=2000)),
        "로지스틱(L1)": make_pipeline(*prep(), LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.05, class_weight="balanced")),
        "랜덤포레스트": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=15, max_features=0.3, class_weight="balanced_subsample", n_jobs=4, random_state=0)),
        "엑스트라트리": make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=15, max_features=0.3, class_weight="balanced", n_jobs=4, random_state=0)),
        "그래디언트부스팅": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=30,
                                                     l2_regularization=1.0, class_weight="balanced", random_state=0),
        "SVM(RBF)": make_pipeline(*prep(), SVC(C=0.5, class_weight="balanced")),
    }


def score(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def walk_forward(S: pd.DataFrame, cols: list[str], years=(2023, 2024, 2025, 2026)):
    yr = S["충족주"].dt.year
    preds = {}
    for name in models():
        p = pd.Series(np.nan, index=S.index)
        for Y in years:
            tr, te = yr < Y, yr == Y
            m = models()[name].fit(S.loc[tr, cols], S.loc[tr, "y"])
            s = pd.Series(score(m, S.loc[te, cols]), index=S.index[te])
            p[te] = s.rank(pct=True)
        preds[name] = p
    P = pd.DataFrame(preds)
    P["앙상블"] = P.mean(axis=1)
    return P.dropna()


def evaluate(S, P):
    y = S.loc[P.index, "y"]
    yr = S.loc[P.index, "충족주"].dt.year
    rows = []
    for c in P:
        top = P[c].groupby(yr).rank(pct=True) > 0.8
        r = dict(모델=c, AUC=roc_auc_score(y, P[c]), AP=average_precision_score(y, P[c]), 기저율=y.mean(),
                 상위20적중=y[top].mean(), 하위20적중=y[P[c].groupby(yr).rank(pct=True) <= 0.2].mean())
        for Y in sorted(yr.unique()):
            r[f"AUC_{Y}"] = roc_auc_score(y[yr == Y], P.loc[yr == Y, c])
        tmp = S.loc[P.index, ["충족주", "y"]].assign(s=P[c])
        r["같은주내AUC"] = within_week_auc(tmp, "s")
        rows.append(r)
    return pd.DataFrame(rows)


def family_ablation(S, cols):
    fams = sorted({family(c) for c in cols})
    rows = []
    yr = S["충족주"].dt.year
    for f in fams:
        for mode in ("단독", "제외"):
            cc = [c for c in cols if (family(c) == f) == (mode == "단독")]
            ps = []
            for Y in (2023, 2024, 2025, 2026):
                tr, te = yr < Y, yr == Y
                m = models()["로지스틱(L2)"].fit(S.loc[tr, cc], S.loc[tr, "y"])
                ps.append(roc_auc_score(S.loc[te, "y"], score(m, S.loc[te, cc])))
            rows.append(dict(분류=f, 방식=mode, 지표수=len(cc), 평균AUC=np.mean(ps)))
    return pd.DataFrame(rows)


def quintiles(S, c):
    q = pd.qcut(S[c], 5, duplicates="drop")
    g = S.groupby(q, observed=True)
    return pd.DataFrame({"지표": c, "구간": g.size().index.astype(str), "n": g.size().values,
                         "급등비율": g["y"].mean().values * 100})


def main():
    T = clean(pd.read_pickle(CACHE / "hits_full.pkl"))
    cols = features(T)
    print("hits", len(T), "features", len(cols))
    summary = {"hits": len(T), "features": len(cols)}
    allU, allE, allQ, allA = [], [], [], []
    for tname, tcol in TARGETS.items():
        S = T[(T[tcol] >= 10) | (T[tcol] <= 5)].copy()
        S["y"] = (S[tcol] >= 10).astype(int)
        print(tname, S.y.sum(), len(S), flush=True)
        U = univariate(S, cols)
        U.insert(0, "대상", tname)
        allU.append(U)
        summary[tname] = {"급등": int(S.y.sum()), "저조": int((S.y == 0).sum())}
        for c in U["지표"].head(15):
            allQ.append(quintiles(S, c).assign(대상=tname))
        if S.y.sum() < 30:
            continue
        P = walk_forward(S, cols)
        E = evaluate(S, P)
        E.insert(0, "대상", tname)
        allE.append(E)
        print(E.round(3).to_string(), flush=True)
        if tname == "다음주종가":
            A = family_ablation(S, cols)
            allA.append(A)
            print(A.round(3).to_string())
            T.loc[P.index, "예측점수"] = P["앙상블"]
            # simple tree on top consistent features
            top = U[U["기간일관"]]["지표"].head(12).tolist()
            X = S[top].fillna(S[top].median())
            tr = DecisionTreeClassifier(max_depth=2, min_samples_leaf=120, random_state=0).fit(X, S["y"])
            print(export_text(tr, feature_names=top))
            S["leaf"] = tr.apply(X)
            print(S.groupby("leaf")["y"].agg(["size", "mean"]))
    pd.concat(allU).to_csv(OUT / "up10_vs_le5_univariate.csv", index=False, encoding="utf-8-sig", float_format="%.4g")
    pd.concat(allE).to_csv(OUT / "up10_vs_le5_models.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.concat(allQ).to_csv(OUT / "up10_vs_le5_quintiles.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
    pd.concat(allA).to_csv(OUT / "up10_vs_le5_family_ablation.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    (OUT / "up10_vs_le5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    T.to_pickle(CACHE / "hits_scored.pkl")


if __name__ == "__main__":
    main()
