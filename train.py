"""Reproducible training pipeline for the bankruptcy-risk models.

    python train.py            # full run (~3-5 min): audit, backtest, test, final models
    python train.py --fast     # skips the resampling (SMOTE) study

What it does
1. Audits the old approach (random row split, raw X1..X18, company-level
   label, scale_pos_weight + threshold 0.40) and measures the leakage.
2. Builds the real-world target: bankruptcy within 1, 2, 3 years.
3. Rolling-origin backtest on 2005-2014 (5 periods incl. the 2008 crisis)
   to pick the number of trees and the alarm thresholds, with purged
   training sets (no outcome from the future leaks into training).
4. Untouched out-of-time test on fiscal years 2015-2018.
5. Trains the production models on all data and writes them as XGBoost
   JSON (version-portable, no pickle) plus models/model_card.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import ks_2samp
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             fbeta_score, log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

from bankruptcy.features import (ALL_FEATURES, RAW_COLS, VARIANTS, classic_scores, dynamic_features,
                                 panel_with_lags)
from bankruptcy.labels import OBS_END, add_event_columns, horizon_label, stack_horizons

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "american_bankruptcy_temizlenmis.csv"
OUT = ROOT / "models"
LEGACY = ROOT / "legacy"

HORIZONS = [1, 2, 3]
FOLDS = [2005, 2007, 2009, 2011, 2013]   # each validates fiscal years T and T+1
TEST_FIRST, TEST_LAST = 2015, 2018       # untouched out-of-time test
MAX_ROUNDS = 800
PARAMS = dict(objective="binary:logistic", eval_metric="logloss", eta=0.03, max_depth=4,
              min_child_weight=5, subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
              tree_method="hist", seed=7)
# Economic sign constraints: +1 = higher value can only raise the risk, -1 = only lower it.
MONO_SIGNS = {
    "tl_ta": 1, "cl_ta": 1, "neg_equity": 1, "zmijewski": 1, "ni_neg_two": 1,
    "roa": -1, "ebit_ta": -1, "re_ta": -1, "wc_ta": -1, "mve_tl": -1, "altman_z": -1,
    "altman_z2": -1, "ffo_tl": -1, "mv_ta": -1, "log_mv_real": -1, "mv_change": -1,
    "horizon": 1,
}
# Indicative risk grades on the 1-year PD (approx. long-run default rates by rating).
GRADES = [  # (upper PD bound, grade, Turkish label)
    (0.0010, "AA", "Çok düşük"), (0.0025, "A", "Düşük"), (0.0050, "BBB", "Düşük-orta"),
    (0.0150, "BB", "Orta"), (0.0500, "B", "Yüksek"), (0.1500, "CCC", "Çok yüksek"),
    (1.0001, "CC-C", "Kritik"),
]


# Interpretable ratios checked in the app for values outside the training data
# (typos, unit mix-ups, XBRL mapping errors): range = 0.1 % - 99.9 % quantiles.
RANGE_FEATURES = ["tl_ta", "cl_ta", "ltd_ta", "current_ratio", "wc_ta", "roa", "ebit_ta", "re_ta", "net_margin",
                  "gross_margin", "sales_ta", "dso", "dio", "mv_ta", "log_ta_real", "log_sales_real",
                  "sales_growth", "asset_growth", "mv_change"]


def feature_ranges(F: pd.DataFrame) -> dict:
    q = F[RANGE_FEATURES].quantile([0.001, 0.999])
    return {f: [float(q.loc[0.001, f]), float(q.loc[0.999, f])] for f in RANGE_FEATURES}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
def metrics(y, p, thr=None, probabilities: bool = True) -> dict:
    """Ranking metrics always; calibration metrics only when `p` are probabilities."""
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = {"n": int(len(y)), "events": int(y.sum()), "event_rate": float(y.mean()),
           "auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "ks": float(ks_2samp(p[y == 1], p[y == 0]).statistic)}
    if probabilities:
        out.update(brier=float(brier_score_loss(y, p)),
                   logloss=float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), mean_pd=float(p.mean()))
    out["gini"] = 2 * out["auc"] - 1
    k = max(1, int(round(0.10 * len(p))))
    out["top10_capture"] = float(y[np.argsort(-p)[:k]].sum() / max(y.sum(), 1))
    if thr is not None:
        yp = (p >= thr).astype(int)
        out.update(threshold=float(thr), accuracy=float(accuracy_score(y, yp)),
                   precision=float(precision_score(y, yp, zero_division=0)),
                   recall=float(recall_score(y, yp)), f1=float(f1_score(y, yp)),
                   f2=float(fbeta_score(y, yp, beta=2)), alarms=int(yp.sum()),
                   tp=int((yp & y).sum()), fp=int((yp & (1 - y)).sum()), fn=int(((1 - yp) & y).sum()))
    return out


def best_threshold(y, p, beta=1.0) -> float:
    pr, rc, th = precision_recall_curve(y, p)
    f = (1 + beta**2) * pr * rc / np.maximum(beta**2 * pr + rc, 1e-12)
    return float(th[int(np.nanargmax(f[:-1]))])


def grade_of(pd1: float) -> tuple[str, str]:
    for ub, g, tr in GRADES:
        if pd1 < ub:
            return g, tr
    return GRADES[-1][1], GRADES[-1][2]


def dmatrix(stacked: pd.DataFrame, F: pd.DataFrame, feats: list[str]) -> xgb.DMatrix:
    X = F.loc[stacked["row_id"], feats].reset_index(drop=True)
    X["horizon"] = stacked["horizon"].to_numpy()
    return xgb.DMatrix(X, label=stacked["y"].to_numpy(), feature_names=list(X.columns))


def params_for(feats: list[str]) -> dict:
    cons = [MONO_SIGNS.get(c, 0) for c in feats + ["horizon"]]
    return {**PARAMS, "monotone_constraints": "(" + ",".join(map(str, cons)) + ")"}


# ---------------------------------------------------------------------------
def audit_legacy(d: pd.DataFrame) -> dict:
    """Numbers that explain why the old app/model performed badly."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    X = d[RAW_COLS]
    y = d["failed_company"].to_numpy()
    res = {}
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    res["test_rows_company_seen_in_train"] = float(
        np.isin(d.loc[X_te.index, "company_name"], d.loc[X_tr.index, "company_name"]).mean())
    legacy_model = LEGACY / "champion_xgb_model.pkl"
    if legacy_model.exists():
        import joblib
        model = joblib.load(legacy_model)
        scaler = joblib.load(LEGACY / "scaler.pkl")
        p = model.predict_proba(scaler.transform(X_te))[:, 1]
        res["legacy_random_split_thr040"] = metrics(y_te, p, 0.40)
    old = dict(n_estimators=300, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=42)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    gtr, gte = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, d["company_name"]))
    deep = dict(n_estimators=600, max_depth=8, learning_rate=0.05, random_state=42)
    m = xgb.XGBClassifier(**deep).fit(X_tr, y_tr)
    res["deep_random_split"] = metrics(y_te, m.predict_proba(X_te)[:, 1])
    m = xgb.XGBClassifier(**deep).fit(X.iloc[gtr], y[gtr])
    res["deep_company_grouped_split"] = metrics(y[gte], m.predict_proba(X.iloc[gte])[:, 1])
    m = xgb.XGBClassifier(scale_pos_weight=spw, **old).fit(X.iloc[gtr], y[gtr])
    res["legacy_recipe_company_grouped_thr040"] = metrics(y[gte], m.predict_proba(X.iloc[gte])[:, 1], 0.40)
    return res


def legacy_recipe_oot(d: pd.DataFrame) -> dict:
    """Old recipe trained on fiscal years <= 2014, scored on the 2015-2018 test (1-year target)."""
    tr = d[d["year"] <= TEST_FIRST - 1]
    te = stack_horizons(d, [1], cutoff=OBS_END, fy_min=TEST_FIRST, fy_max=TEST_LAST)
    ytr = tr["failed_company"].to_numpy()
    m = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, eval_metric="logloss",
                          random_state=42, scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum())
    m.fit(tr[RAW_COLS], ytr)
    p = m.predict_proba(d.loc[te["row_id"], RAW_COLS])[:, 1]
    return metrics(te["y"].to_numpy(), p, 0.40)


def resampling_study(d: pd.DataFrame, F: pd.DataFrame) -> dict:
    """Class-imbalance strategies under the same leakage-free protocol (1-year target)."""
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE

    feats = VARIANTS["market_static"]
    tr = stack_horizons(d, [1], cutoff=TEST_FIRST - 1, fy_max=TEST_FIRST - 1)
    te = stack_horizons(d, [1], cutoff=OBS_END, fy_min=TEST_FIRST, fy_max=TEST_LAST)
    Xtr, ytr = F.loc[tr["row_id"], feats].to_numpy(), tr["y"].to_numpy()
    med = np.nanmedian(Xtr, axis=0)
    Xtr_imp = np.where(np.isnan(Xtr), med, Xtr)
    Xte = F.loc[te["row_id"], feats].to_numpy()
    yte = te["y"].to_numpy()
    neg, pos = np.bincount(ytr)
    rounds = 200
    base = {**PARAMS}
    out = {"train_counts": [int(neg), int(pos)], "results": []}

    def fit(name, X, y, extra=None, counts=None):
        bst = xgb.train({**base, **(extra or {})}, xgb.DMatrix(X, label=y), rounds)
        p = bst.predict(xgb.DMatrix(np.where(np.isnan(Xte), med, Xte) if X is not Xtr else Xte))
        r = metrics(yte, p, best_threshold(yte, p))  # threshold at its own optimum: favours each method
        r.update(method=name, counts_after=counts or [int((y == 0).sum()), int((y == 1).sum())])
        out["results"].append(r)
        log(f"  {name:34s} PR-AUC={r['pr_auc']:.3f} AUC={r['auc']:.3f} Brier={r['brier']:.4f} mean PD={r['mean_pd']:.3f}")

    fit("Ağırlıksız (önerilen)", Xtr, ytr)
    fit(f"scale_pos_weight={neg / pos:.0f}", Xtr, ytr, {"scale_pos_weight": neg / pos})
    for name, sampler in [("SMOTE(sampling_strategy='minority')", SMOTE(sampling_strategy="minority", random_state=0)),
                          ("SMOTETomek(sampling_strategy='all')", SMOTETomek(sampling_strategy="all", random_state=0)),
                          ("SMOTETomek(sampling_strategy='minority')", SMOTETomek(sampling_strategy="minority", random_state=0))]:
        Xr, yr = sampler.fit_resample(Xtr_imp, ytr)
        fit(name, Xr, yr)
    return out


# ---------------------------------------------------------------------------
def backtest_variant(d, F, feats) -> dict:
    """Rolling-origin validation. Returns best #rounds and out-of-fold predictions."""
    curves, folds = [], []
    prm = params_for(feats)
    for T in FOLDS:
        tr = stack_horizons(d, HORIZONS, cutoff=T - 1, fy_max=T - 1)
        ev = stack_horizons(d, HORIZONS, cutoff=OBS_END, fy_min=T, fy_max=T + 1)
        dtr, dev = dmatrix(tr, F, feats), dmatrix(ev, F, feats)
        hist: dict = {}
        bst = xgb.train(prm, dtr, MAX_ROUNDS, evals=[(dev, "ev")], evals_result=hist, verbose_eval=False)
        curves.append(hist["ev"]["logloss"])
        folds.append((T, bst, dev, ev))
    best = int(np.argmin(np.mean(curves, axis=0))) + 1
    oof = []
    for T, bst, dev, ev in folds:
        e = ev[["row_id", "year", "horizon", "y"]].copy()
        e["p"] = bst.predict(dev, iteration_range=(0, best))
        e["fold"] = T
        oof.append(e)
    return {"rounds": best, "oof": pd.concat(oof, ignore_index=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the SMOTE / resampling study")
    args = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(exist_ok=True)

    log("Veri yükleniyor ve özellikler hesaplanıyor")
    df = pd.read_csv(DATA, sep=";")
    d = add_event_columns(df)
    prev, has_prev = panel_with_lags(d)
    F = dynamic_features(d, prev, year=d["year"], prev_year=d["year"] - 1)
    # dynamic features only where the company has the previous fiscal year
    card: dict = {"data": {
        "rows": int(len(d)), "companies": int(d["company_name"].nunique()),
        "failed_companies": int(d.loc[d.failed_company == 1, "company_name"].nunique()),
        "years": [int(d.year.min()), int(d.year.max())], "rows_with_prev_year": float(has_prev.mean()),
        "label_constant_within_company": bool((d.groupby("company_name").status_label.nunique() == 1).all()),
        "x9_equals_x16": bool(np.allclose(d.X9, d.X16)),
    }}
    for h in HORIZONS:
        y, _ = horizon_label(d, h)
        known = d["year"] + h <= OBS_END  # complete outcome window, as in stack_horizons
        card["data"][f"event_rate_h{h}"] = float(y[known].mean())

    log("Eski yaklaşımın denetimi (sızıntı ölçümü)")
    card["legacy_audit"] = audit_legacy(d)
    card["legacy_audit"]["legacy_recipe_oot_h1"] = legacy_recipe_oot(d)

    if not args.fast:
        log("Dengesizlik stratejileri karşılaştırması (SMOTE / SMOTETomek / ağırlık)")
        card["resampling_study"] = resampling_study(d, F)

    log("Klasik skorlar (Altman, Zmijewski) - test 2015-2018, 1 yıl")
    cs = classic_scores(d)
    te1 = stack_horizons(d, [1], cutoff=OBS_END, fy_min=TEST_FIRST, fy_max=TEST_LAST)
    baselines = {}
    y_te1 = te1["y"].to_numpy()
    for name, s, cut in [("Altman Z (1968)", -cs["altman_z"], -1.81), ("Altman Z'' (1995)", -cs["altman_z2"], -1.1),
                         ("Zmijewski (1984)", cs["zmijewski_score"], 0.0)]:  # zmijewski score 0 = PD 50 %
        v = s.loc[te1["row_id"]].fillna(s.median()).to_numpy()
        b = {k: metrics(y_te1, v, probabilities=False)[k] for k in ("auc", "pr_auc", "ks", "top10_capture")}
        flag = v > cut  # textbook "distress zone"
        b.update(flag_rate=float(flag.mean()), recall=float(flag[y_te1 == 1].mean()),
                 precision=float(y_te1[flag].mean()) if flag.any() else 0.0)
        baselines[name] = b
    card["baselines_test_h1"] = baselines

    card["variants"] = {}
    for vname, feats in VARIANTS.items():
        log(f"[{vname}] backtest 2005-2014 ({len(feats)} özellik)")
        bt = backtest_variant(d, F, feats)
        oof = bt["oof"]
        v = {"features": feats, "rounds": bt["rounds"], "backtest": {}, "thresholds": {}}
        for h in HORIZONS:
            o = oof[oof.horizon == h]
            v["backtest"][f"h{h}"] = metrics(o.y, o.p)
            v["thresholds"][f"h{h}"] = {"f1": best_threshold(o.y, o.p, 1.0), "f2": best_threshold(o.y, o.p, 2.0)}
        o1 = oof[oof.horizon == 1]
        v["backtest_by_period"] = [
            {"period": f"{T}-{T + 1}", **{k: metrics(g.y, g.p)[k] for k in ("events", "auc", "pr_auc", "top10_capture")}}
            for T, g in o1.groupby("fold")]

        log(f"[{vname}] zaman-dışı test 2015-2018")
        tr = stack_horizons(d, HORIZONS, cutoff=TEST_FIRST - 1, fy_max=TEST_FIRST - 1)
        te = stack_horizons(d, HORIZONS, cutoff=OBS_END, fy_min=TEST_FIRST, fy_max=TEST_LAST)
        bst = xgb.train(params_for(feats), dmatrix(tr, F, feats), bt["rounds"])
        te = te.assign(p=bst.predict(dmatrix(te, F, feats)))
        v["test"] = {}
        for h in HORIZONS:
            g = te[te.horizon == h]
            v["test"][f"h{h}"] = metrics(g.y, g.p, v["thresholds"][f"h{h}"]["f1"])
            v["test"][f"h{h}"]["at_f2_threshold"] = metrics(g.y, g.p, v["thresholds"][f"h{h}"]["f2"])
        g = te[te.horizon == 1]
        rng = np.random.default_rng(0)  # 95 % bootstrap intervals (1-year horizon)
        yb, pb = g.y.to_numpy(), g.p.to_numpy()
        boots = []
        for _ in range(500):
            i = rng.integers(0, len(yb), len(yb))
            if yb[i].sum() > 0:
                boots.append((roc_auc_score(yb[i], pb[i]), average_precision_score(yb[i], pb[i])))
        boots = np.array(boots)
        v["test"]["h1"]["auc_ci95"] = np.percentile(boots[:, 0], [2.5, 97.5]).round(4).tolist()
        v["test"]["h1"]["pr_auc_ci95"] = np.percentile(boots[:, 1], [2.5, 97.5]).round(4).tolist()
        if vname == "market_dynamic" or vname == "market_static":
            fpr, tpr, _ = roc_curve(g.y, g.p)
            pr, rc, _ = precision_recall_curve(g.y, g.p)
            idx = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
            jdx = np.unique(np.linspace(0, len(pr) - 1, 120).astype(int))
            q = pd.qcut(g.p.rank(method="first"), 10, labels=False)
            calib = g.assign(bin=q).groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
            bands = g.assign(grade=[grade_of(x)[0] for x in g.p]).groupby("grade").agg(
                n=("y", "size"), events=("y", "sum"), realized=("y", "mean"), mean_pd=("p", "mean"))
            bands = bands.reindex([gr for _, gr, _ in GRADES]).dropna(how="all").reset_index()
            v["test_curves_h1"] = {
                "roc": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
                "pr": {"recall": rc[jdx].round(4).tolist(), "precision": pr[jdx].round(4).tolist()},
                "calibration": calib.round(5).reset_index(drop=True).to_dict(orient="list"),
                "grades": bands.round(5).to_dict(orient="list"),
            }
        card["variants"][vname] = v
        t = v["test"]["h1"]
        log(f"[{vname}] test h1: AUC={t['auc']:.3f} PR-AUC={t['pr_auc']:.3f} Brier={t['brier']:.4f} "
            f"KS={t['ks']:.3f} top10%={t['top10_capture']:.2f}")

    # Use the dynamic model only where it beat its static twin in the backtest.
    card["variant_map"] = {}
    for kind in ("market", "book"):
        dyn, sta = card["variants"][f"{kind}_dynamic"], card["variants"][f"{kind}_static"]
        better = dyn["backtest"]["h1"]["pr_auc"] + dyn["backtest"]["h3"]["pr_auc"] >= \
            sta["backtest"]["h1"]["pr_auc"] + sta["backtest"]["h3"]["pr_auc"]
        card["variant_map"][f"{kind}_dynamic"] = f"{kind}_dynamic" if better else f"{kind}_static"
        card["variant_map"][f"{kind}_static"] = f"{kind}_static"

    log("Üretim modelleri tüm veriyle eğitiliyor")
    full = stack_horizons(d, HORIZONS, cutoff=OBS_END)
    scale = len(full) / len(stack_horizons(d, HORIZONS, cutoff=FOLDS[-1] - 1, fy_max=FOLDS[-1] - 1))
    for vname, feats in VARIANTS.items():
        v = card["variants"][vname]
        n_final = int(round(v["rounds"] * min(1.5, max(1.0, scale ** 0.5))))
        bst = xgb.train(params_for(feats), dmatrix(full, F, feats), n_final)
        bst.save_model(OUT / f"{vname}.json")
        v["final_rounds"] = n_final
        gain = bst.get_score(importance_type="gain")
        tot = sum(gain.values())
        v["importance"] = dict(sorted(((k, val / tot) for k, val in gain.items()), key=lambda kv: -kv[1]))
        if vname == "market_static":
            recent = d[(d.year >= TEST_FIRST)]
            X = F.loc[recent.index, feats].copy()
            X["horizon"] = 1
            p = bst.predict(xgb.DMatrix(X, feature_names=list(X.columns)))
            card["pd_percentiles_h1"] = np.percentile(p, np.arange(0, 101)).round(6).tolist()

    # Ratio benchmarks: healthy companies vs. the last statement before a filing.
    fin = d.copy()
    healthy = (fin.failed_company == 0)
    distress = (fin.failed_company == 1) & (fin.years_to_bk == 1)
    bench = {}
    for f in ALL_FEATURES:
        bench[f] = {"healthy_median": float(F.loc[healthy, f].median()),
                    "distress_median": float(F.loc[distress, f].median()),
                    "healthy_p25": float(F.loc[healthy, f].quantile(0.25)),
                    "healthy_p75": float(F.loc[healthy, f].quantile(0.75))}
    card["benchmarks"] = bench
    card["feature_ranges"] = feature_ranges(F)
    card["grades"] = [{"upper_pd": ub, "grade": g, "label": tr} for ub, g, tr in GRADES]
    card["horizons"] = HORIZONS
    card["params"] = PARAMS
    card["mono_signs"] = MONO_SIGNS
    card["protocol"] = {"folds": [f"{T}-{T + 1}" for T in FOLDS], "test": f"{TEST_FIRST}-{TEST_LAST}",
                        "obs_end": OBS_END}
    card["versions"] = {"python": platform.python_version(), "xgboost": xgb.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__}
    card["trained_at"] = time.strftime("%Y-%m-%d %H:%M")
    (OUT / "model_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False, default=float),
                                         encoding="utf-8")
    log(f"Bitti: {time.time() - t0:.0f} sn. Modeller -> {OUT}")


if __name__ == "__main__":
    main()
