"""Full performance evaluation of the app on the untouched 2015-2018 test.

    python full_evaluation.py            # -> reports/full_evaluation.json  (~3 min, network only for the SEC timing)

The model is re-created exactly as in train.py (fiscal years <= 2014, purged, rounds and thresholds from the
2005-2014 backtest) and every test row is routed like the app routes a company: the trend (dynamic) model when the
previous fiscal year is available, the static model otherwise.

 1  reproducibility          re-trained models give the model card's test AUC
 2  app performance          discrimination, calibration and classification metrics for 1/2/3-year horizons,
                             with stratified bootstrap 95 % intervals
 3  operating points         recall / precision when a fixed share of companies is flagged
 4  baselines + significance naive model, Altman Z / Z'' / Zmijewski, the old app recipe and a logistic regression
                             on the same ratios; DeLong test for AUC, paired bootstrap for PR-AUC
 5  subgroups                year, company size, profit / loss, with / without previous year
 6  horizon consistency      PD(1y) <= PD(2y) <= PD(3y) for every company
 7  train / serve skew       the app's feature pipeline reproduces the training features exactly
 8  stability                5 extra random seeds; learning curve (share of training companies); ablation
 9  speed                    model load, single / batch prediction, explanation, live SEC download
10  recalibration experiment Platt scaling fitted on the 2005-2014 backtest only, judged on the test
11  stress scenarios         every preset (and debt alone) on 3,000 real 2015-2018 company-years
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from scipy.stats import chi2, norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, cohen_kappa_score, log_loss,
                             matthews_corrcoef, roc_auc_score)

import train
from bankruptcy import sec_edgar as sec
from bankruptcy.features import (RAW_COLS, VARIANTS, choose_variant, classic_scores, dynamic_features,
                                 panel_with_lags)
from bankruptcy.labels import OBS_END, add_event_columns, stack_horizons
from bankruptcy.model import RiskModel
from bankruptcy.scenario import PRESETS, apply_scenario
from bankruptcy.features import INPUT_COLS

ROOT = Path(__file__).resolve().parent
B = 1000            # bootstrap replications
SEEDS = [1, 2, 3, 4, 5]
rng = np.random.default_rng(0)


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# --- metrics -----------------------------------------------------------------
def classification(y, p, thr) -> dict:
    y = np.asarray(y).astype(int)
    a = (np.asarray(p) >= np.asarray(thr)).astype(int)
    tp, fp = int((a & y).sum()), int((a & (1 - y)).sum())
    fn, tn = int(((1 - a) & y).sum()), int(((1 - a) & (1 - y)).sum())
    prec = tp / max(tp + fp, 1)
    rec, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    f = lambda b: (1 + b * b) * prec * rec / max(b * b * prec + rec, 1e-12)  # noqa: E731
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "alarm_rate": r4(a.mean()), "accuracy": r4((tp + tn) / len(y)),
            "balanced_accuracy": r4((rec + spec) / 2), "precision": r4(prec), "recall": r4(rec),
            "specificity": r4(spec), "npv": r4(tn / max(tn + fn, 1)), "f1": r4(f(1)), "f2": r4(f(2)),
            "mcc": r4(matthews_corrcoef(y, a)), "cohen_kappa": r4(cohen_kappa_score(y, a)),
            "lift": r4(prec / y.mean())}


def calibration(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    base = y.mean()
    brier = brier_score_loss(y, p)
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False).to_numpy()
    ece, hl = 0.0, 0.0
    for b in range(10):
        m = q == b
        o, e, n = y[m].sum(), p[m].sum(), m.sum()
        ece += n / len(y) * abs(o / n - e / n)
        hl += (o - e) ** 2 / max(e * (1 - e / n), 1e-12)
    lp = np.log(p / (1 - p))
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return {"brier": r4(brier), "brier_skill": r4(1 - brier / (base * (1 - base))),
            "log_loss": r4(log_loss(y, p)), "mean_pd": r4(p.mean()), "event_rate": r4(base),
            "observed_to_expected": r4(y.sum() / p.sum()), "ece": round(float(ece), 5),
            "calibration_slope": r4(lr.coef_[0][0]), "calibration_intercept": r4(lr.intercept_[0]),
            "hosmer_lemeshow_chi2": r4(hl), "hosmer_lemeshow_p": r4(chi2.sf(hl, 8))}


def ranking(y, p) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    order = np.argsort(-p)
    out = {"n": int(len(y)), "events": int(y.sum()), "auc": r4(roc_auc_score(y, p)),
           "pr_auc": r4(average_precision_score(y, p))}
    out["gini"] = r4(2 * out["auc"] - 1)
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    grid = np.unique(p)
    out["ks"] = r4(np.max(np.abs(np.searchsorted(pos, grid, "right") / len(pos)
                                 - np.searchsorted(neg, grid, "right") / len(neg))))
    for share in (0.01, 0.02, 0.05, 0.10, 0.20):
        k = max(1, int(round(share * len(p))))
        hit = y[order[:k]].sum()
        out[f"top{int(share * 100)}pct"] = {"recall": r4(hit / y.sum()), "precision": r4(hit / k),
                                             "lift": r4(hit / k / y.mean())}
    return out


def strat_boot_idx(y):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(B):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(y, p, thr) -> dict:
    y, p, thr = np.asarray(y).astype(int), np.asarray(p, float), np.broadcast_to(np.asarray(thr, float), len(y))
    rows = []
    for i in strat_boot_idx(y):
        yi, pi = y[i], p[i]
        a = pi >= thr[i]
        tp = (a & (yi == 1)).sum()
        prec, rec = tp / max(a.sum(), 1), tp / max(yi.sum(), 1)
        rows.append((roc_auc_score(yi, pi), average_precision_score(yi, pi), brier_score_loss(yi, pi), rec, prec,
                     2 * prec * rec / max(prec + rec, 1e-12)))
    a = np.percentile(np.array(rows), [2.5, 97.5], axis=0).T
    return {k: [r4(lo), r4(hi)] for k, (lo, hi) in zip(("auc", "pr_auc", "brier", "recall", "precision", "f1"), a)}


def _midrank(x):
    j = np.argsort(x, kind="mergesort")
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong(y, p1, p2) -> dict:
    """DeLong et al. (1988) test for two correlated ROC curves (fast version of Sun & Xu, 2014)."""
    y = np.asarray(y).astype(bool)
    preds = np.vstack([p1, p2]).astype(float)
    pos, neg = preds[:, y], preds[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1])
    return {"auc_app": r4(aucs[0]), "auc_other": r4(aucs[1]), "diff": r4(diff),
            "ci95": [r4(diff - 1.96 * se), r4(diff + 1.96 * se)], "z": round(float(diff / se), 2),
            "p_value": float(f"{2 * norm.sf(abs(diff / se)):.2e}")}


def paired_pr_boot(y, p1, p2) -> dict:
    y = np.asarray(y).astype(int)
    diffs = np.array([average_precision_score(y[i], p1[i]) - average_precision_score(y[i], p2[i])
                      for i in strat_boot_idx(y)])
    d0 = average_precision_score(y, p1) - average_precision_score(y, p2)
    p = max(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1 / B)
    return {"diff": r4(d0), "ci95": [r4(np.percentile(diffs, 2.5)), r4(np.percentile(diffs, 97.5))],
            "p_value": float(f"{p:.3g}")}


def subgroup(g: pd.DataFrame) -> dict:
    out = {"n": int(len(g)), "events": int(g.y.sum()), "event_rate": r4(g.y.mean()), "mean_pd": r4(g.p.mean())}
    if g.y.sum() >= 5 and g.y.sum() < len(g):
        out.update(auc=r4(roc_auc_score(g.y, g.p)), pr_auc=r4(average_precision_score(g.y, g.p)))
    a = g.p >= g.thr
    out.update(alarm_rate=r4(a.mean()), recall=r4((a & (g.y == 1)).sum() / max(g.y.sum(), 1)),
               precision=r4((a & (g.y == 1)).sum() / max(a.sum(), 1)))
    return out


# -----------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    card = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
    d = add_event_columns(pd.read_csv(train.DATA, sep=";"))
    prev, has_prev = panel_with_lags(d)
    F = dynamic_features(d, prev, year=d["year"], prev_year=d["year"] - 1)
    tr = stack_horizons(d, train.HORIZONS, cutoff=train.TEST_FIRST - 1, fy_max=train.TEST_FIRST - 1)
    te = stack_horizons(d, train.HORIZONS, cutoff=OBS_END, fy_min=train.TEST_FIRST, fy_max=train.TEST_LAST)
    out: dict = {"protocol": "train FY<=2014 (purged) -> test FY2015-2018; rows routed like the app",
                 "test_rows": {f"h{h}": int((te.horizon == h).sum()) for h in train.HORIZONS}}

    # 1 reproducibility + per-variant predictions
    boosters, repro = {}, {}
    for v, feats in VARIANTS.items():
        bst = xgb.train(train.params_for(feats), train.dmatrix(tr, F, feats), card["variants"][v]["rounds"])
        boosters[v] = bst
        te[f"p_{v}"] = bst.predict(train.dmatrix(te, F, feats))
        g = te[te.horizon == 1]
        auc = roc_auc_score(g.y, g[f"p_{v}"])
        repro[v] = {"card_auc": r4(card["variants"][v]["test"]["h1"]["auc"]), "rerun_auc": r4(auc),
                    "identical": bool(abs(auc - card["variants"][v]["test"]["h1"]["auc"]) < 1e-9)}
    out["1_reproducibility"] = repro
    print("1 tekrarlanabilirlik:", {k: v["identical"] for k, v in repro.items()}, flush=True)

    # route like the app (RiskModel.variants_for)
    rid = te["row_id"].to_numpy()
    has_mkt = (d.loc[rid, "X8"].fillna(0) > 0).to_numpy()
    hp = (has_prev.loc[rid] & (prev.loc[rid, "X8"].fillna(0) > 0)).to_numpy()
    te["variant"] = [card["variant_map"][choose_variant(m, h)] for m, h in zip(has_mkt, hp)]
    te["p"] = [te.at[i, f"p_{v}"] for i, v in zip(te.index, te["variant"])]
    for kind in ("f1", "f2"):
        te[f"thr_{kind}"] = [card["variants"][v]["thresholds"][f"h{h}"][kind] for v, h in zip(te.variant, te.horizon)]
    out["routing_share"] = te[te.horizon == 1].variant.value_counts(normalize=True).round(4).to_dict()

    # 2 + 3 app performance per horizon
    perf = {}
    for h in train.HORIZONS:
        g = te[te.horizon == h]
        perf[f"h{h}"] = {"ranking": ranking(g.y, g.p), "calibration": calibration(g.y, g.p),
                         "at_f1_threshold": classification(g.y, g.p, g.thr_f1),
                         "at_f2_threshold": classification(g.y, g.p, g.thr_f2)}
    g1 = te[te.horizon == 1].reset_index(drop=True)
    perf["h1"]["bootstrap_ci95"] = bootstrap_ci(g1.y, g1.p, g1.thr_f1)
    perf["h1"]["calibration_by_grade"] = (
        g1.assign(grade=[train.grade_of(x)[0] for x in g1.p]).groupby("grade")
        .agg(n=("y", "size"), events=("y", "sum"), realized=("y", "mean"), mean_pd=("p", "mean"))
        .reindex([gr for _, gr, _ in train.GRADES]).dropna(how="all").round(5).reset_index().to_dict(orient="records"))
    out["2_app_performance"] = perf
    print("2 uygulama h1:", perf["h1"]["ranking"]["auc"], perf["h1"]["at_f1_threshold"]["recall"], flush=True)

    # 4 baselines and significance (1-year horizon)
    y1, p1 = g1.y.to_numpy(), g1.p.to_numpy()
    cs = classic_scores(d)
    rid1 = g1.row_id.to_numpy()
    base_scores = {
        "Altman Z (1968)": -cs["altman_z"].loc[rid1].fillna(cs["altman_z"].median()).to_numpy(),
        "Altman Z'' (1995)": -cs["altman_z2"].loc[rid1].fillna(cs["altman_z2"].median()).to_numpy(),
        "Zmijewski (1984)": cs["zmijewski_pd"].loc[rid1].fillna(cs["zmijewski_pd"].median()).to_numpy(),
    }
    old_tr = d[d["year"] <= train.TEST_FIRST - 1]
    ytr = old_tr["failed_company"].to_numpy()
    old = xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=42,
                            scale_pos_weight=(ytr == 0).sum() / (ytr == 1).sum()).fit(old_tr[RAW_COLS], ytr)
    base_scores["Eski uygulama tarifi"] = old.predict_proba(d.loc[rid1, RAW_COLS])[:, 1]
    feats = VARIANTS["market_dynamic"]
    tr1 = tr[tr.horizon == 1]
    Xtr, Xte = F.loc[tr1.row_id, feats].to_numpy(), F.loc[rid1, feats].to_numpy()
    lo, hi = np.nanpercentile(Xtr, 1, axis=0), np.nanpercentile(Xtr, 99, axis=0)
    med = np.nanmedian(Xtr, axis=0)

    def prep(X):
        X = np.clip(np.where(np.isnan(X), med, X), lo, hi)
        return (X - Xtr_mu) / Xtr_sd
    Xc = np.clip(np.where(np.isnan(Xtr), med, Xtr), lo, hi)
    Xtr_mu, Xtr_sd = Xc.mean(axis=0), Xc.std(axis=0) + 1e-9
    logit = LogisticRegression(max_iter=5000, C=1.0).fit(prep(Xtr), tr1.y)
    base_scores["Lojistik regresyon (aynı 41 oran)"] = logit.predict_proba(prep(Xte))[:, 1]
    comp = {"Herkes hayatta (naif)": {"accuracy": r4(1 - y1.mean()), "recall": 0.0, "f1": 0.0, "auc": 0.5}}
    for name, s in base_scores.items():
        c = {"auc": r4(roc_auc_score(y1, s)), "pr_auc": r4(average_precision_score(y1, s)),
             "delong_vs_app": delong(y1, p1, s), "pr_auc_diff_vs_app": paired_pr_boot(y1, p1, s)}
        if name in ("Eski uygulama tarifi", "Lojistik regresyon (aynı 41 oran)"):
            c["brier"] = r4(brier_score_loss(y1, s))
        comp[name] = c
        print(f"4 {name}: AUC {c['auc']} p={c['delong_vs_app']['p_value']}", flush=True)
    comp["Eski uygulama tarifi"]["at_its_0.40_threshold"] = classification(y1, base_scores["Eski uygulama tarifi"], 0.40)
    out["4_baselines"] = comp

    # 5 subgroups
    raw1 = d.loc[rid1]
    size_q = pd.qcut(np.log(raw1.X10.clip(lower=1e-3)).to_numpy(), 4, labels=["Q1 (en küçük)", "Q2", "Q3", "Q4 (en büyük)"])
    g1["thr"] = g1.thr_f1
    out["5_subgroups"] = {
        "year": {int(k): subgroup(v) for k, v in g1.groupby(raw1.year.to_numpy())},
        "size_quartile": {str(k): subgroup(v) for k, v in g1.groupby(np.asarray(size_q), observed=True)},
        "profit": {("zarar" if k else "kâr"): subgroup(v) for k, v in g1.groupby((raw1.X6 < 0).to_numpy())},
        "previous_year": {("var (dinamik model)" if k else "yok (statik model)"): subgroup(v)
                          for k, v in g1.groupby(hp[te.horizon.to_numpy() == 1])},
    }

    # 6 horizon consistency (every test company-year, each variant)
    mono = {}
    rows = te[te.horizon == 1]
    for v, feats_v in VARIANTS.items():
        X = F.loc[rows.row_id, feats_v].reset_index(drop=True)
        ps = []
        for h in train.HORIZONS:
            Xh = X.assign(horizon=h)
            ps.append(boosters[v].predict(xgb.DMatrix(Xh, feature_names=list(Xh.columns))))
        ps = np.vstack(ps)
        mono[v] = r4(((ps[0] <= ps[1] + 1e-9) & (ps[1] <= ps[2] + 1e-9)).mean())
    out["6_horizon_monotone_share"] = mono

    # 7 train / serve skew: the app's pipeline on raw X1..X18 vs the training features
    m = RiskModel(ROOT / "models")
    cur = d.loc[rid1, RAW_COLS].reset_index(drop=True)
    pv = prev.loc[rid1, RAW_COLS].reset_index(drop=True)
    Fa = m.feature_frame(cur, pv, d.loc[rid1, "year"].to_numpy())
    Ft = F.loc[rid1].reset_index(drop=True)
    cols = sorted(set().union(*VARIANTS.values()))
    a_, t_ = Fa[cols].to_numpy(float), Ft[cols].to_numpy(float)
    same = np.isclose(a_, t_, rtol=1e-9, atol=1e-12, equal_nan=True)
    pa = boosters["market_dynamic"].predict(xgb.DMatrix(Fa[feats].assign(horizon=1), feature_names=feats + ["horizon"]))
    pt = boosters["market_dynamic"].predict(xgb.DMatrix(Ft[feats].assign(horizon=1), feature_names=feats + ["horizon"]))
    out["7_train_serve_skew"] = {"features_checked": len(cols), "rows": int(len(cur)),
                                 "identical_share": r4(same.mean()),
                                 "max_abs_pd_diff": float(np.max(np.abs(pa - pt)))}
    print("7 eğitim-uygulama tutarlılığı:", out["7_train_serve_skew"], flush=True)

    # 8 stability: seeds, learning curve, ablation (market_dynamic, 1-year test)
    v = "market_dynamic"
    feats, rounds = VARIANTS[v], card["variants"][v]["rounds"]
    yte = g1.y.to_numpy()
    te1 = te[te.horizon == 1]

    def fit_eval(trn, fts, seed=train.PARAMS["seed"]):
        b = xgb.train({**train.params_for(fts), "seed": seed}, train.dmatrix(trn, F, fts), rounds)
        p = b.predict(train.dmatrix(te1, F, fts))
        return {"auc": r4(roc_auc_score(yte, p)), "pr_auc": r4(average_precision_score(yte, p))}

    seeds = [fit_eval(tr, feats, s) for s in SEEDS]
    aucs, prs = np.array([s["auc"] for s in seeds]), np.array([s["pr_auc"] for s in seeds])
    stab = {"seeds": {"runs": seeds, "auc_mean": r4(aucs.mean()), "auc_std": r4(aucs.std(ddof=1)),
                      "pr_auc_mean": r4(prs.mean()), "pr_auc_std": r4(prs.std(ddof=1))}}
    comp_hash = d["company_name"].map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 100)
    stab["learning_curve"] = []
    for share in (10, 25, 50, 100):
        keep = comp_hash.loc[tr.row_id].to_numpy() < share
        r = fit_eval(tr[keep], feats)
        r.update(share_of_companies=share, train_rows=int(keep.sum()))
        stab["learning_curve"].append(r)
    classic = {"zmijewski", "altman_z", "altman_z2"}
    stab["ablation"] = {
        "tam model": fit_eval(tr, feats),
        "klasik skorlar (Altman, Zmijewski) çıkarılınca": fit_eval(tr, [f for f in feats if f not in classic]),
        "trend göstergeleri çıkarılınca (statik)": fit_eval(tr, VARIANTS["market_static"]),
        "piyasa değeri çıkarılınca (muhasebe)": fit_eval(tr, VARIANTS["book_dynamic"]),
    }
    out["8_stability"] = stab
    print("8 kararlılık:", stab["seeds"]["auc_mean"], stab["seeds"]["auc_std"], flush=True)

    # 10 recalibration experiment: learn a Platt map on the backtest, apply it to the test
    bt = train.backtest_variant(d, F, VARIANTS["market_dynamic"])
    oof = bt["oof"]
    keys = ("brier", "log_loss", "ece", "observed_to_expected", "calibration_slope", "hosmer_lemeshow_p")
    lp = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731
    recal = []
    for h in train.HORIZONS:
        oh, th = oof[oof.horizon == h], te[te.horizon == h]
        platt = LogisticRegression(penalty=None).fit(lp(oh.p.to_numpy()).reshape(-1, 1), oh.y)
        pc = platt.predict_proba(lp(th["p_market_dynamic"].to_numpy()).reshape(-1, 1))[:, 1]
        before, after = calibration(th.y, th["p_market_dynamic"]), calibration(th.y, pc)
        recal.append({"horizon": h, "backtest_observed_to_expected": calibration(oh.y, oh.p)["observed_to_expected"],
                      **{f"before_{k}": before[k] for k in keys}, **{f"after_{k}": after[k] for k in keys}})
    out["10_recalibration_experiment"] = recal
    print("10 kalibrasyon denemesi:", [(r["horizon"], r["before_ece"], r["after_ece"]) for r in recal], flush=True)

    # 11 stress scenarios on real company-years (production models)
    sm = RiskModel(ROOT / "models")
    smp = d[(d.year >= train.TEST_FIRST) & (d.X16 > 0)].sample(3000, random_state=0).reset_index(drop=True)
    sc_cur, sc_years = smp[INPUT_COLS], smp.year.to_numpy()
    base_pd = sm.predict(sc_cur, None, years=sc_years).pd_1y
    scen = {**{k: v for k, v in PRESETS.items() if k != "Özel senaryo"},
            "Yalnızca borç +%30 (faizli, nakit olarak)": dict(debt_pct=0.30),
            "Yalnızca borç -%30 (nakitle geri ödeme)": dict(debt_pct=-0.30)}
    rows_sc = []
    for name, kw in scen.items():
        shocked = pd.DataFrame([apply_scenario(r, **kw) for r in sc_cur.to_dict(orient="records")])[INPUT_COLS]
        dlt = sm.predict(shocked, None, years=sc_years).pd_1y - base_pd
        rows_sc.append({"scenario": name, "companies": int(len(smp)), "mean_pd_before": r4(base_pd.mean()),
                        "mean_pd_after": r4((base_pd + dlt).mean()), "share_up": r4((dlt > 1e-6).mean()),
                        "share_down": r4((dlt < -1e-6).mean()), "median_change_bp": round(float(np.median(dlt)) * 1e4, 1)})
    out["11_stress_scenarios"] = rows_sc
    print("11 senaryolar:", [(r["scenario"][:20], r["share_up"]) for r in rows_sc], flush=True)

    # 9 speed (production models, this computer)
    sp = {}
    t = time.perf_counter()
    m = RiskModel(ROOT / "models")
    sp["model_load_s"] = round(time.perf_counter() - t, 3)
    one, onep = cur.iloc[[0]], pv.iloc[[0]]
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        m.predict(one, onep, years=2016)
        ts.append(time.perf_counter() - t)
    sp["single_prediction_ms_median"] = round(1000 * float(np.median(ts)), 2)
    sp["single_prediction_ms_p95"] = round(1000 * float(np.percentile(ts, 95)), 2)
    ts = []
    for _ in range(50):
        t = time.perf_counter()
        m.explain(one, onep, 2016)
        ts.append(time.perf_counter() - t)
    sp["explanation_ms_median"] = round(1000 * float(np.median(ts)), 2)
    big_c = d[RAW_COLS].sample(10_000, random_state=0)
    big_p = prev.loc[big_c.index, RAW_COLS]
    t = time.perf_counter()
    m.predict(big_c, big_p, years=d.loc[big_c.index, "year"].to_numpy())
    dt = time.perf_counter() - t
    sp["batch_10000_rows_s"] = round(dt, 2)
    sp["batch_rows_per_s"] = int(10_000 / dt)
    live = []
    try:
        tab = sec.load_ticker_table()
        for tk in ("AAPL", "F", "KO"):
            t = time.perf_counter()
            cik, _, _ = sec.resolve_company(tk, tab)
            facts = sec.company_facts(cik)
            sec.extract_fiscal_years(facts, 8)
            live.append({"ticker": tk, "seconds": round(time.perf_counter() - t, 2), "mb": round(len(json.dumps(facts)) / 1e6, 1)})
    except requests.RequestException as e:
        live.append({"error": str(e)})
    sp["sec_live_download_and_parse"] = live
    out["9_speed"] = sp
    print("9 hız:", sp, flush=True)

    out["runtime_s"] = round(time.time() - t0)
    (ROOT / "reports" / "full_evaluation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float),
                                                         encoding="utf-8")
    print(f"Bitti: {out['runtime_s']} sn -> reports/full_evaluation.json")


if __name__ == "__main__":
    main()
