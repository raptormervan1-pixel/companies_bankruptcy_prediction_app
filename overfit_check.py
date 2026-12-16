"""Leakage and overfitting diagnostics for the training protocol of train.py.

    python overfit_check.py      # -> reports/overfit_check.json   (~3 min)

Every check uses the same purged, time-ordered split as train.py: models are trained on
fiscal years <= 2014 (outcomes known by 2014) and evaluated on 2015-2018 (1-year horizon).

1. Train vs. test gap          in-sample AUC / PR-AUC next to backtest and out-of-time test
2. Label permutation           labels shuffled in training (20 runs): the real test AUC must lie
                               far outside this chance distribution. The chance level is not
                               exactly 0.5 here: trees fitted to noise give extreme scores to
                               unusual-looking companies, and failing companies look unusual;
                               2b measures that effect with a label-free anomaly score.
3. Company holdout             train on half of the companies, test only on the other half
                               (no company in both) -> must match the normal test
4. Seen vs. unseen companies   test companies that also appear in training vs. new ones
5. Single-feature AUC          no ratio alone may be "too good to be true"
6. Stability by year           test AUC per fiscal year
7. Older training data         model trained only up to 2010, tested on 2015-2018 -> a model
                               that memorised its period would fall apart, a real one degrades gently
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

import train
from bankruptcy.features import VARIANTS, dynamic_features, panel_with_lags
from bankruptcy.labels import OBS_END, add_event_columns, stack_horizons

ROOT = Path(__file__).resolve().parent
VARS = ["market_dynamic", "book_static"]
N_PERM = 20


def auc_pr(y, p) -> dict:
    return {"auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            "events": int(np.sum(y)), "n": int(len(y))}


def fit_predict(tr, te, F, feats, rounds, y_override=None):
    dtr = train.dmatrix(tr, F, feats)
    if y_override is not None:
        dtr.set_label(y_override)
    bst = xgb.train(train.params_for(feats), dtr, rounds)
    return bst, bst.predict(train.dmatrix(te, F, feats))


def main() -> None:
    t0 = time.time()
    card = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))
    d = add_event_columns(pd.read_csv(train.DATA, sep=";"))
    prev, _ = panel_with_lags(d)
    F = dynamic_features(d, prev, year=d["year"], prev_year=d["year"] - 1)
    tr = stack_horizons(d, train.HORIZONS, cutoff=train.TEST_FIRST - 1, fy_max=train.TEST_FIRST - 1)
    te = stack_horizons(d, [1], cutoff=OBS_END, fy_min=train.TEST_FIRST, fy_max=train.TEST_LAST)
    yte = te["y"].to_numpy()
    out: dict = {"protocol": "train FY<=2014 (purged) -> test FY2015-2018, 1-year horizon"}

    for v in VARS:
        feats, rounds = VARIANTS[v], card["variants"][v]["rounds"]
        res: dict = {"rounds": rounds}
        bst, p = fit_predict(tr, te, F, feats, rounds)
        tr1 = tr[tr.horizon == 1]
        p_in = bst.predict(train.dmatrix(tr1, F, feats))
        res["1_gap"] = {"train_in_sample": auc_pr(tr1["y"], p_in),
                        "backtest_2005_2014": {k: round(card["variants"][v]["backtest"]["h1"][k], 4)
                                               for k in ("auc", "pr_auc")},
                        "test_2015_2018": auc_pr(yte, p)}

        perm = []
        for seed in range(N_PERM):
            rng = np.random.default_rng(seed)
            y_sh = tr["y"].to_numpy().copy()
            for h in train.HORIZONS:  # shuffle within each horizon, keeps the event rates
                m = (tr["horizon"] == h).to_numpy()
                y_sh[m] = rng.permutation(y_sh[m])
            _, pp = fit_predict(tr, te, F, feats, rounds, y_override=y_sh)
            perm.append(float(roc_auc_score(yte, pp)))
        real = res["1_gap"]["test_2015_2018"]["auc"]
        res["2_label_permutation"] = {
            "runs": N_PERM, "null_auc_mean": round(float(np.mean(perm)), 4),
            "null_auc_p5_p95": np.percentile(perm, [5, 95]).round(4).tolist(), "null_auc_max": round(max(perm), 4),
            "real_auc": real, "p_value": (1 + sum(a >= real for a in perm)) / (N_PERM + 1)}

        # Label-free "unusualness" score: how far AUC gets with no bankruptcy label at all.
        Xtr = F.loc[tr.loc[tr.horizon == 1, "row_id"], feats].to_numpy(dtype=float)
        Xte = F.loc[te["row_id"], feats].to_numpy(dtype=float)
        med = np.nanmedian(Xtr, axis=0)
        iso = IsolationForest(n_estimators=300, random_state=0).fit(np.where(np.isnan(Xtr), med, Xtr))
        anomaly = -iso.score_samples(np.where(np.isnan(Xte), med, Xte))
        res["2b_unsupervised_anomaly_auc"] = round(float(roc_auc_score(yte, anomaly)), 4)

        half = d["company_name"].map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2)
        tr_a = tr[half.loc[tr["row_id"]].to_numpy() == 0]
        te_b = te[half.loc[te["row_id"]].to_numpy() == 1]
        _, p_b = fit_predict(tr_a, te_b, F, feats, rounds)
        p_all_b = p[half.loc[te["row_id"]].to_numpy() == 1]
        res["3_company_holdout"] = {"train_half_A_test_half_B": auc_pr(te_b["y"], p_b),
                                    "train_all_test_half_B": auc_pr(te_b["y"], p_all_b),
                                    "companies_in_both": 0}

        seen = te["company_name"].isin(set(tr["company_name"])).to_numpy()
        res["4_seen_vs_unseen"] = {"seen_in_training": auc_pr(yte[seen], p[seen]),
                                   "new_companies": auc_pr(yte[~seen], p[~seen]),
                                   "share_new_rows": round(float((~seen).mean()), 4)}

        res["6_by_year"] = {int(y): auc_pr(yte[(te["year"] == y).to_numpy()], p[(te["year"] == y).to_numpy()])
                            for y in sorted(te["year"].unique())}

        tr_old = stack_horizons(d, train.HORIZONS, cutoff=2010, fy_max=2010)
        _, p_old = fit_predict(tr_old, te, F, feats, rounds)
        res["7_trained_to_2010"] = auc_pr(yte, p_old)
        out[v] = res
        print(v, json.dumps(res, ensure_ascii=False), flush=True)

    uni = {}
    X = F.loc[te["row_id"]]
    for f in VARIANTS["market_dynamic"]:
        x = X[f].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        if ok.sum() > 100 and yte[ok].sum() > 5:
            a = roc_auc_score(yte[ok], x[ok])
            uni[f] = round(float(max(a, 1 - a)), 4)
    top = dict(sorted(uni.items(), key=lambda kv: -kv[1])[:8])
    out["5_single_feature_auc_top"] = top
    out["seconds"] = round(time.time() - t0)
    out["generated"] = time.strftime("%Y-%m-%d")
    (ROOT / "reports" / "overfit_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                         encoding="utf-8")
    print("tek özellik AUC (en yüksek):", top)
    print(f"Bitti: {out['seconds']} sn -> reports/overfit_check.json")


if __name__ == "__main__":
    main()
