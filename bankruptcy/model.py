"""Scoring: loads the XGBoost models (native JSON) and returns PD term structures,
risk grades and SHAP explanations. No pickle, no scaler: tree models are
scale-invariant and every input is turned into ratios first."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import (FEATURE_LABELS_TR, RAW_COLS, VARIANTS, choose_variant, classic_scores,
                       complete_identities, dynamic_features)


class RiskModel:
    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        self.card = json.loads((self.dir / "model_card.json").read_text(encoding="utf-8"))
        self.horizons: list[int] = self.card["horizons"]
        self.boosters = {v: xgb.Booster(model_file=str(self.dir / f"{v}.json")) for v in VARIANTS}
        self.variant_map: dict = self.card.get("variant_map", {v: v for v in VARIANTS})
        self.grades = self.card["grades"]
        self._pct = np.asarray(self.card.get("pd_percentiles_h1", []))

    # ------------------------------------------------------------------
    def feature_frame(self, cur: pd.DataFrame, prev: pd.DataFrame | None, years) -> pd.DataFrame:
        cur = complete_identities(cur[[c for c in cur.columns if c in RAW_COLS]])
        if prev is None:
            prev = pd.DataFrame(np.nan, index=cur.index, columns=RAW_COLS)
        else:
            prev = complete_identities(prev[[c for c in prev.columns if c in RAW_COLS]]).set_axis(cur.index)
        years = pd.Series(np.broadcast_to(np.asarray(years, dtype=float), (len(cur),)), index=cur.index)
        return dynamic_features(cur, prev, year=years, prev_year=years - 1)

    def variants_for(self, cur: pd.DataFrame, prev: pd.DataFrame | None) -> pd.Series:
        has_mkt = pd.to_numeric(cur["X8"], errors="coerce").fillna(0) > 0
        if prev is None:
            has_prev = pd.Series(False, index=cur.index)
        else:
            p = prev.set_axis(cur.index)
            has_prev = p["X10"].notna() & p["X6"].notna() & p["X16"].notna()
            if "X8" in p:
                # market-based dynamics need last year's market value too
                has_prev &= ~has_mkt | (pd.to_numeric(p["X8"], errors="coerce").fillna(0) > 0)
        raw = [choose_variant(bool(m), bool(h)) for m, h in zip(has_mkt, has_prev)]
        return pd.Series([self.variant_map.get(v, v) for v in raw], index=cur.index)

    def _matrix(self, F: pd.DataFrame, variant: str, horizon: int) -> xgb.DMatrix:
        X = F[VARIANTS[variant]].copy()
        X["horizon"] = horizon
        return xgb.DMatrix(X, feature_names=list(X.columns))

    # ------------------------------------------------------------------
    def predict(self, cur: pd.DataFrame, prev: pd.DataFrame | None = None, years=2024,
                force_variant: str | None = None) -> pd.DataFrame:
        """PD for every horizon. `cur` / `prev` hold X1..X18 in USD millions."""
        cur = cur.reset_index(drop=True)
        if prev is not None:
            prev = prev.reset_index(drop=True)
        F = self.feature_frame(cur, prev, years)
        variants = (pd.Series(force_variant, index=cur.index) if force_variant
                    else self.variants_for(cur, prev))
        out = pd.DataFrame(index=cur.index)
        out["variant"] = variants
        for h in self.horizons:
            out[f"pd_{h}y"] = np.nan
        for v, idx in variants.groupby(variants).groups.items():
            Fi = F.loc[idx]
            for h in self.horizons:
                out.loc[idx, f"pd_{h}y"] = self.boosters[v].predict(self._matrix(Fi, v, h))
        g = out["pd_1y"].apply(self.grade)
        out["grade"] = [x[0] for x in g]
        out["grade_label"] = [x[1] for x in g]
        out["percentile"] = out["pd_1y"].apply(self.percentile)
        cs = classic_scores(cur)
        out["altman_z"] = cs["altman_z"]
        out["altman_z2"] = cs["altman_z2"]
        out["zmijewski_pd"] = cs["zmijewski_pd"]
        return out

    def explain(self, cur: pd.DataFrame, prev: pd.DataFrame | None, years, horizon: int = 1,
                variant: str | None = None) -> tuple[pd.DataFrame, float]:
        """SHAP values (log-odds) of the first row. Returns (table, base log-odds)."""
        cur = cur.reset_index(drop=True).iloc[[0]]
        prev = None if prev is None else prev.reset_index(drop=True).iloc[[0]]
        F = self.feature_frame(cur, prev, years)
        v = variant or self.variants_for(cur, prev).iloc[0]
        dm = self._matrix(F, v, horizon)
        contrib = self.boosters[v].predict(dm, pred_contribs=True)[0]
        names = dm.feature_names
        tab = pd.DataFrame({"feature": names, "contribution": contrib[:-1]})  # last column = bias
        # The horizon is not a company characteristic: fold its effect into the baseline so
        # that baseline + shown contributions = predicted log-odds for this horizon.
        base = float(contrib[-1]) + float(tab.loc[tab.feature == "horizon", "contribution"].sum())
        tab = tab[tab.feature != "horizon"]
        tab["value"] = [F.iloc[0].get(f, np.nan) for f in tab.feature]
        tab["label"] = tab.feature.map(FEATURE_LABELS_TR).fillna(tab.feature)
        bench = self.card.get("benchmarks", {})
        tab["healthy_median"] = tab.feature.map(lambda f: bench.get(f, {}).get("healthy_median", np.nan))
        tab["distress_median"] = tab.feature.map(lambda f: bench.get(f, {}).get("distress_median", np.nan))
        tab = tab.reindex(tab.contribution.abs().sort_values(ascending=False).index)
        return tab.reset_index(drop=True), base

    # ------------------------------------------------------------------
    def grade(self, pd1: float) -> tuple[str, str]:
        if pd1 is None or np.isnan(pd1):
            return "-", "-"
        for g in self.grades:
            if pd1 < g["upper_pd"]:
                return g["grade"], g["label"]
        return self.grades[-1]["grade"], self.grades[-1]["label"]

    def percentile(self, pd1: float) -> float:
        """Share (0-100) of U.S. listed company-years (2015-2018) with a lower 1-year PD."""
        if not len(self._pct) or pd1 is None or np.isnan(pd1):
            return np.nan
        return float(np.interp(pd1, self._pct, np.arange(len(self._pct))))

    def threshold(self, variant: str, horizon: int = 1, kind: str = "f1") -> float:
        return float(self.card["variants"][variant]["thresholds"][f"h{horizon}"][kind])
