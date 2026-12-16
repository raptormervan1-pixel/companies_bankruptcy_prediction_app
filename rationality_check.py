"""Rasyonellik testi: model ekonomik olarak tutarlı şoklara doğru yönde mi tepki veriyor?

    python rationality_check.py      # -> reports/rationality.json

2015-2018 test dönemindeki gerçek şirket-yıllarından 3.000 örnek alınır; her birine
muhasebe olarak tutarlı şoklar uygulanır (zarar, borçla hisse geri alımı, piyasa değeri
düşüşü, hasılat düşüşü ...) ve 1 yıllık PD'nin beklenen yönde değişip değişmediği sayılır.
İki model incelenir: halka açık şirket (piyasa + muhasebe + trend) ve halka açık olmayan
şirket (yalnız muhasebe, tek yıl), yani manuel girişin iki tipik kullanımı.

"Yanlış yön" = PD beklenenin tersine en az 0,05 puan VE en az %5 değişti. Ağaç modelleri
basamaklı olduğundan küçük şoklarda PD hiç değişmeyebilir; bu yanlış sayılmaz.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bankruptcy.features import RAW_COLS, complete_identities, panel_with_lags
from bankruptcy.model import RiskModel
from bankruptcy.scenario import apply_scenario

ROOT = Path(__file__).resolve().parent
N, SIZES, SEED = 3000, (0.10, 0.25), 0


# Each shock gets the raw items (USD millions) and x = size * total assets.
def _operating_loss(c, x, s):      # loss paid in cash: equity and cash fall
    c.X12 -= x; c.X6 -= x; c.X15 -= x; c.X1 = (c.X1 - x).clip(lower=0); c.X10 -= x
    return c


def _one_off_loss(c, x, s):        # non-cash write-off: net income and retained earnings fall
    c.X6 -= x; c.X15 -= x
    return c


def _debt_buyback(c, x, s):        # borrow and pay out: leverage up, equity down
    c.X11 += x; c.X17 += x; c.X15 -= x
    return c


def _debt_to_current(c, x, s):     # long-term debt becomes due within a year
    x = np.minimum(c.X11, x); c.X11 -= x; c.X14 += x
    return c


def _equity_raise(c, x, s):        # new shares, cash held
    c.X1 += x; c.X10 += x
    return c


def _mv_drop(c, x, s):             # share price falls (2 x size, at most 90 %)
    c.X8 *= 1 - min(0.9, 2 * s)
    return c


def _revenue_drop(c, x, s):        # demand shock (2 x size), costs per scenario module
    rows = [apply_scenario(r.to_dict(), revenue_pct=-2 * s) for _, r in c.iterrows()]
    return pd.DataFrame(rows)[c.columns]


def _debt_as_cash(c, x, s):        # borrow and keep the cash: net debt unchanged
    c.X11 += x; c.X17 += x; c.X1 += x; c.X10 += x
    return c


# name, function, expected sign of the PD change (+1 up, -1 down, 0 = no clear economic direction)
SHOCKS = [
    ("Faaliyet zararı (nakit çıkışı)", _operating_loss, 1),
    ("Tek seferlik zarar / değer düşüklüğü", _one_off_loss, 1),
    ("Borçla hisse geri alımı / temettü", _debt_buyback, 1),
    ("Uzun vadeli borcun kısa vadeye geçmesi", _debt_to_current, 1),
    ("Hasılat düşüşü (maliyet yapısı korunarak)", _revenue_drop, 1),
    ("Piyasa değeri düşüşü", _mv_drop, 1),
    ("Sermaye artırımı (nakit)", _equity_raise, -1),
    ("Borç alıp nakit tutma (net borç değişmez)", _debt_as_cash, 0),
]


def main() -> None:
    t0 = time.time()
    model = RiskModel(ROOT / "models")
    df = complete_identities(pd.read_csv(ROOT / "american_bankruptcy_temizlenmis.csv", sep=";"))
    prev, has_prev = panel_with_lags(df)
    mask = (df.year >= 2015) & has_prev & (df.X8 > 0) & (prev.X8 > 0)
    idx = np.random.default_rng(SEED).choice(np.flatnonzero(mask), size=min(N, int(mask.sum())), replace=False)
    cur0 = df.loc[idx, RAW_COLS].reset_index(drop=True)
    prv0 = prev.loc[idx, RAW_COLS].reset_index(drop=True)
    years = df.loc[idx, "year"].to_numpy()

    setups = {"Halka açık şirket (piyasa + muhasebe + trend)": ("market_dynamic", prv0),
              "Halka açık olmayan şirket (yalnız muhasebe, tek yıl)": ("book_static", None)}
    out = {"sample": int(len(cur0)), "period": "2015-2018", "sizes": list(SIZES), "models": {}}
    for label, (variant, prv) in setups.items():
        def score(c):
            c = c.copy()
            for k in ("X4", "X9", "X13", "X18"):
                c[k] = np.nan
            c = complete_identities(c)
            return model.predict(c[RAW_COLS], prv, years=years, force_variant=variant)["pd_1y"].to_numpy()

        base = score(cur0)
        rows = []
        for name, fn, sign in SHOCKS:
            if variant.startswith("book") and fn is _mv_drop:
                continue
            for s in SIZES:
                c = fn(cur0.copy(), s * cur0.X10, s)
                diff = score(c) - base
                rel = diff / np.maximum(base, 1e-6)
                moved = (np.abs(diff) > 0.0005) & (np.abs(rel) > 0.05)
                row = {"shock": name, "size": s, "expected": sign,
                       "up_pct": round(100 * float((moved & (diff > 0)).mean()), 2),
                       "down_pct": round(100 * float((moved & (diff < 0)).mean()), 2),
                       "median_rel_change": round(float(np.median(rel)), 4)}
                if sign != 0:
                    wrong = moved & (np.sign(diff) == -sign)
                    mag = -sign * diff[wrong] * 100
                    row.update(wrong_pct=round(100 * float(wrong.mean()), 2),
                               right_pct=row["up_pct"] if sign > 0 else row["down_pct"],
                               wrong_p90_pp=round(float(np.quantile(mag, 0.9)), 2) if wrong.any() else 0.0,
                               wrong_max_pp=round(float(mag.max()), 2) if wrong.any() else 0.0)
                rows.append(row)
        clear = [r for r in rows if r["expected"] != 0 and r["size"] == max(SIZES)]
        out["models"][label] = {"variant": variant, "base_median_pd": float(np.median(base)), "shocks": rows,
                                "wrong_pct_mean_large_shock": round(float(np.mean([r["wrong_pct"] for r in clear])), 2),
                                "right_pct_mean_large_shock": round(float(np.mean([r["right_pct"] for r in clear])), 2)}
        print(f"{label}: büyük şokta doğru yön %{out['models'][label]['right_pct_mean_large_shock']}, "
              f"yanlış yön %{out['models'][label]['wrong_pct_mean_large_shock']}")
        print(pd.DataFrame(rows).drop(columns=["expected"]).to_string(index=False))
    out["generated"] = time.strftime("%Y-%m-%d")
    (ROOT / "reports" / "rationality.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Bitti: {time.time() - t0:.0f} sn -> reports/rationality.json")


if __name__ == "__main__":
    main()
