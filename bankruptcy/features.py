"""Feature engineering shared by training and the Streamlit app.

The raw dataset holds 18 balance-sheet / income-statement items (X1..X18) in
millions of USD. Raw dollar amounts mostly measure company *size*, not
financial health, and they drift with inflation, so the model works on
scale-free financial ratios (the same families used by Altman, Ohlson,
Zmijewski and Beaver), a few inflation-adjusted size measures and
year-over-year dynamics.

Every function here is pure pandas/numpy so the exact same code path is used
when training and when scoring a company in the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

RAW_COLS = [f"X{i}" for i in range(1, 19)]

# Name of each raw item (TR / EN). Units: millions of USD.
RAW_LABELS = {
    "X1": ("Dönen Varlıklar", "Current assets"),
    "X2": ("Satışların Maliyeti", "Cost of goods sold"),
    "X3": ("Amortisman", "Depreciation & amortization"),
    "X4": ("FAVÖK", "EBITDA"),
    "X5": ("Stoklar", "Inventory"),
    "X6": ("Net Kâr", "Net income"),
    "X7": ("Ticari Alacaklar", "Total receivables"),
    "X8": ("Piyasa Değeri", "Market value"),
    "X9": ("Net Satışlar", "Net sales"),
    "X10": ("Toplam Varlıklar", "Total assets"),
    "X11": ("Uzun Vadeli Borçlar", "Total long-term debt"),
    "X12": ("FVÖK (Esas Faaliyet Kârı)", "EBIT"),
    "X13": ("Brüt Kâr", "Gross profit"),
    "X14": ("Kısa Vadeli Yükümlülükler", "Total current liabilities"),
    "X15": ("Geçmiş Yıllar Kârları", "Retained earnings"),
    "X16": ("Toplam Hasılat", "Total revenue"),
    "X17": ("Toplam Yükümlülükler", "Total liabilities"),
    "X18": ("Toplam Faaliyet Giderleri", "Total operating expenses"),
}

# In the dataset four items are exact accounting identities of the others
# (verified on all 78,682 rows): X9 = X16, X4 = X12 + X3, X13 = X16 - X2,
# X18 = X16 - X4. The app asks only for the 14 independent items.
DERIVED_COLS = ["X4", "X9", "X13", "X18"]
INPUT_COLS = [c for c in RAW_COLS if c not in DERIVED_COLS]

# US CPI-U annual averages (BLS, 1982-84 = 100). Used to express size in
# constant 2018 dollars so a 2026 company is not "bigger" only because of
# inflation. Years after the table are extrapolated at 2.5 % a year.
CPI_U = {
    1999: 166.6, 2000: 172.2, 2001: 177.1, 2002: 179.9, 2003: 184.0, 2004: 188.9,
    2005: 195.3, 2006: 201.6, 2007: 207.342, 2008: 215.303, 2009: 214.537,
    2010: 218.056, 2011: 224.939, 2012: 229.594, 2013: 232.957, 2014: 236.736,
    2015: 237.017, 2016: 240.007, 2017: 245.120, 2018: 251.107, 2019: 255.657,
    2020: 258.811, 2021: 270.970, 2022: 292.655, 2023: 304.702, 2024: 313.689,
    2025: 322.0,
}
_CPI_BASE_YEAR = 2018


def cpi_deflator(years) -> np.ndarray:
    """Factor that converts nominal USD of `year` into 2018 USD."""
    years = np.asarray(years, dtype=float)
    lo, hi = min(CPI_U), max(CPI_U)
    out = np.empty_like(years)
    for i, y in enumerate(years):
        if np.isnan(y):
            out[i] = 1.0
            continue
        y = int(y)
        if y < lo:
            cpi = CPI_U[lo]
        elif y > hi:
            cpi = CPI_U[hi] * 1.025 ** (y - hi)
        else:
            cpi = CPI_U[y]
        out[i] = CPI_U[_CPI_BASE_YEAR] / cpi
    return out


def _div(num, den) -> pd.Series:
    num = pd.Series(num, dtype="float64")
    den = pd.Series(den, dtype="float64").set_axis(num.index)
    out = num / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def complete_identities(raw: pd.DataFrame) -> pd.DataFrame:
    """Fill the four derived items from the independent ones (only where missing)."""
    df = raw.copy()
    for c in RAW_COLS:
        if c not in df:
            df[c] = np.nan
    df["X9"] = df["X9"].fillna(df["X16"])
    df["X16"] = df["X16"].fillna(df["X9"])
    df["X4"] = df["X4"].fillna(df["X12"] + df["X3"])
    df["X13"] = df["X13"].fillna(df["X16"] - df["X2"])
    df["X18"] = df["X18"].fillna(df["X16"] - df["X4"])
    return df


# ---------------------------------------------------------------------------
# Static (single fiscal year) features
# ---------------------------------------------------------------------------
STATIC_FEATURES = [
    # liquidity
    "wc_ta", "current_ratio", "quick_ratio", "cash_like_ta",
    # leverage / solvency
    "tl_ta", "ltd_ta", "cl_ta", "mve_tl", "neg_equity", "debt_ebitda",
    # profitability
    "roa", "ebit_ta", "ebitda_ta", "re_ta", "net_margin", "gross_margin", "ebit_margin",
    # cash-flow proxy and coverage
    "ffo_tl", "ebitda_tl",
    # activity / efficiency
    "sales_ta", "rec_ta", "inv_ta", "dso", "dio",
    # market based
    "mv_ta", "log_mtb",
    # size in constant 2018 USD
    "log_ta_real", "log_sales_real", "log_mv_real",
    # classic scores used as summary features
    "altman_z", "zmijewski",
]

DYNAMIC_EXTRA = [
    "d_roa", "d_tl_ta", "d_wc_ta", "d_re_ta", "d_ebit_ta",
    "sales_growth", "asset_growth", "mv_change", "ni_neg_two", "chin",
]
DYNAMIC_FEATURES = STATIC_FEATURES + DYNAMIC_EXTRA

# Features that need a stock market price (not available for private firms).
MARKET_FEATURES = {"mve_tl", "mv_ta", "log_mtb", "log_mv_real", "altman_z", "mv_change"}

# Model variants: the app picks one by what data the user has.
#   market  = market value (X8) is known (listed company)
#   dynamic = previous fiscal year is known (year-over-year features)
VARIANTS = {
    "market_dynamic": DYNAMIC_FEATURES,
    "market_static": STATIC_FEATURES,
    "book_dynamic": [f for f in DYNAMIC_FEATURES if f not in MARKET_FEATURES] + ["altman_z2"],
    "book_static": [f for f in STATIC_FEATURES if f not in MARKET_FEATURES] + ["altman_z2"],
}
ALL_FEATURES = DYNAMIC_FEATURES + ["altman_z2"]


# Previous-year items the dynamic features use (all a user must enter for last year).
PREV_INPUT_COLS = ["X1", "X6", "X8", "X10", "X12", "X14", "X15", "X16", "X17"]


def choose_variant(has_market: bool, has_prev: bool) -> str:
    return f"{'market' if has_market else 'book'}_{'dynamic' if has_prev else 'static'}"


def static_features(raw: pd.DataFrame, year=None) -> pd.DataFrame:
    """Scale-free ratios for one fiscal year. `raw` holds X1..X18 (USD millions)."""
    d = complete_identities(raw)
    if year is None:
        year = d["year"] if "year" in d else pd.Series(_CPI_BASE_YEAR, index=d.index)
    defl = cpi_deflator(np.broadcast_to(np.asarray(year), (len(d),)))

    ta, tl, ca, cl = d.X10, d.X17, d.X1, d.X14
    rev = d.X16
    f = pd.DataFrame(index=d.index)
    f["wc_ta"] = _div(ca - cl, ta)
    f["current_ratio"] = _div(ca, cl)
    f["quick_ratio"] = _div(ca - d.X5, cl)
    # current assets that are neither receivables nor inventory (mostly cash)
    f["cash_like_ta"] = _div(ca - d.X5 - d.X7, ta)
    f["tl_ta"] = _div(tl, ta)
    f["ltd_ta"] = _div(d.X11, ta)
    f["cl_ta"] = _div(cl, ta)
    f["mve_tl"] = _div(d.X8, tl)
    f["neg_equity"] = (tl > ta).astype(float).where(ta.notna() & tl.notna())
    f["debt_ebitda"] = _div(d.X11, d.X4)
    f["roa"] = _div(d.X6, ta)
    f["ebit_ta"] = _div(d.X12, ta)
    f["ebitda_ta"] = _div(d.X4, ta)
    f["re_ta"] = _div(d.X15, ta)
    f["net_margin"] = _div(d.X6, rev)
    f["gross_margin"] = _div(d.X13, rev)
    f["ebit_margin"] = _div(d.X12, rev)
    f["ffo_tl"] = _div(d.X6 + d.X3, tl)
    f["ebitda_tl"] = _div(d.X4, tl)
    f["sales_ta"] = _div(rev, ta)
    f["rec_ta"] = _div(d.X7, ta)
    f["inv_ta"] = _div(d.X5, ta)
    f["dso"] = _div(d.X7 * 365.0, rev)
    f["dio"] = _div(d.X5 * 365.0, d.X2)
    f["mv_ta"] = _div(d.X8, ta)
    book_equity = ta - tl
    f["log_mtb"] = np.log(_div(d.X8, book_equity).where(lambda s: s > 0))
    f["log_ta_real"] = np.log1p((ta * defl).clip(lower=0))
    f["log_sales_real"] = np.log1p((rev * defl).clip(lower=0))
    f["log_mv_real"] = np.log1p((d.X8 * defl).clip(lower=0))
    scores = classic_scores(d)
    f["altman_z"] = scores["altman_z"]
    f["altman_z2"] = scores["altman_z2"]
    f["zmijewski"] = scores["zmijewski_score"]
    return f[STATIC_FEATURES + ["altman_z2"]]


def classic_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """Altman Z (1968), Altman Z'' (1995) and Zmijewski (1984) scores."""
    d = complete_identities(raw)
    ta, tl = d.X10, d.X17
    wc_ta = _div(d.X1 - d.X14, ta)
    re_ta = _div(d.X15, ta)
    ebit_ta = _div(d.X12, ta)
    mve_tl = _div(d.X8, tl)
    sales_ta = _div(d.X16, ta)
    be_tl = _div(ta - tl, tl)
    out = pd.DataFrame(index=d.index)
    out["altman_z"] = 1.2 * wc_ta + 1.4 * re_ta + 3.3 * ebit_ta + 0.6 * mve_tl + 1.0 * sales_ta
    out["altman_z2"] = 6.56 * wc_ta + 3.26 * re_ta + 6.72 * ebit_ta + 1.05 * be_tl
    zm = -4.336 - 4.513 * _div(d.X6, ta) + 5.679 * _div(tl, ta) + 0.004 * _div(d.X1, d.X14)
    out["zmijewski_score"] = zm
    out["zmijewski_pd"] = pd.Series(norm.cdf(zm), index=d.index).where(zm.notna())
    return out


# ---------------------------------------------------------------------------
# Dynamic (year-over-year) features
# ---------------------------------------------------------------------------
def dynamic_features(cur_raw: pd.DataFrame, prev_raw: pd.DataFrame,
                     year=None, prev_year=None) -> pd.DataFrame:
    """Static ratios of the current year plus changes against the previous year.

    `prev_raw` must be row-aligned with `cur_raw` (NaN rows where unknown).
    """
    cur = complete_identities(cur_raw)
    prev = complete_identities(prev_raw).set_axis(cur.index)
    if year is None and "year" in cur:
        year = cur["year"]
    if prev_year is None:
        prev_year = (pd.Series(year, index=cur.index) - 1) if year is not None else None
    fc = static_features(cur, year=year)
    fp = static_features(prev, year=prev_year)
    f = fc.copy()
    for k in ["roa", "tl_ta", "wc_ta", "re_ta", "ebit_ta"]:
        f[f"d_{k}"] = fc[k] - fp[k]
    f["sales_growth"] = _div(cur.X16, prev.X16.where(prev.X16 > 0)) - 1
    f["asset_growth"] = _div(cur.X10, prev.X10.where(prev.X10 > 0)) - 1
    f["mv_change"] = _div(cur.X8, prev.X8.where(prev.X8 > 0)) - 1
    ni, ni_p = cur.X6, prev.X6
    f["ni_neg_two"] = ((ni < 0) & (ni_p < 0)).astype(float).where(ni.notna() & ni_p.notna())
    f["chin"] = _div(ni - ni_p, ni.abs() + ni_p.abs())
    return f[ALL_FEATURES]


def panel_with_lags(df: pd.DataFrame, id_col: str = "company_name",
                    year_col: str = "year") -> tuple[pd.DataFrame, pd.Series]:
    """For a company-year panel return the previous fiscal year's raw items,
    row-aligned with `df` (NaN when the company has no row for year-1)."""
    prev = df[[id_col, year_col] + RAW_COLS].copy()
    prev[year_col] = prev[year_col] + 1
    merged = df[[id_col, year_col]].merge(prev, on=[id_col, year_col], how="left")
    merged.index = df.index
    has_prev = merged[RAW_COLS].notna().any(axis=1)
    return merged[RAW_COLS], has_prev


# Human readable names for explanations in the app (TR).
FEATURE_LABELS_TR = {
    "wc_ta": "İşletme sermayesi / Toplam varlık",
    "current_ratio": "Cari oran",
    "quick_ratio": "Asit-test (likidite) oranı",
    "cash_like_ta": "Nakit benzeri varlık / Toplam varlık",
    "tl_ta": "Toplam borç / Toplam varlık (kaldıraç)",
    "ltd_ta": "Uzun vadeli borç / Toplam varlık",
    "cl_ta": "Kısa vadeli borç / Toplam varlık",
    "mve_tl": "Piyasa değeri / Toplam borç",
    "neg_equity": "Negatif özkaynak",
    "debt_ebitda": "Uzun vadeli borç / FAVÖK",
    "roa": "Aktif kârlılığı (ROA)",
    "ebit_ta": "FVÖK / Toplam varlık",
    "ebitda_ta": "FAVÖK / Toplam varlık",
    "re_ta": "Geçmiş yıl kârları / Toplam varlık",
    "net_margin": "Net kâr marjı",
    "gross_margin": "Brüt kâr marjı",
    "ebit_margin": "Faaliyet (FVÖK) marjı",
    "ffo_tl": "Fonlardan gelen nakit / Toplam borç",
    "ebitda_tl": "FAVÖK / Toplam borç",
    "sales_ta": "Aktif devir hızı",
    "rec_ta": "Alacaklar / Toplam varlık",
    "inv_ta": "Stoklar / Toplam varlık",
    "dso": "Alacak tahsil süresi (gün)",
    "dio": "Stok devir süresi (gün)",
    "mv_ta": "Piyasa değeri / Toplam varlık",
    "log_mtb": "Piyasa değeri / Defter değeri (log)",
    "log_ta_real": "Büyüklük: reel toplam varlık (log)",
    "log_sales_real": "Büyüklük: reel satışlar (log)",
    "log_mv_real": "Büyüklük: reel piyasa değeri (log)",
    "altman_z": "Altman Z-skoru",
    "altman_z2": "Altman Z''-skoru (defter değeri)",
    "zmijewski": "Zmijewski skoru",
    "d_roa": "ROA değişimi (yıllık)",
    "d_tl_ta": "Kaldıraç değişimi (yıllık)",
    "d_wc_ta": "İşletme sermayesi oranı değişimi",
    "d_re_ta": "Geçmiş yıl kârları oranı değişimi",
    "d_ebit_ta": "FVÖK/Varlık değişimi",
    "sales_growth": "Satış büyümesi",
    "asset_growth": "Varlık büyümesi",
    "mv_change": "Piyasa değeri değişimi (hisse getirisi)",
    "ni_neg_two": "Üst üste iki yıl zarar",
    "chin": "Net kâr değişimi (Ohlson CHIN)",
    "horizon": "Tahmin ufku (yıl)",
}

# How each ratio is formatted in the app: (kind, decimals)
FEATURE_FORMAT = {k: ("pct", 1) for k in [
    "wc_ta", "cash_like_ta", "tl_ta", "ltd_ta", "cl_ta", "roa", "ebit_ta", "ebitda_ta", "re_ta",
    "net_margin", "gross_margin", "ebit_margin", "ffo_tl", "ebitda_tl", "rec_ta", "inv_ta",
    "d_roa", "d_tl_ta", "d_wc_ta", "d_re_ta", "d_ebit_ta", "sales_growth", "asset_growth", "mv_change",
]}
