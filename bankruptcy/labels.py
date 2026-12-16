"""Target definition and leakage-free time splits.

In the raw file the label `status_label` is constant per company: every
fiscal year of a company that *eventually* went bankrupt is marked "failed",
even 15 years before the event (verified: 0 companies have mixed labels,
609 failed companies own 5,220 "failed" rows). Financial ratios only
deteriorate in the last 1-3 years before the filing, so the raw label mostly
teaches the model *which companies* fail, not *when*, and a random row split
puts the same company in train and test (98.4 % of test rows) -> leakage.

Here the target is the real-world question a credit analyst asks:

    "Will this company file for bankruptcy within the next h years
     after this fiscal year?"

For a failed company the bankruptcy year is taken as the year after its
last reported fiscal year (dataset convention, Lombardo et al. 2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OBS_END = 2019  # outcomes (filings) are observed up to this calendar year


def add_event_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["failed_company"] = (d["status_label"] == "failed").astype(int)
    last_year = d.groupby("company_name")["year"].transform("max")
    d["bk_year"] = np.where(d["failed_company"] == 1, last_year + 1, np.nan)
    d["years_to_bk"] = d["bk_year"] - d["year"]  # 1 = filing in the next year
    return d


def horizon_label(d: pd.DataFrame, h: int) -> tuple[pd.Series, pd.Series]:
    """Return (y, resolve_year) for horizon h.

    y = 1 if the company files within h years after fiscal year `year`.
    resolve_year = calendar year by which the outcome is known: the filing
    year for positives, year + h for negatives (they must survive h years).
    """
    y = ((d["failed_company"] == 1) & (d["years_to_bk"] <= h)).astype(int)
    resolve = np.where(y == 1, d["bk_year"], d["year"] + h)
    return y, pd.Series(resolve, index=d.index)


def stack_horizons(d: pd.DataFrame, horizons, cutoff: int,
                   fy_min: int | None = None, fy_max: int | None = None) -> pd.DataFrame:
    """Long table with one row per (company-year, horizon) whose whole outcome
    window (fiscal year + h) has been observed by the end of calendar year
    `cutoff` (no look-ahead).

    The window must be complete for *both* classes. Keeping a recent row only
    because its company has already failed (while its surviving peers are still
    unresolved) would make inclusion depend on the label and inflate the event
    rate of the most recent years (outcome-dependent selection)."""
    parts = []
    sel = pd.Series(True, index=d.index)
    if fy_min is not None:
        sel &= d["year"] >= fy_min
    if fy_max is not None:
        sel &= d["year"] <= fy_max
    for h in horizons:
        y, _ = horizon_label(d, h)
        keep = sel & (d["year"] + h <= cutoff)
        part = d.loc[keep].copy()
        part["horizon"] = h
        part["y"] = y[keep].values
        part["row_id"] = part.index
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
