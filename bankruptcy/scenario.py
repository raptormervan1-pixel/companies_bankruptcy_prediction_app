"""Simple, accounting-consistent stress scenarios on one fiscal year (USD millions).

Assumptions (kept deliberately transparent):
* Cost of goods sold moves with revenue at the (shocked) gross margin; other
  operating expenses (SG&A = X18 - X2) are fixed in the short run, which
  creates operating leverage. The variable cost ratio is capped at 100 % of
  revenue: when reported COGS exceeds revenue (early-stage firms whose "cost of
  revenue" holds most of their cost base), the excess is a fixed cost. Without
  the cap a revenue fall would shrink such a firm's loss, which is not what a
  demand shock does.
* The change in EBIT flows to net income. A tax shield applies only up to the
  taxable profit the firm has (a loss-making firm gets no tax relief on extra
  losses); improvements are taxed at the flat rate. The cash this creates or
  burns changes current assets, total assets and retained earnings.
* Extra borrowing is held as cash (assets and long-term debt both rise);
  repayment uses cash, capped at the available current assets. New debt costs
  a full year of interest (repaid debt saves it), which runs through net income
  with the same tax-shield rule. EBIT is before interest and does not change.
"""
from __future__ import annotations

import pandas as pd

from .features import complete_identities

PRESETS = {
    "Özel senaryo": dict(revenue_pct=0.0, gross_margin_pp=0.0, mv_pct=0.0, debt_pct=0.0),
    "Hafif resesyon": dict(revenue_pct=-0.10, gross_margin_pp=-0.01, mv_pct=-0.25, debt_pct=0.0),
    "Ağır resesyon (2008 benzeri)": dict(revenue_pct=-0.25, gross_margin_pp=-0.03, mv_pct=-0.50, debt_pct=0.10),
    "Borçla büyüme / kaldıraç artışı": dict(revenue_pct=0.05, gross_margin_pp=0.0, mv_pct=0.0, debt_pct=0.30),
    "Talep çöküşü (pandemi benzeri)": dict(revenue_pct=-0.40, gross_margin_pp=-0.05, mv_pct=-0.45, debt_pct=0.15),
}


INTEREST_RATE = 0.07   # cost of new debt: roughly a BB-rated US corporate yield


def apply_scenario(raw: dict, revenue_pct: float = 0.0, gross_margin_pp: float = 0.0,
                   mv_pct: float = 0.0, debt_pct: float = 0.0, tax_rate: float = 0.21,
                   interest_rate: float = INTEREST_RATE) -> dict:
    v = complete_identities(pd.DataFrame([raw])).iloc[0].to_dict()
    rev0, cogs0 = v["X16"], v["X2"]
    sga = v["X18"] - cogs0
    rev1 = rev0 * (1 + revenue_pct)
    vc = min(max(cogs0 / rev0, 0.0), 1.0) if rev0 > 0 else 0.0   # variable cost ratio
    fixed_cogs = cogs0 - vc * rev0                                # > 0 only if COGS > revenue
    cogs1 = max(rev1 * (vc - gross_margin_pp), 0.0) + fixed_cogs
    ebitda1 = rev1 - cogs1 - sga
    ebit1 = ebitda1 - v["X3"]
    d_ebit = ebit1 - v["X12"]
    d_debt = v["X17"] * debt_pct
    if d_debt < 0:   # repayment uses the cash left after the operating shock, and only long-term debt
        cash_after_ops = max(v["X1"] + _after_tax(d_ebit, v["X12"], tax_rate), 0.0)
        d_debt = -min(-d_debt, cash_after_ops, max(v["X11"], 0.0))
    d_ni = _after_tax(d_ebit - interest_rate * d_debt, v["X12"], tax_rate)

    out = dict(v)
    out.update(X16=rev1, X9=rev1, X2=cogs1, X13=rev1 - cogs1, X18=cogs1 + sga, X4=ebitda1, X12=ebit1)
    out["X6"] = v["X6"] + d_ni
    out["X15"] = v["X15"] + d_ni
    out["X1"] = max(v["X1"] + d_ni, 0.0)
    out["X10"] = v["X10"] + (out["X1"] - v["X1"])
    # working-capital items move with activity (financed within current assets)
    scale = rev1 / rev0 if rev0 else 1.0
    out["X7"] = v["X7"] * scale
    out["X5"] = v["X5"] * (cogs1 / cogs0 if cogs0 else 1.0)
    wc_items = out["X5"] + out["X7"]
    if wc_items > out["X1"] and wc_items > 0:
        k = out["X1"] / wc_items
        out["X5"] *= k
        out["X7"] *= k
    out["X11"] = v["X11"] + d_debt
    out["X17"] = v["X17"] + d_debt
    out["X1"] += d_debt
    out["X10"] += d_debt
    out["X8"] = v["X8"] * (1 + mv_pct) if v.get("X8") == v.get("X8") else v.get("X8")
    return out


def _after_tax(d_pretax: float, ebit0: float, tax_rate: float) -> float:
    """Net-income effect of a pre-tax change: a loss is deductible only against the profit the firm has."""
    if d_pretax < 0:
        return d_pretax + tax_rate * min(-d_pretax, max(ebit0, 0.0))
    return d_pretax * (1 - tax_rate)
