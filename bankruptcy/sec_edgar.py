"""Live fundamentals from SEC EDGAR (free, no API key) mapped to X1..X18.

Data source: the XBRL "company facts" API of the U.S. Securities and Exchange
Commission (https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json),
which holds every number tagged in a company's 10-K / 10-Q filings.

The SEC asks automated clients to send a descriptive User-Agent with a
contact e-mail. Set it with the environment variable SEC_USER_AGENT or the
Streamlit secret of the same name, e.g. "MyUniversity Research you@mail.com".
Fair-access limit: 10 requests / second; this module makes 1-2 per company.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
import requests

DEFAULT_UA = "BankruptcyRiskResearchApp/2.0 contact@bankruptcy-risk-app.org"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_BASE = "https://data.sec.gov/submissions/"
ANNUAL_FORMS = {"10-K", "10-K/A", "10-KT", "10-K405"}


def _configured_user_agent() -> tuple[str | None, str]:
    """The User-Agent the operator set, and where it came from.

    source is "env" (environment variable), "secrets" (Streamlit secret), "secrets_error"
    (a secrets file exists but is not valid TOML, e.g. a value without quotes) or "default"
    (nothing set, DEFAULT_UA is used)."""
    env = str(os.environ.get("SEC_USER_AGENT") or "").strip()
    broken = False
    try:
        import streamlit as st
        secret = str(st.secrets.get("SEC_USER_AGENT") or "").strip()  # type: ignore[attr-defined]
    except Exception as e:  # no secrets file at all (no cause), or a file that failed to parse (cause set)
        secret, broken = "", e.__cause__ is not None
    if env:
        # Streamlit copies top-level secrets into os.environ when it loads them, so an environment
        # value equal to the secret is the secret itself.
        return env, "secrets" if env == secret else "env"
    if secret:
        return secret, "secrets"
    return None, "secrets_error" if broken else "default"


def user_agent() -> str:
    return _configured_user_agent()[0] or DEFAULT_UA


def user_agent_source() -> str:
    """Where the SEC User-Agent comes from, never the value itself, so the app can show it to anyone."""
    return _configured_user_agent()[1]


def _get(url: str, timeout: float = 20.0) -> dict:
    """GET a SEC JSON endpoint. With the environment variable SEC_CACHE_DIR set (batch
    scripts only; the app does not set it) responses are kept on disk, so a study can be
    re-scored after retraining without downloading everything again."""
    cache = os.environ.get("SEC_CACHE_DIR")
    path = None
    if cache:
        import gzip
        import hashlib
        import json
        path = os.path.join(cache, hashlib.sha1(url.encode()).hexdigest() + ".json.gz")
        if os.path.exists(path):
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict) and data.get("__not_found__"):
                raise LookupError("SEC EDGAR'da bu şirket için XBRL verisi bulunamadı.")
            return data
    r = None
    for attempt in range(4):  # transient errors (rate limit 429, 5xx, dropped connection): back off and retry
        try:
            r = requests.get(url, headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"},
                             timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 ** attempt)
            continue
        break
    if r.status_code == 404:
        if path:
            _cache_write(path, {"__not_found__": True})
        raise LookupError("SEC EDGAR'da bu şirket için XBRL verisi bulunamadı.")
    r.raise_for_status()
    data = r.json()
    if path:
        _cache_write(path, data)
    return data


def _cache_write(path: str, data) -> None:
    import gzip
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def load_ticker_table() -> pd.DataFrame:
    raw = _get(TICKERS_URL)
    t = pd.DataFrame(raw.values()).rename(columns={"cik_str": "cik", "title": "name"})
    t["ticker"] = t["ticker"].str.upper()
    return t[["ticker", "cik", "name"]]


def resolve_company(query: str, table: pd.DataFrame) -> tuple[int, str, str | None]:
    """Ticker, CIK number or (part of) company name -> (cik, name, ticker)."""
    q = query.strip()
    if not q:
        raise LookupError("Bir hisse kodu, CIK veya şirket adı girin.")
    if q.isdigit():
        cik = int(q)
        hit = table[table.cik == cik]
        return cik, (hit.name.iloc[0] if len(hit) else f"CIK {cik}"), (hit.ticker.iloc[0] if len(hit) else None)
    hit = table[table.ticker == q.upper().replace(".", "-")]
    if len(hit):
        r = hit.iloc[0]
        return int(r.cik), r["name"], r.ticker
    hit = table[table.name.str.contains(q, case=False, regex=False)]
    if len(hit):
        r = hit.iloc[0]
        return int(r.cik), r["name"], r.ticker
    raise LookupError(f"'{q}' için şirket bulunamadı. Hisse kodu (ör. AAPL) veya 10 haneli CIK deneyin.")


# ---------------------------------------------------------------------------
# XBRL concept mapping. Lists are in priority order; for revenue the largest
# reported value of the period is used (companies tag sub-totals too).
# ---------------------------------------------------------------------------
REVENUE = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
           "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RevenuesNetOfInterestExpense"]
COGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization"]
DEPR = ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization", "DepreciationAmortizationAndOther"]
EBIT = ["OperatingIncomeLoss"]
PRETAX = ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"]
INTEREST = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense"]
NET_INCOME = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
GROSS_PROFIT = ["GrossProfit"]
SGA = ["SellingGeneralAndAdministrativeExpense"]

CUR_ASSETS = ["AssetsCurrent"]
INVENTORY = ["InventoryNet", "InventoryGross", "InventoryFinishedGoodsNetOfReserves"]
RECEIVABLES = ["AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
               "AccountsNotesAndLoansReceivableNetCurrent", "AccountsAndOtherReceivablesNetCurrent",
               "AccountsReceivableNet"]
ASSETS = ["Assets"]
LTD_NONCURRENT = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations",
                  "LongTermDebtAndFinanceLeaseObligationsNoncurrent" , "LongTermNotesPayable",
                  "LongTermDebtAndCapitalLeaseObligationsNoncurrent", "SeniorLongTermNotes",
                  "ConvertibleNotesPayableNoncurrent", "LongTermLineOfCredit", "OtherLongTermDebtNoncurrent"]
LTD_TOTAL = ["LongTermDebt", "DebtAndCapitalLeaseObligations", "LongTermDebtAndFinanceLeaseObligations"]
LTD_CURRENT = ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent",
               "DebtCurrent"]
CUR_LIAB = ["LiabilitiesCurrent"]
RETAINED = ["RetainedEarningsAccumulatedDeficit"]
LIABILITIES = ["Liabilities"]
LIAB_AND_EQUITY = ["LiabilitiesAndStockholdersEquity"]
# Evidence that a company has borrowings even when its balance sheet debt line uses a
# company-specific (extension) tag, which the companyfacts API does not carry (Ford since 2021).
DEBT_FLOWS = ["ProceedsFromIssuanceOfLongTermDebt", "RepaymentsOfLongTermDebt",
              "ProceedsFromIssuanceOfSeniorLongTermDebt", "RepaymentsOfSeniorDebt"]
# Non-current liabilities that are not borrowings (subtracted when debt is estimated).
NON_DEBT_NONCURRENT = ["OperatingLeaseLiabilityNoncurrent", "DeferredIncomeTaxLiabilitiesNet",
                       "DeferredTaxLiabilitiesNoncurrent", "PensionAndOtherPostretirementDefinedBenefitPlansLiabilitiesNoncurrent",
                       "DefinedBenefitPensionPlanLiabilitiesNoncurrent", "ContractWithCustomerLiabilityNoncurrent",
                       "DeferredRevenueNoncurrent", "OtherLiabilitiesNoncurrent", "AccruedIncomeTaxesNoncurrent"]
EQUITY = ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "StockholdersEquity"]
TEMP_EQUITY = ["TemporaryEquityCarryingAmountAttributableToParent", "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterest"]
SHARES_COVER = ["EntityCommonStockSharesOutstanding"]  # dei
SHARES_BS = ["CommonStockSharesOutstanding"]
SHARES_WAVG = ["WeightedAverageNumberOfSharesOutstandingBasic"]
PUBLIC_FLOAT = ["EntityPublicFloat"]  # dei


def _facts_frame(facts: dict, taxonomy: str, concept: str, unit: str) -> pd.DataFrame | None:
    try:
        rows = facts["facts"][taxonomy][concept]["units"][unit]
    except KeyError:
        return None
    df = pd.DataFrame(rows)
    if df.empty or "form" not in df:
        return None
    df = df[df["form"].isin(ANNUAL_FORMS)].copy()
    if df.empty:
        return None
    df["end"] = pd.to_datetime(df["end"])
    if "start" in df:
        df["start"] = pd.to_datetime(df["start"])
    df["filed"] = pd.to_datetime(df["filed"])
    return df


def _annual_duration(facts, concept, taxonomy="us-gaap", unit="USD") -> pd.Series:
    """Value of a ~12-month flow item keyed by period end (latest filing wins)."""
    df = _facts_frame(facts, taxonomy, concept, unit)
    if df is None or "start" not in df:
        return pd.Series(dtype=float)
    days = (df["end"] - df["start"]).dt.days
    df = df[(days >= 340) & (days <= 380)]
    if df.empty:
        return pd.Series(dtype=float)
    df = df.sort_values("filed").drop_duplicates("end", keep="last")
    return df.set_index("end")["val"].astype(float)


def _instant(facts, concept, taxonomy="us-gaap", unit="USD") -> pd.Series:
    df = _facts_frame(facts, taxonomy, concept, unit)
    if df is None:
        return pd.Series(dtype=float)
    if "start" in df:
        df = df[df["start"].isna()]
    df = df.sort_values("filed").drop_duplicates("end", keep="last")
    return df.set_index("end")["val"].astype(float)


class _Facts:
    """Memoizes parsed concept series of one company-facts document."""

    def __init__(self, raw: dict):
        self.raw = raw
        self._cache: dict = {}

    def dur(self, concept, taxonomy="us-gaap", unit="USD") -> pd.Series:
        k = ("d", concept, taxonomy, unit)
        if k not in self._cache:
            self._cache[k] = _annual_duration(self.raw, concept, taxonomy, unit)
        return self._cache[k]

    def inst(self, concept, taxonomy="us-gaap", unit="USD") -> pd.Series:
        k = ("i", concept, taxonomy, unit)
        if k not in self._cache:
            self._cache[k] = _instant(self.raw, concept, taxonomy, unit)
        return self._cache[k]


def _at(series: pd.Series, end: pd.Timestamp, tol_days: int = 10) -> float:
    if series.empty:
        return np.nan
    if end in series.index:
        return float(series.loc[end])
    diff = np.abs((series.index - end).days)
    i = int(np.argmin(diff))
    return float(series.iloc[i]) if diff[i] <= tol_days else np.nan


@dataclass
class FiscalYear:
    end: date
    fiscal_year: int
    values: dict            # X1..X18 in USD millions (X8 filled later)
    shares: float | None    # shares outstanding (units)
    shares_date: pd.Timestamp | None  # date the share count is expressed at (split basis)
    public_float: float | None  # USD millions
    sources: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    filed: date | None = None  # first 10-K filing date for this fiscal year


def _fiscal_year_label(end: pd.Timestamp) -> int:
    # Compustat convention: FY ending Jan-May belongs to the previous year.
    return end.year if end.month >= 6 else end.year - 1


def _first(fx: _Facts, concepts, end, kind="duration", taxonomy="us-gaap", unit="USD"):
    for c in concepts:
        s = fx.dur(c, taxonomy, unit) if kind == "duration" else fx.inst(c, taxonomy, unit)
        v = _at(s, end)
        if not np.isnan(v):
            return v, c
    return np.nan, None


def _max_of(fx: _Facts, concepts, end):
    best, src = np.nan, None
    for c in concepts:
        v = _at(fx.dur(c), end)
        if not np.isnan(v) and (np.isnan(best) or v > best):
            best, src = v, c
    return best, src


def _shares_near(raw: dict, end: pd.Timestamp):
    """Shares outstanding for fiscal year `end` -> (shares, as-of date, concept).

    The as-of date fixes the stock-split basis of the number: cover-page
    counts are dated a few weeks after year end, and balance-sheet counts
    taken from a later 10-K are restated for splits up to that filing date.
    """
    # 1) cover page of the 10-K for this year (dei), dated after year end
    df = _facts_frame(raw, "dei", "EntityCommonStockSharesOutstanding", "shares")
    if df is not None:
        w = df[(df["end"] >= end - pd.Timedelta(days=5)) & (df["end"] <= end + pd.Timedelta(days=150))]
        if len(w):
            w = w.sort_values(["end", "filed"])
            # several rows on the same date = several share classes -> sum them
            first_date = w["end"].iloc[0]
            same = w[(w["end"] == first_date)].drop_duplicates("val")
            same = same[same["accn"] == same["accn"].iloc[0]] if "accn" in same else same
            return float(same["val"].sum()), first_date, "EntityCommonStockSharesOutstanding"
    # 2) balance sheet count at year end, 3) weighted average for the year
    for concept, is_duration in [("CommonStockSharesOutstanding", False),
                                 ("WeightedAverageNumberOfSharesOutstandingBasic", True)]:
        df = _facts_frame(raw, "us-gaap", concept, "shares")
        if df is None:
            continue
        if is_duration and "start" in df:
            days = (df["end"] - df["start"]).dt.days
            df = df[(days >= 340) & (days <= 380)]
        df = df[(df["end"] - end).abs() <= pd.Timedelta(days=10)]
        if len(df):
            r = df.sort_values("filed").iloc[-1]
            return float(r["val"]), pd.Timestamp(r["filed"]), concept
    return np.nan, None, None


def _estimate_ltd(fx: "_Facts", end, ta: float, tl: float, cl: float) -> tuple[float, str, str]:
    """Long-term debt when no standard debt tag exists for the year.

    With material debt activity in the year (issuance or repayment of long-term debt
    of at least 1 % of total assets) the debt line most likely uses an extension tag:
    estimate it as non-current liabilities minus the non-debt items that are tagged.
    This is an upper bound. Without such activity the company is taken as debt-free.
    """
    flows = [v for v in (_first(fx, [c], end)[0] for c in DEBT_FLOWS) if not np.isnan(v)]
    active = bool(flows) and not np.isnan(ta) and ta > 0 and max(abs(v) for v in flows) >= 0.01 * ta
    if active and not np.isnan(tl) and not np.isnan(cl):
        non_debt = sum(v for v in (_first(fx, [c], end, "instant")[0] for c in NON_DEBT_NONCURRENT)
                       if not np.isnan(v))
        est = max(tl - cl - non_debt, 0.0)
        return est, "tahmin: uzun vadeli yükümlülükler − borç dışı kalemler", (
            "Uzun vadeli borç standart XBRL etiketiyle raporlanmamış (şirkete özel etiket); şirketin borç "
            "ihracı/geri ödemesi olduğu için uzun vadeli yükümlülüklerden tahmin edildi (üst sınır). "
            "10-K'daki gerçek tutarı biliyorsanız veri tablosundan düzeltin.")
    return 0.0, "yok (0 varsayıldı)", ("Uzun vadeli borç etiketi bulunamadı ve önemli borç ihracı/geri ödemesi "
                                       "yok; borçsuz kabul edildi (0).")


def extract_fiscal_years(facts: dict, n_years: int = 6) -> list[FiscalYear]:
    """Map the last `n_years` 10-K fiscal years to the 18 model inputs."""
    raw_facts = facts
    facts = _Facts(raw_facts)
    # Fiscal years = annual net-income periods under ANY of the net-income tags: filers
    # switch tags between years (Ford's FY2025 10-K has ProfitLoss but no NetIncomeLoss),
    # so relying on the first tag found would silently drop the latest year.
    # `filed` = first date each fiscal year appeared in a 10-K (point-in-time information).
    filed: dict = {}
    for c in NET_INCOME:
        df = _facts_frame(raw_facts, "us-gaap", c, "USD")
        if df is None or "start" not in df:
            continue
        df = df[((df["end"] - df["start"]).dt.days.between(340, 380))]
        for e, g in df.groupby("end"):
            f0 = g["filed"].min().date()
            filed[e] = min(filed.get(e, f0), f0)
    assets = facts.inst("Assets")
    if not filed or assets.empty:
        raise LookupError("Şirketin 10-K formunda net kâr / toplam varlık verisi bulunamadı "
                          "(yabancı ihraççı [20-F] veya XBRL öncesi döneme ait olabilir).")
    ends: list = []
    for e in sorted(filed):  # one period end per fiscal year (tags may differ by a few days)
        if np.isnan(_at(assets, e)):
            continue
        if ends and (e - ends[-1]).days < 300:
            ends[-1] = e if filed[e] >= filed[ends[-1]] else ends[-1]
            continue
        ends.append(e)
    ends = ends[-n_years:]
    out = []
    M = 1e6
    for end in ends:
        src, notes = {}, []
        v = {}
        rev, src["X16"] = _max_of(facts, REVENUE, end)
        cogs, src["X2"] = _first(facts, COGS, end)
        gp, gp_src = _first(facts, GROSS_PROFIT, end)
        if np.isnan(rev) and not np.isnan(gp) and not np.isnan(cogs):
            rev, src["X16"] = gp + cogs, "GrossProfit + CostOfRevenue"
        if np.isnan(rev):  # pre-revenue company or a company-specific revenue tag
            rev, src["X16"] = 0.0, "yok (0 varsayıldı)"
            notes.append("Hasılat standart XBRL etiketiyle bulunamadı, 0 varsayıldı (gelir üretmeyen şirket "
                         "olabilir). Gerçek hasılatı biliyorsanız veri tablosundan düzeltin.")
        if np.isnan(cogs) and not np.isnan(gp):
            cogs, src["X2"] = rev - gp, "Revenue - GrossProfit"
        dep, src["X3"] = np.nan, None
        for c in DEPR + ["Depreciation"]:  # D&A cannot be negative: skip net tags dominated by accretion
            val, _ = _first(facts, [c], end)
            if not np.isnan(val) and val >= 0:
                dep, src["X3"] = val, c
                break
        if np.isnan(dep):
            d1, _ = _first(facts, ["Depreciation"], end)
            d2, _ = _first(facts, ["AmortizationOfIntangibleAssets"], end)
            if not np.isnan(d1):
                dep, src["X3"] = d1 + (0 if np.isnan(d2) else d2), "Depreciation + Amortization"
        ebit, src["X12"] = _first(facts, EBIT, end)
        if np.isnan(ebit):
            pt, pts = _first(facts, PRETAX, end)
            it, _ = _first(facts, INTEREST, end)
            if not np.isnan(pt):
                ebit = pt + (0 if np.isnan(it) else it)
                src["X12"] = "PretaxIncome + InterestExpense"
                notes.append("FVÖK, vergi öncesi kâr + faiz gideri olarak türetildi.")
        ni, src["X6"] = _first(facts, NET_INCOME, end)
        if np.isnan(cogs) and rev == 0:
            cogs, src["X2"] = 0.0, "hasılat yok (0)"
        if np.isnan(cogs) and not np.isnan(rev) and not np.isnan(ebit):
            sga, _ = _first(facts, SGA, end)
            if not np.isnan(sga):
                cogs = rev - ebit - (0 if np.isnan(dep) else dep) - sga
                src["X2"] = "Revenue - EBITDA - SG&A"
        if np.isnan(dep):
            dep, src["X3"] = 0.0, "yok (0 varsayıldı)"
            notes.append("Amortisman etiketi bulunamadı, 0 varsayıldı.")

        ca, src["X1"] = _first(facts, CUR_ASSETS, end, "instant")
        inv, src["X5"] = _first(facts, INVENTORY, end, "instant")
        if np.isnan(inv):
            inv, src["X5"] = 0.0, "yok (0 varsayıldı)"
        rec, src["X7"] = _first(facts, RECEIVABLES, end, "instant")
        if np.isnan(rec):
            rec, src["X7"] = 0.0, "yok (0 varsayıldı)"
            notes.append("Ticari alacak etiketi bulunamadı, 0 varsayıldı.")
        ta, src["X10"] = _first(facts, ASSETS, end, "instant")
        ltd, src["X11"] = _first(facts, LTD_NONCURRENT, end, "instant")
        if np.isnan(ltd):
            tot, tsrc = _first(facts, LTD_TOTAL, end, "instant")
            cur, _ = _first(facts, LTD_CURRENT, end, "instant")
            if not np.isnan(tot):
                ltd = tot - (0 if np.isnan(cur) else cur)
                src["X11"] = f"{tsrc} - current portion"
        cl, src["X14"] = _first(facts, CUR_LIAB, end, "instant")
        re_, src["X15"] = _first(facts, RETAINED, end, "instant")
        tl, src["X17"] = _first(facts, LIABILITIES, end, "instant")
        if np.isnan(tl):
            le, _ = _first(facts, LIAB_AND_EQUITY, end, "instant")
            eq, _ = _first(facts, EQUITY, end, "instant")
            te, _ = _first(facts, TEMP_EQUITY, end, "instant")
            if not np.isnan(le) and not np.isnan(eq):
                tl = le - eq - (0 if np.isnan(te) else te)
                src["X17"] = "Liabilities&Equity - Equity"
        if np.isnan(ltd):
            ltd, src["X11"], note = _estimate_ltd(facts, end, ta, tl, cl)
            notes.append(note)
        if np.isnan(ca):
            notes.append("Şirket sınıflandırılmamış bilanço raporluyor (dönen varlık / kısa vadeli "
                         "yükümlülük ayrımı yok). Banka, sigorta veya GYO ise modelin eğitim evreni dışındadır.")
        if np.isnan(re_):
            notes.append("Geçmiş yıllar kârları bulunamadı.")

        v["X1"], v["X2"], v["X3"], v["X5"], v["X6"], v["X7"] = ca, cogs, dep, inv, ni, rec
        v["X10"], v["X11"], v["X12"], v["X14"], v["X15"], v["X16"], v["X17"] = ta, ltd, ebit, cl, re_, rev, tl
        v = {k: (x / M if x is not None and not np.isnan(x) else np.nan) for k, x in v.items()}
        v["X9"] = v["X16"]
        v["X4"] = v["X12"] + v["X3"]
        v["X13"] = v["X16"] - v["X2"]
        v["X18"] = v["X16"] - v["X4"]
        v["X8"] = np.nan

        shares, shares_date, s_src = _shares_near(raw_facts, end)
        pf = _public_float_for(raw_facts, end)
        if not np.isnan(pf):
            pf = _sane_public_float(pf / M, v, notes)
        src["shares"] = s_src
        out.append(FiscalYear(end=end.date(), fiscal_year=_fiscal_year_label(end), values=v,
                              shares=None if np.isnan(shares) else shares, shares_date=shares_date,
                              public_float=None if np.isnan(pf) else pf, sources=src, notes=notes,
                              filed=filed.get(end)))
    return out


def _public_float_for(raw: dict, end: pd.Timestamp) -> float:
    """Public float reported on the cover page of the 10-K for the year ending `end`.

    The cover reports the float at the end of the second fiscal quarter, but some
    filers tag that date wrongly (Hertz's FY2019 10-K dates it 2018-06-30). So the
    value is taken from the annual report filed 0-200 days after `end`; only when no
    such filing carries one is it matched by its reported date (within the year).
    """
    df = _facts_frame(raw, "dei", "EntityPublicFloat", "USD")
    if df is None:
        return np.nan
    lag = (df["filed"] - end).dt.days
    own = df[(lag >= 0) & (lag <= 200)]
    if len(own):
        first = own.sort_values("filed")
        first = first[first["filed"] == first["filed"].iloc[0]]
        return float(first.sort_values("end")["val"].iloc[-1])
    win = df[(df["end"] > end - pd.Timedelta(days=370)) & (df["end"] <= end)]
    if len(win):
        return float(win.sort_values(["end", "filed"])["val"].iloc[-1])
    return np.nan


def _sane_public_float(pf: float, v: dict, notes: list) -> float:
    """Guard against XBRL scale errors (e.g. a value tagged in thousands as dollars).

    A float above 25x the larger of total assets and revenue is implausible for a
    company in this model's universe; if dividing by 1,000 makes it plausible the
    filing used the wrong scale (seen in real filings), otherwise it is dropped.
    """
    size = np.nanmax([v.get("X10", np.nan), v.get("X16", np.nan), 1.0])
    if pf <= 25 * size:
        return pf
    if pf / 1000 <= 25 * size:
        notes.append("SEC 'public float' değeri 1.000 kat ölçek hatasıyla etiketlenmiş; düzeltildi.")
        return pf / 1000
    notes.append("SEC 'public float' değeri tutarsız olduğu için kullanılmadı.")
    return np.nan


def company_facts(cik: int) -> dict:
    return _get(FACTS_URL.format(cik=cik))


def company_submissions(cik: int) -> dict:
    """Company profile (SIC industry code, name history) and filing index."""
    return _get(SUBMISSIONS_URL.format(cik=cik))


def is_financial_sic(sic) -> bool:
    """Banks, insurers, brokers, REITs, funds and blank-check shells (SIC 6000-6799)."""
    try:
        return 6000 <= int(sic) <= 6799
    except (TypeError, ValueError):
        return False


def _filing_index(block: dict) -> pd.DataFrame:
    cols = [c for c in ("form", "filingDate", "items") if c in block]
    return pd.DataFrame({c: block[c] for c in cols})


def bankruptcy_filings(sub: dict, since: date | None = None, max_pages: int = 3) -> list[date]:
    """Dates of 8-K reports under Item 1.03 "Bankruptcy or Receivership".

    The filing index holds the latest ~1,000 filings; older pages (newest first) are
    fetched only when they reach back to `since`, at most `max_pages` of them. Heavy
    filers (large banks: 70+ pages of prospectuses) are thus cut short; companies
    near bankruptcy file far less, so their notices stay within reach.
    """
    frames = [_filing_index(sub.get("filings", {}).get("recent", {}))]
    pages = [f for f in sub.get("filings", {}).get("files", [])
             if since is None or pd.Timestamp(f.get("filingTo", "1900-01-01")).date() >= since]
    for f in pages[:max_pages]:
        try:
            frames.append(_filing_index(_get(SUBMISSIONS_BASE + f["name"])))
        except Exception:
            pass
    df = pd.concat(frames, ignore_index=True)
    if df.empty or "items" not in df:
        return []
    m = df["form"].isin(["8-K", "8-K/A"]) & df["items"].fillna("").str.contains(r"(?:^|,)\s*1\.03\b")
    return sorted(set(pd.to_datetime(df.loc[m, "filingDate"]).dt.date))


# ---------------------------------------------------------------------------
# Market value: price at fiscal-year end x shares outstanding
# ---------------------------------------------------------------------------
def price_history(ticker: str) -> tuple[pd.Series, pd.Series] | None:
    """Daily close (split-adjusted) and split events from Yahoo Finance, if available."""
    try:
        import yfinance as yf
    except ImportError:
        return None
    try:
        t = yf.Ticker(ticker)
        h = t.history(period="max", auto_adjust=False)
        if h is None or h.empty:
            return None
        close = h["Close"].copy()
        close.index = close.index.tz_localize(None)
        splits = t.splits.copy() if t.splits is not None else pd.Series(dtype=float)
        if len(splits):
            splits.index = splits.index.tz_localize(None)
        return close, splits
    except Exception:
        return None


CURRENCIES = {"USD": "ABD doları", "TRY": "Türk lirası", "EUR": "Euro", "GBP": "İngiliz sterlini",
              "JPY": "Japon yeni", "CHF": "İsviçre frangı", "CAD": "Kanada doları"}


def fx_per_usd(ccy: str, year: int) -> tuple[float, pd.Timestamp] | None:
    """Units of `ccy` per 1 USD at the last trading day of `year` (Yahoo Finance '<CCY>=X').

    One closing rate per fiscal year keeps every ratio of that year's statements
    unchanged; only the size measures (USD amounts) depend on it.
    """
    if ccy == "USD":
        return 1.0, pd.Timestamp(year=year, month=12, day=31)
    try:
        import yfinance as yf
        end = pd.Timestamp(year=year, month=12, day=31)
        h = yf.Ticker(f"{ccy}=X").history(start=end - pd.Timedelta(days=21), end=end + pd.Timedelta(days=1),
                                          auto_adjust=False)
        if h is None or h.empty:  # current or future year: latest available rate
            h = yf.Ticker(f"{ccy}=X").history(period="10d", auto_adjust=False)
        if h is None or h.empty:
            return None
        close = h["Close"].dropna()
        close.index = close.index.tz_localize(None)
        if close.empty or close.iloc[-1] <= 0:
            return None
        return float(close.iloc[-1]), close.index[-1]
    except Exception:
        return None


def _split_factor_after(splits: pd.Series, when: pd.Timestamp) -> float:
    if splits is None or not len(splits):
        return 1.0
    later = splits[splits.index > when]
    return float(np.prod(later.values)) if len(later) else 1.0


def adjusted_close_at(close: pd.Series, when: pd.Timestamp) -> float | None:
    s = close[close.index <= when]
    if s.empty or (when - s.index[-1]).days > 10:
        return None
    return float(s.iloc[-1])


def latest_price(close: pd.Series) -> tuple[float, pd.Timestamp] | None:
    if close is None or close.empty:
        return None
    return float(close.iloc[-1]), close.index[-1]


def fill_market_values(years: list[FiscalYear], ticker: str | None) -> dict:
    """Fill X8 (market value, USD millions) for every fiscal year.

    Yahoo closes are adjusted for all later splits. With N shares counted at
    date d, the market value at year end t is  close_adj(t) * N * splits(after d),
    which is correct whether or not a split happened between t and d.
    """
    info = {"price_source": None, "latest_price": None, "latest_date": None}
    ph = price_history(ticker) if ticker else None
    for fy in years:
        mv = np.nan
        if ph is not None and fy.shares and fy.shares_date is not None:
            close, splits = ph
            c = adjusted_close_at(close, pd.Timestamp(fy.end))
            if c is not None:
                shares_now_basis = fy.shares * _split_factor_after(splits, pd.Timestamp(fy.shares_date))
                mv = c * shares_now_basis / 1e6
                px_then = c * _split_factor_after(splits, pd.Timestamp(fy.end))
                fy.sources["X8"] = (f"Yahoo Finance: {fy.end} kapanışı {px_then:,.2f} $ × "
                                    f"{mv * 1e6 / px_then / 1e6:,.1f} mn hisse")
                info["price_source"] = "Yahoo Finance"
        if np.isnan(mv) and fy.public_float:
            mv = fy.public_float
            fy.sources["X8"] = "SEC halka açık piyasa değeri (EntityPublicFloat)"
            fy.notes.append("Piyasa değeri için SEC 'public float' kullanıldı (iştirak payları hariç; "
                            "gerçek değerin altında olabilir).")
        fy.values["X8"] = mv
    if ph is not None:
        lp = latest_price(ph[0])
        if lp:
            info["latest_price"], info["latest_date"] = lp
    return info


def years_to_frame(years: list[FiscalYear]) -> pd.DataFrame:
    rows = []
    for fy in years:
        r = {"fiscal_year": fy.fiscal_year, "period_end": fy.end, "filed": fy.filed, **fy.values}
        rows.append(r)
    return pd.DataFrame(rows)
