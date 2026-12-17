"""Core checks.  Run:  python -m pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankruptcy import sec_edgar as sec
from bankruptcy.features import (PREV_INPUT_COLS, RAW_COLS, complete_identities, dynamic_features,
                                 panel_with_lags, static_features)
from bankruptcy.labels import add_event_columns, horizon_label, stack_horizons
from bankruptcy.scenario import apply_scenario
from bankruptcy.validation import ERROR, check_statement

ROOT = Path(__file__).resolve().parents[1]
HEALTHY = {"X1": 3020.2, "X2": 5845.9, "X3": 248.9, "X5": 1406.5, "X6": 605.9, "X7": 1223.1, "X8": 13657.2,
           "X10": 5694.3, "X11": 1840.9, "X12": 1214.3, "X14": 1628.9, "X15": 6841.3, "X16": 10137.2,
           "X17": 3788.5}
DISTRESSED = {"X1": 423.3, "X2": 373.0, "X3": 61.1, "X5": 8.3, "X6": -103.1, "X7": 65.2, "X8": 35.7,
              "X10": 1214.3, "X11": 0.0, "X12": 88.0, "X14": 2141.0, "X15": -1867.6, "X16": 569.4, "X17": 2352.2}


def test_identities_fill_derived_items():
    d = complete_identities(pd.DataFrame([HEALTHY])).iloc[0]
    assert d.X9 == d.X16
    assert d.X4 == pytest.approx(d.X12 + d.X3)
    assert d.X13 == pytest.approx(d.X16 - d.X2)
    assert d.X18 == pytest.approx(d.X16 - d.X4)


def test_features_are_scale_free():
    a = static_features(pd.DataFrame([HEALTHY]), year=2018)
    b = static_features(pd.DataFrame([{k: v * 10 for k, v in HEALTHY.items()}]), year=2018)
    size = [c for c in a.columns if c.startswith("log_")]
    pd.testing.assert_frame_equal(a.drop(columns=size), b.drop(columns=size))


def test_division_by_zero_gives_nan_not_inf():
    f = static_features(pd.DataFrame([{**HEALTHY, "X14": 0.0, "X16": 0.0}]), year=2018)
    assert not np.isinf(f.to_numpy(dtype=float)).any()


def test_zero_scenario_is_identity():
    base = complete_identities(pd.DataFrame([HEALTHY])).iloc[0].to_dict()
    out = apply_scenario(HEALTHY)
    for c in RAW_COLS:
        assert out[c] == pytest.approx(base[c], rel=1e-9, abs=1e-9), c


def test_revenue_shock_keeps_balance_sheet_consistent():
    out = apply_scenario(HEALTHY, revenue_pct=-0.3, debt_pct=0.2)
    assert out["X12"] < HEALTHY["X12"]                      # operating leverage
    assert out["X1"] <= out["X10"] + 1e-9                    # CA <= TA
    assert out["X14"] <= out["X17"] + 1e-9                   # CL <= TL
    assert out["X5"] + out["X7"] <= out["X1"] + 1e-9


def test_new_debt_costs_interest_and_repayment_saves_it():
    base = complete_identities(pd.DataFrame([HEALTHY])).iloc[0]
    up = apply_scenario(HEALTHY, debt_pct=0.2, interest_rate=0.07)
    d = HEALTHY["X17"] * 0.2
    assert up["X12"] == pytest.approx(base["X12"])                     # EBIT is before interest
    assert up["X6"] == pytest.approx(base["X6"] - 0.07 * d * (1 - 0.21))
    assert up["X17"] == pytest.approx(base["X17"] + d) and up["X11"] == pytest.approx(base["X11"] + d)
    assert up["X1"] == pytest.approx(base["X1"] + d - 0.07 * d * (1 - 0.21))
    down = apply_scenario(HEALTHY, debt_pct=-0.2)
    assert down["X6"] > base["X6"] and down["X17"] < base["X17"] and down["X1"] >= 0


def test_validation_catches_errors_and_units():
    assert any(l == ERROR for l, _ in check_statement({**HEALTHY, "X1": HEALTHY["X10"] * 2}))
    assert any(l == ERROR for l, _ in check_statement({**HEALTHY, "X10": -5}))
    assert any("birim hatası" in m for _, m in check_statement({k: v * 1e6 for k, v in HEALTHY.items()}))
    assert any("birim hatası" in m for _, m in check_statement({k: v * 1e-6 for k, v in HEALTHY.items()}))
    assert not [m for l, m in check_statement(HEALTHY) if l == ERROR]
    # unclassified balance sheet (no current items): scored, with a warning
    unclassified = check_statement({**HEALTHY, "X1": np.nan, "X14": np.nan})
    assert not [m for l, m in unclassified if l == ERROR]
    assert any("sınıflandırılmamış" in m for _, m in unclassified)


def test_split_adjusted_market_value():
    # close is adjusted for a 3:1 split on 2024-02-26; shares counted after the split
    idx = pd.to_datetime(["2024-01-31", "2024-03-01"])
    close = pd.Series([55.0, 58.0], index=idx)               # adjusted (actual price on 01-31 was 165)
    splits = pd.Series([3.0], index=pd.to_datetime(["2024-02-26"]))
    fy = sec.FiscalYear(end=pd.Timestamp("2024-01-31").date(), fiscal_year=2023, values={"X8": np.nan},
                        shares=8.07e9, shares_date=pd.Timestamp("2024-03-15"), public_float=None)
    # monkeypatch the price source
    orig = sec.price_history
    sec.price_history = lambda t: (close, splits)
    try:
        sec.fill_market_values([fy], "WMT")
    finally:
        sec.price_history = orig
    assert fy.values["X8"] == pytest.approx(55.0 * 8.07e9 / 1e6)   # = 165 $ x 2.69 bn pre-split shares


def test_public_float_scale_error_is_fixed():
    notes = []
    assert sec._sane_public_float(149147.7, {"X10": 2020.0, "X16": 2170.0}, notes) == pytest.approx(149.1477)
    assert notes


def test_public_float_is_read_from_that_years_10k_even_if_misdated():
    # Hertz FY2019 10-K tagged its float with the previous year's date (2018-06-30)
    rows = [{"end": "2018-06-30", "val": 838e6, "form": "10-K", "filed": "2019-02-25", "accn": "a"},
            {"end": "2018-06-30", "val": 897e6, "form": "10-K", "filed": "2020-02-25", "accn": "b"},
            {"end": "2020-06-30", "val": 220e6, "form": "10-K", "filed": "2021-02-26", "accn": "c"}]
    facts = {"facts": {"dei": {"EntityPublicFloat": {"units": {"USD": rows}}}}}
    assert sec._public_float_for(facts, pd.Timestamp("2019-12-31")) == 897e6
    assert sec._public_float_for(facts, pd.Timestamp("2018-12-31")) == 838e6
    assert np.isnan(sec._public_float_for(facts, pd.Timestamp("2022-12-31")))


def test_horizon_labels_and_censoring():
    df = pd.DataFrame({"company_name": ["A"] * 4 + ["B"] * 3, "status_label": ["failed"] * 4 + ["alive"] * 3,
                       "year": [2010, 2011, 2012, 2013, 2016, 2017, 2018], **{c: 1.0 for c in RAW_COLS}})
    d = add_event_columns(df)
    y1, _ = horizon_label(d, 1)
    assert y1.tolist() == [0, 0, 0, 1, 0, 0, 0]               # only the last statement before the filing
    y3, res3 = horizon_label(d, 3)
    assert y3.tolist() == [0, 1, 1, 1, 0, 0, 0]
    st = stack_horizons(d, [3], cutoff=2019)
    assert set(st.loc[st.company_name == "B", "year"]) == {2016}  # 2017+3 > 2019 is not yet known


def test_recent_rows_are_not_selected_by_their_outcome():
    # A files in 2014 (last statement 2013). At cutoff 2014 the 3-year windows of 2012-2013
    # are still open for every company, so A's 2012-2013 rows must be dropped like B's,
    # not kept just because A has already failed.
    df = pd.DataFrame({"company_name": ["A"] * 4 + ["B"] * 4, "status_label": ["failed"] * 4 + ["alive"] * 4,
                       "year": [2010, 2011, 2012, 2013] * 2, **{c: 1.0 for c in RAW_COLS}})
    st = stack_horizons(add_event_columns(df), [1, 2, 3], cutoff=2014)
    assert (st["year"] + st["horizon"] <= 2014).all()
    for h in (1, 2, 3):  # same years kept for the failed and the surviving company
        g = st[st.horizon == h]
        assert set(g.loc[g.company_name == "A", "year"]) == set(g.loc[g.company_name == "B", "year"])


def test_lags_require_consecutive_years():
    df = pd.DataFrame({"company_name": ["A", "A", "A"], "year": [2010, 2011, 2013], **{c: 1.0 for c in RAW_COLS}})
    _, has_prev = panel_with_lags(df)
    assert has_prev.tolist() == [False, True, False]


@pytest.mark.skipif(not (ROOT / "models" / "model_card.json").exists(), reason="models not trained")
def test_model_orders_risk_and_term_structure():
    from bankruptcy.model import RiskModel
    m = RiskModel(ROOT / "models")
    p = m.predict(pd.DataFrame([HEALTHY, DISTRESSED]), years=[2016, 2014])
    assert (p.pd_1y <= p.pd_2y + 1e-9).all() and (p.pd_2y <= p.pd_3y + 1e-9).all()
    assert p.pd_1y[1] > 20 * p.pd_1y[0]
    assert p.grade[0] in ("AA", "A") and p.grade[1] in ("CCC", "CC-C")
    # private company (no market value) uses the book-only model
    q = m.predict(pd.DataFrame([{**DISTRESSED, "X8": 0.0}]), years=2014)
    assert q.variant[0].startswith("book")
    tab, base = m.explain(pd.DataFrame([DISTRESSED]), None, 2014)
    pd1 = 1 / (1 + np.exp(-(tab.contribution.sum() + base)))
    assert pd1 == pytest.approx(m.predict(pd.DataFrame([DISTRESSED]), years=2014).pd_1y[0], rel=1e-4)


def test_revenue_drop_never_shrinks_a_loss():
    # early-stage firm: cost of revenue far above revenue (biotech / pre-revenue style)
    firm = {**DISTRESSED, "X16": 20.0, "X2": 180.0, "X3": 5.0, "X12": -300.0, "X6": -320.0}
    for shock in (-0.1, -0.5, -0.9):
        s = apply_scenario(firm, revenue_pct=shock)
        assert s["X12"] <= firm["X12"] + 1e-9 and s["X6"] <= firm["X6"] + 1e-9
    healthy = apply_scenario(HEALTHY, revenue_pct=-0.3)
    assert healthy["X12"] < HEALTHY["X12"] and healthy["X6"] < HEALTHY["X6"]


def test_loss_making_firm_gets_no_tax_shield_on_extra_losses():
    firm = {**DISTRESSED, "X12": -50.0}
    s = apply_scenario(firm, revenue_pct=-0.2)
    assert s["X6"] - firm["X6"] == pytest.approx(s["X12"] - firm["X12"])


def test_previous_year_items_of_manual_form_are_sufficient():
    df = complete_identities(pd.read_csv(ROOT / "american_bankruptcy_temizlenmis.csv", sep=";", nrows=4000))
    prev, has_prev = panel_with_lags(df)
    rows = has_prev.to_numpy()
    cur, full = df.loc[rows, RAW_COLS], prev.loc[rows, RAW_COLS]
    only = full.copy()
    only[[c for c in RAW_COLS if c not in PREV_INPUT_COLS]] = np.nan
    yr = df.loc[rows, "year"]
    a = dynamic_features(cur, full, year=yr, prev_year=yr - 1)
    b = dynamic_features(cur, only, year=yr, prev_year=yr - 1)
    pd.testing.assert_frame_equal(a, b)


def test_fiscal_years_survive_a_net_income_tag_switch():
    # Ford's FY2025 10-K tagged ProfitLoss but not NetIncomeLoss
    def dur(y, v, filed):
        return {"start": f"{y}-01-01", "end": f"{y}-12-31", "val": v, "form": "10-K", "filed": filed}

    def inst(y, v, filed):
        return {"end": f"{y}-12-31", "val": v, "form": "10-K", "filed": filed}

    facts = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [dur(2023, 5e9, "2024-02-07"), dur(2024, 6e9, "2025-02-06")]}},
        "ProfitLoss": {"units": {"USD": [dur(2024, 6.1e9, "2025-02-06"), dur(2025, -8e9, "2026-02-11")]}},
        "Assets": {"units": {"USD": [inst(y, 2.7e11, f"{y + 1}-02-10") for y in (2023, 2024, 2025)]}},
    }}}
    ys = sec.extract_fiscal_years(facts, 5)
    assert [y.fiscal_year for y in ys] == [2023, 2024, 2025]
    assert ys[-1].values["X6"] == pytest.approx(-8000.0)
    assert str(ys[-1].filed) == "2026-02-11"


def test_bankruptcy_notices_are_read_from_8k_item_1_03():
    sub = {"filings": {"recent": {"form": ["8-K", "10-K", "8-K", "8-K"],
                                  "filingDate": ["2020-05-26", "2020-03-01", "2020-06-01", "2021-06-16"],
                                  "items": ["1.03,7.01,9.01", "", "2.02,9.01", "1.03"]}, "files": []}}
    assert [str(d) for d in sec.bankruptcy_filings(sub)] == ["2020-05-26", "2021-06-16"]
    assert sec.is_financial_sic("6021") and not sec.is_financial_sic("3711") and not sec.is_financial_sic(None)


def test_long_term_debt_is_estimated_only_when_the_company_borrows():
    def dur(c, v):
        return {c: {"units": {"USD": [{"start": "2025-01-01", "end": "2025-12-31", "val": v, "form": "10-K",
                                       "filed": "2026-02-11"}]}}}

    def inst(c, v):
        return {c: {"units": {"USD": [{"end": "2025-12-31", "val": v, "form": "10-K", "filed": "2026-02-11"}]}}}

    base = {**dur("NetIncomeLoss", 1e9), **inst("Assets", 100e9), **inst("Liabilities", 80e9),
            **inst("LiabilitiesCurrent", 30e9), **inst("OperatingLeaseLiabilityNoncurrent", 5e9)}
    # debt line under a company-specific tag, but the company issued long-term debt this year
    borrower = sec.extract_fiscal_years({"facts": {"us-gaap": {**base, **dur("ProceedsFromIssuanceOfLongTermDebt", 9e9)}}}, 1)[0]
    assert borrower.values["X11"] == pytest.approx(80e3 - 30e3 - 5e3)
    assert borrower.sources["X11"].startswith("tahmin")
    # no debt tag and no borrowing activity: debt-free
    debt_free = sec.extract_fiscal_years({"facts": {"us-gaap": base}}, 1)[0]
    assert debt_free.values["X11"] == 0.0


def test_missing_revenue_tag_does_not_block_the_analysis():
    def dur(c, v):
        return {c: {"units": {"USD": [{"start": "2025-01-01", "end": "2025-12-31", "val": v, "form": "10-K",
                                       "filed": "2026-03-01"}]}}}

    def inst(c, v):
        return {c: {"units": {"USD": [{"end": "2025-12-31", "val": v, "form": "10-K", "filed": "2026-03-01"}]}}}

    base = {**dur("NetIncomeLoss", -50e6), **dur("OperatingIncomeLoss", -52e6), **inst("Assets", 80e6),
            **inst("Liabilities", 30e6), **inst("AssetsCurrent", 60e6), **inst("LiabilitiesCurrent", 20e6),
            **dur("SellingGeneralAndAdministrativeExpense", 20e6)}
    # pre-revenue biotech: no revenue line at all, net accretion makes the first D&A tag negative
    fy = sec.extract_fiscal_years({"facts": {"us-gaap": {**base, **dur("DepreciationAmortizationAndAccretionNet", -3e5),
                                                         **dur("Depreciation", 2e5)}}}, 1)[0]
    assert fy.values["X16"] == 0.0 and fy.values["X2"] == 0.0
    assert fy.values["X3"] == pytest.approx(0.2)
    assert not any(lvl == ERROR for lvl, _ in check_statement(fy.values))
    # revenue reported only through gross profit + cost of revenue
    fy2 = sec.extract_fiscal_years({"facts": {"us-gaap": {**base, **dur("GrossProfit", 10e6),
                                                          **dur("CostOfRevenue", 30e6)}}}, 1)[0]
    assert fy2.values["X16"] == pytest.approx(40.0)


def test_sec_contact_source_is_reported_without_the_value(monkeypatch):
    import streamlit as st

    class NoSecretsFile:  # Streamlit raises without a cause when there is no secrets file
        def get(self, key, default=None):
            raise RuntimeError("no secrets file")

    class BrokenSecretsFile:  # ...and with the TOML error as the cause when the file does not parse
        def get(self, key, default=None):
            raise RuntimeError("could not parse") from ValueError("value without quotes")

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(st, "secrets", NoSecretsFile())
    assert sec.user_agent_source() == "default" and sec.user_agent() == sec.DEFAULT_UA
    monkeypatch.setattr(st, "secrets", BrokenSecretsFile())
    assert sec.user_agent_source() == "secrets_error" and sec.user_agent() == sec.DEFAULT_UA
    monkeypatch.setattr(st, "secrets", {"SEC_USER_AGENT": "   "})
    assert sec.user_agent_source() == "default"
    monkeypatch.setattr(st, "secrets", {"SEC_USER_AGENT": " Uni Lab lab@uni.edu "})
    assert sec.user_agent_source() == "secrets" and sec.user_agent() == "Uni Lab lab@uni.edu"
    monkeypatch.setenv("SEC_USER_AGENT", "Uni Lab lab@uni.edu")  # Streamlit copies secrets into os.environ
    assert sec.user_agent_source() == "secrets"
    monkeypatch.setenv("SEC_USER_AGENT", "Env Lab env@uni.edu")  # a different environment variable wins
    assert sec.user_agent_source() == "env" and sec.user_agent() == "Env Lab env@uni.edu"
