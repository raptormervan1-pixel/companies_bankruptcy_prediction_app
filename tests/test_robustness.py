"""Robustness tests: random, extreme and incomplete statements never break the model.

    python -m pytest -q tests/test_robustness.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bankruptcy.features import INPUT_COLS, PREV_INPUT_COLS
from bankruptcy.model import RiskModel
from bankruptcy.scenario import PRESETS, apply_scenario
from bankruptcy.validation import ERROR, check_statement

ROOT = Path(__file__).resolve().parents[1]
MODEL = RiskModel(ROOT / "models")
GRADES = {g["grade"] for g in MODEL.grades}


def random_statements(n: int, seed: int = 0) -> pd.DataFrame:
    """Internally consistent but otherwise random companies, from start-ups to giants."""
    r = np.random.default_rng(seed)
    u = lambda lo, hi: r.uniform(lo, hi, n)  # noqa: E731
    ta = 10 ** u(-1, 5.5)
    tl = ta * u(0.05, 2.0)
    cl = tl * u(0.1, 1.0)
    ltd = (tl - cl) * u(0, 1)
    ca = ta * u(0.02, 0.9)
    rev = ta * u(0, 3) * (r.random(n) > 0.05)          # 5 % without revenue
    cogs = rev * u(0.1, 1.3)
    ebit = rev * u(-1.0, 0.35) - ta * u(0, 0.05)
    ni = ebit - ta * u(-0.02, 0.1)
    return pd.DataFrame({
        "X1": ca, "X2": cogs, "X3": ta * u(0, 0.1), "X5": ca * u(0, 0.5), "X6": ni, "X7": ca * u(0, 0.5),
        "X8": ta * 10 ** u(-2.5, 1.5), "X10": ta, "X11": ltd, "X12": ebit, "X14": cl, "X15": ta * u(-3, 0.9),
        "X16": rev, "X17": tl})


def check_output(out: pd.DataFrame) -> None:
    pds = out[["pd_1y", "pd_2y", "pd_3y"]].to_numpy()
    assert np.isfinite(pds).all()
    assert ((pds >= 0) & (pds <= 1)).all()
    assert (pds[:, 0] <= pds[:, 1] + 1e-9).all() and (pds[:, 1] <= pds[:, 2] + 1e-9).all(), "PD must grow with horizon"
    assert set(out.grade) <= GRADES
    assert out.percentile.between(0, 100).all()


def test_two_thousand_random_companies_with_and_without_previous_year():
    cur = random_statements(2000, seed=1)
    prev = random_statements(2000, seed=2)
    check_output(MODEL.predict(cur, prev, years=2020))
    check_output(MODEL.predict(cur, None, years=2020))
    assert set(MODEL.predict(cur, prev, years=2020).variant) == {"market_dynamic"}
    assert set(MODEL.predict(cur.assign(X8=np.nan), None, years=2020).variant) == {"book_static"}


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3, 1e7])
def test_extreme_magnitudes_give_finite_results(scale):
    cur = random_statements(200, seed=3) * scale
    check_output(MODEL.predict(cur, cur * 0.9, years=2020))


def test_degenerate_statements_do_not_crash():
    base = random_statements(1, seed=4).iloc[0].to_dict()
    cases = [
        {**base, "X16": 0.0, "X2": 0.0},                        # no revenue
        {**base, "X17": 0.0, "X14": 0.0, "X11": 0.0},           # no liabilities
        {**base, "X17": base["X10"] * 5},                       # deeply negative equity
        {**base, "X6": -base["X10"] * 3, "X12": -base["X10"]},  # loss three times the assets
        {**base, "X1": np.nan, "X14": np.nan},                  # unclassified balance sheet
        {**base, "X8": 0.0},                                    # no market value
        {**base, "X3": 0.0, "X5": 0.0, "X7": 0.0, "X11": 0.0},  # empty optional lines
    ]
    out = MODEL.predict(pd.DataFrame(cases), None, years=2022)
    check_output(out)


@pytest.mark.parametrize("col", INPUT_COLS)
def test_every_missing_item_is_either_rejected_or_scored(col):
    row = random_statements(1, seed=5).iloc[0].to_dict()
    row[col] = np.nan
    errors = [m for lvl, m in check_statement(row) if lvl == ERROR]
    if errors:
        assert col in " ".join(errors)
    else:
        check_output(MODEL.predict(pd.DataFrame([row]), None, years=2022))


def test_predictions_are_deterministic_and_batch_equals_single():
    cur, prev = random_statements(60, seed=6), random_statements(60, seed=7)
    a = MODEL.predict(cur, prev, years=2019)
    b = MODEL.predict(cur, prev, years=2019)
    pd.testing.assert_frame_equal(a, b)
    single = pd.concat([MODEL.predict(cur.iloc[[i]], prev.iloc[[i]], years=2019) for i in range(len(cur))],
                       ignore_index=True)
    assert np.allclose(single.pd_1y, a.pd_1y, rtol=0, atol=1e-7)
    order = np.random.default_rng(0).permutation(len(cur))
    shuffled = MODEL.predict(cur.iloc[order], prev.iloc[order], years=2019)
    assert np.allclose(shuffled.pd_1y.to_numpy(), a.pd_1y.to_numpy()[order], rtol=0, atol=1e-7)


def test_previous_year_columns_are_enough_for_the_trend_model():
    cur, prev = random_statements(50, seed=8), random_statements(50, seed=9)
    full = MODEL.predict(cur, prev, years=2021)
    slim = MODEL.predict(cur, prev[PREV_INPUT_COLS], years=2021)
    assert np.allclose(full.pd_1y, slim.pd_1y, atol=1e-7)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_stress_scenarios_on_random_companies(preset):
    cur = random_statements(150, seed=10)
    cur = cur[cur.X16 > 0].reset_index(drop=True)
    shocked = pd.DataFrame([apply_scenario(r, **PRESETS[preset]) for r in cur.to_dict(orient="records")])
    check_output(MODEL.predict(shocked[cur.columns], None, years=2023))


@pytest.fixture(scope="module")
def real_companies():
    d = pd.read_csv(ROOT / "american_bankruptcy_temizlenmis.csv", sep=";")
    s = d[(d.year >= 2015) & (d.X16 > 0)].sample(1500, random_state=0).reset_index(drop=True)
    return s[INPUT_COLS], s.year.to_numpy()


@pytest.mark.parametrize("label, kwargs", [
    ("Hafif resesyon", PRESETS["Hafif resesyon"]),
    ("Ağır resesyon", PRESETS["Ağır resesyon (2008 benzeri)"]),
    ("Talep çöküşü", PRESETS["Talep çöküşü (pandemi benzeri)"]),
    ("Faizli borç artışı", dict(debt_pct=0.30)),
])
def test_adverse_scenarios_raise_risk_for_most_real_companies(real_companies, label, kwargs):
    cur, years = real_companies
    base = MODEL.predict(cur, None, years=years).pd_1y
    shocked = pd.DataFrame([apply_scenario(r, **kwargs) for r in cur.to_dict(orient="records")])[INPUT_COLS]
    new = MODEL.predict(shocked, None, years=years).pd_1y
    assert new.mean() > base.mean()
    assert ((new - base) > 1e-6).mean() > 0.6, label
