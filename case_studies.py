"""Real-world out-of-sample check on U.S. bankruptcies filed in 2020-2024.

The model is trained on fiscal years 1999-2018. For every case below we take
the last 10-K that was *published before* the bankruptcy filing (what an
analyst could actually have known), fetch it live from SEC EDGAR and score it.

    python case_studies.py      -> reports/case_studies.json

This is an illustration, not a statistical test: the cases are well-known
bankruptcies (selection bias) and there is no matched control sample. The
statistical evaluation is the out-of-time test in train.py.
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from bankruptcy import sec_edgar as sec
from bankruptcy.features import RAW_COLS
from bankruptcy.model import RiskModel

ROOT = Path(__file__).resolve().parent

# (name, SEC CIK, Chapter 11 filing date)
CASES = [
    ("Pier 1 Imports", 278130, "2020-02-17"), ("Frontier Communications", 20520, "2020-04-14"),
    ("Diamond Offshore Drilling", 949039, "2020-04-26"), ("Stage Stores", 6885, "2020-05-10"),
    ("J.C. Penney", 1166126, "2020-05-15"), ("Akorn", 3116, "2020-05-20"),
    ("Hertz Global", 1657853, "2020-05-22"), ("GNC Holdings", 1502034, "2020-06-23"),
    ("Chesapeake Energy", 895126, "2020-06-28"), ("California Resources", 1609253, "2020-07-15"),
    ("Ascena Retail", 1498301, "2020-07-23"), ("Denbury", 945764, "2020-07-30"),
    ("Tailored Brands", 884217, "2020-08-02"), ("Mallinckrodt", 1567892, "2020-10-12"),
    ("Washington Prime Group", 1594686, "2021-06-13"), ("Revlon", 887921, "2022-06-15"),
    ("Endo International", 1593034, "2022-08-16"), ("Party City", 1592058, "2023-01-17"),
    ("Bed Bath & Beyond", 886158, "2023-04-23"), ("Lordstown Motors", 1759546, "2023-06-27"),
    ("Yellow Corp", 716006, "2023-08-06"), ("SmileDirectClub", 1775625, "2023-09-29"),
    ("Rite Aid", 84129, "2023-10-15"), ("WeWork", 1813756, "2023-11-06"),
    ("JOANN", 1834585, "2024-03-18"), ("Express", 1483510, "2024-04-22"),
    ("Big Lots", 768835, "2024-09-09"), ("Tupperware Brands", 1008654, "2024-09-17"),
    ("Spirit Airlines", 1498710, "2024-11-18"),
]


def main() -> None:
    model = RiskModel(ROOT / "models")
    rows = []
    for name, cik, filing in CASES:
        filing_d = date.fromisoformat(filing)
        try:
            facts = sec.company_facts(cik)
            years = sec.extract_fiscal_years(facts, 12)
            sec.fill_market_values(years, None)  # delisted: no live price; SEC public float
            h = sec.years_to_frame(years).sort_values("fiscal_year").reset_index(drop=True)
            known = h[h["filed"].notna() & (pd.to_datetime(h["filed"]).dt.date < filing_d)]
            if known.empty:
                raise LookupError("iflastan önce yayımlanmış 10-K yok")
            prev = h.set_index("fiscal_year").reindex(h["fiscal_year"] - 1)[RAW_COLS].reset_index(drop=True)
            p = model.predict(h[RAW_COLS], prev, years=h["fiscal_year"].to_numpy())
            i = known.index[-1]
            r = p.loc[i]
            thr_f1 = model.threshold(r["variant"], 1, "f1")
            thr_f2 = model.threshold(r["variant"], 1, "f2")
            rows.append({
                "company": name, "entity": facts.get("entityName"), "cik": cik, "filing_date": filing,
                "fiscal_year": int(h.loc[i, "fiscal_year"]), "period_end": str(h.loc[i, "period_end"]),
                "report_filed": str(h.loc[i, "filed"]),
                "months_before_filing": round((filing_d - pd.Timestamp(h.loc[i, "filed"]).date()).days / 30.4, 1),
                "pd_1y": float(r["pd_1y"]), "pd_3y": float(r["pd_3y"]), "grade": r["grade"],
                "percentile": float(r["percentile"]), "variant": r["variant"],
                "alarm_f1": bool(r["pd_1y"] >= thr_f1), "alarm_f2": bool(r["pd_1y"] >= thr_f2),
                "altman_z": float(r["altman_z"]) if pd.notna(r["altman_z"]) else None,
                "altman_distress": bool(pd.notna(r["altman_z"]) and r["altman_z"] < 1.81),
                "zmijewski_pd": float(r["zmijewski_pd"]) if pd.notna(r["zmijewski_pd"]) else None,
            })
            print(f"{name:28s} FY{rows[-1]['fiscal_year']} PD1={r['pd_1y']:.1%} {r['grade']:5s} "
                  f"alarm={rows[-1]['alarm_f1']} Z={r['altman_z']:.2f}", flush=True)
        except Exception as e:  # noqa: BLE001 - report every failure
            print(f"{name:28s} ATLANDI: {e}", flush=True)
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    summary = {
        "n": int(len(df)),
        "alarm_f1": int(df["alarm_f1"].sum()), "alarm_f2": int(df["alarm_f2"].sum()),
        "grade_b_or_worse": int(df["grade"].isin(["B", "CCC", "CC-C"]).sum()),
        "altman_distress": int(df["altman_distress"].sum()),
        "zmijewski_distress": int((df["zmijewski_pd"] > 0.5).sum()),
        "median_pd_1y": float(df["pd_1y"].median()),
        "median_percentile": float(df["percentile"].median()),
        "generated": time.strftime("%Y-%m-%d"),
    }
    out = ROOT / "reports" / "case_studies.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
