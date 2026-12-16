"""Out-of-time test on bankruptcies filed in 2025-2026 (data the model has never seen).

    python recent_test.py      # -> reports/recent_test.json   (needs reports/control_group.json)

Unlike case_studies.py (a hand-picked list of well-known names) the bankrupt companies here
are NOT chosen by us: every 8-K filed under Item 1.03 "Bankruptcy or Receivership" between
2025-01-01 and today is taken from SEC EDGAR full-text search. For each non-financial
company the last 10-K published *before* its filing (at most 18 months old) is scored
exactly as in the app (market value = SEC public float, as in the other studies).

One bankruptcy counts once: in a joint 8-K (parent + subsidiary) only the first registrant
is kept, and related registrants filing on the same day under the same name are merged.

Survivors come from control_group.py: randomly drawn companies whose 10-K was filed in
2025 and that filed no Item 1.03 notice within the next 12 months. Together they form a
case-control sample: recall and false-alarm rate are measured directly; ROC-AUC is valid
because it does not depend on how many survivors are sampled.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bankruptcy import sec_edgar as sec
from bankruptcy.features import RAW_COLS
from bankruptcy.model import RiskModel
from bankruptcy.validation import ERROR, check_statement

ROOT = Path(__file__).resolve().parent
START = date(2025, 1, 1)
END = date.today()
MAX_REPORT_AGE = 548          # days: last 10-K at most ~18 months before the filing
MATERIAL_ASSETS = 100.0       # USD millions: "material" companies, shells and micro caps excluded
PAUSE = 0.15
EFTS = ("https://efts.sec.gov/LATEST/search-index?q=%22Bankruptcy%20or%20Receivership%22&forms=8-K"
        "&dateRange=custom&startdt={start}&enddt={end}&from={offset}")


def item_103_filers() -> pd.DataFrame:
    """Every 8-K under Item 1.03 in the window: one row per (cik, filing date)."""
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        r = sec._get(EFTS.format(start=START, end=END, offset=offset))
        hits = r["hits"]["hits"]
        total = r["hits"]["total"]["value"]
        if not hits:
            break
        for x in hits:
            s = x["_source"]
            if "1.03" not in (s.get("items") or []):
                continue  # mentions the heading but is not filed under the item
            ciks, names = s.get("ciks", []), s.get("display_names", [])
            if ciks:  # joint filing (parent + subsidiary): one event, keep the parent (listed first)
                rows.append({"cik": int(ciks[0]), "name": names[0].split("  (")[0].strip(),
                             "filing_date": s["file_date"], "listed": names[0].count("(") > 1})
        offset += len(hits)
        time.sleep(PAUSE)
    df = pd.DataFrame(rows).drop_duplicates(["cik", "filing_date"]).sort_values("filing_date")
    # related registrants filing separately on the same day under the same name (QVC Group / QVC Inc):
    # keep the listed one (ticker in its EDGAR name)
    df["stem"] = df["name"].str.upper().str.extract(r"^([A-Z0-9&']+)")[0]
    first = (df.groupby("cik").agg(filing_date=("filing_date", "first"), stem=("stem", "first"),
                                   listed=("listed", "max"))
             .reset_index().sort_values(["filing_date", "stem", "listed"], ascending=[True, True, False]))
    keep = first.loc[~first.duplicated(["filing_date", "stem"]), "cik"]
    return df[df.cik.isin(keep)].drop(columns=["stem", "listed"])


def score_bankrupt(model: RiskModel, cik: int, name: str) -> dict:
    out = {"cik": cik, "name": name}
    sub = sec.company_submissions(cik)
    time.sleep(PAUSE)
    sic = sub.get("sic")
    out.update(sic=sic, industry=sub.get("sicDescription"), ticker=(sub.get("tickers") or [None])[0])
    if not sic or str(sic) == "0" or sec.is_financial_sic(sic):
        return {**out, "skip": "finans sektörü / SIC yok"}
    bk = sec.bankruptcy_filings(sub, since=START - timedelta(days=400))
    # first notice in the window that opens a new case (no notice in the 365 days before it)
    new = [b for b in bk if START <= b <= END and not any(b - timedelta(days=365) <= a < b for a in bk)]
    if not new:
        return {**out, "skip": "süren iflas süreci (yeni dosya değil)"}
    filing = new[0]
    out["filing_date"] = str(filing)
    facts = sec.company_facts(cik)
    time.sleep(PAUSE)
    years = sec.extract_fiscal_years(facts, 6)
    sec.fill_market_values(years, None)
    h = sec.years_to_frame(years).sort_values("fiscal_year").reset_index(drop=True)
    h["filed_d"] = pd.to_datetime(h["filed"]).dt.date
    known = h[h["filed_d"].notna() & (h["filed_d"] < filing)]
    if known.empty:
        return {**out, "skip": "iflastan önce 10-K yok"}
    i = known.index[-1]
    age = (filing - h.loc[i, "filed_d"]).days
    if age > MAX_REPORT_AGE:
        return {**out, "skip": "son 10-K 18 aydan eski"}
    cur = {c: float(h.loc[i, c]) for c in RAW_COLS}
    if any(lvl == ERROR for lvl, _ in check_statement(cur)):
        return {**out, "skip": "veri hatası"}
    fy = int(h.loc[i, "fiscal_year"])
    prev = h[h.fiscal_year == fy - 1][RAW_COLS].reset_index(drop=True)
    prev = None if prev.empty or prev.isna().all(axis=None) else prev
    p = model.predict(pd.DataFrame([cur]), prev, years=[fy]).iloc[0]
    return {**out, "fiscal_year": fy, "report_filed": str(h.loc[i, "filed_d"]),
            "months_before_filing": round(age / 30.4, 1), "total_assets": cur["X10"], "revenue": cur["X16"],
            "pd_1y": float(p["pd_1y"]), "pd_3y": float(p["pd_3y"]), "grade": p["grade"],
            "percentile": float(p["percentile"]), "variant": p["variant"],
            "alarm_f1": bool(p["pd_1y"] >= model.threshold(p["variant"], 1, "f1")),
            "alarm_f2": bool(p["pd_1y"] >= model.threshold(p["variant"], 1, "f2")),
            "altman_z": None if pd.isna(p["altman_z"]) else float(p["altman_z"])}


def summarize(pos: pd.DataFrame, neg: pd.DataFrame) -> dict:
    s = {"bankrupt": int(len(pos)), "survivors": int(len(neg))}
    if len(pos):
        s.update(recall_f1=float(pos.alarm_f1.mean()), recall_f2=float(pos.alarm_f2.mean()),
                 b_or_worse=float(pos.grade.isin(["B", "CCC", "CC-C"]).mean()),
                 median_pd_1y=float(pos.pd_1y.median()), median_percentile=float(pos.percentile.median()))
    if len(neg):
        s.update(false_alarm_f1=float(neg.alarm_f1.mean()), false_alarm_f2=float(neg.alarm_f2.mean()),
                 survivor_median_pd_1y=float(neg.pd_1y.median()))
    if len(pos) >= 5 and len(neg) >= 5:
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        p = np.r_[pos.pd_1y.to_numpy(), neg.pd_1y.to_numpy()]
        s["auc"] = float(roc_auc_score(y, p))
        rng, boots = np.random.default_rng(0), []
        ip, ineg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for _ in range(1000):  # stratified bootstrap
            j = np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]
            boots.append(roc_auc_score(y[j], p[j]))
        s["auc_ci95"] = np.percentile(boots, [2.5, 97.5]).round(3).tolist()
        z = np.r_[pos.altman_z.fillna(np.inf).to_numpy(), neg.altman_z.fillna(np.inf).to_numpy()]
        s["altman_auc"] = float(roc_auc_score(y, -np.nan_to_num(z, posinf=99)))
    return s


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("SEC_CACHE_DIR", str(ROOT / ".sec_cache"))
    model = RiskModel(ROOT / "models")
    filers = item_103_filers()
    print(f"{len(filers)} Madde 1.03 bildirimi, {filers.cik.nunique()} şirket ({START} - {END})", flush=True)
    results, skipped, excluded = [], {}, []
    for k, (cik, g) in enumerate(filers.groupby("cik", sort=False)):
        try:
            r = score_bankrupt(model, int(cik), g["name"].iloc[0])
        except Exception as e:  # no XBRL (foreign / old filers), network
            r = {"cik": int(cik), "name": g["name"].iloc[0], "skip": f"veri yok ({type(e).__name__})"}
        if r.get("skip"):
            skipped[r["skip"]] = skipped.get(r["skip"], 0) + 1
            excluded.append({"cik": int(cik), "name": r["name"], "reason": r["skip"],
                             "first_notice": str(g["filing_date"].min())})
        else:
            results.append(r)
        if (k + 1) % 50 == 0:
            print(f"{k + 1} şirket işlendi, {len(results)} skorlandı ({time.time() - t0:.0f} sn)", flush=True)
    pos = pd.DataFrame(results)

    cg = json.loads((ROOT / "reports" / "control_group.json").read_text(encoding="utf-8"))
    neg = pd.DataFrame(cg["rows"])
    neg["filed_d"] = pd.to_datetime(neg["filed"]).dt.date
    complete = END - timedelta(days=365)  # 12-month outcome window fully observed
    neg = neg[(neg.filed_d >= START) & (neg.filed_d <= complete) & ~neg.bankrupt_within_1y]
    material = pos[pos.total_assets >= MATERIAL_ASSETS] if len(pos) else pos
    early = pos[pos.months_before_filing >= 6] if len(pos) else pos  # stricter: report >= 6 months old

    out = {"window": [str(START), str(END)], "notices": int(len(filers)), "companies": int(filers.cik.nunique()),
           "skipped": skipped, "all": summarize(pos, neg),
           "material": {**summarize(material, neg), "min_total_assets_musd": MATERIAL_ASSETS},
           "report_6m_before": summarize(early, neg),
           "cases": pos.sort_values("filing_date").to_dict(orient="records") if len(pos) else [],
           "excluded": excluded,
           "generated": time.strftime("%Y-%m-%d"), "model_trained_at": model.card.get("trained_at")}
    (ROOT / "reports" / "recent_test.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str),
                                                       encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("notices", "companies", "skipped", "all", "material", "report_6m_before")},
                     indent=1, ensure_ascii=False))
    print(f"Bitti: {time.time() - t0:.0f} sn -> reports/recent_test.json")


if __name__ == "__main__":
    main()
