"""Gerçek dünya yanlış alarm testi: rastgele ABD şirketleri, FY2019-2024.

    python control_group.py            # -> reports/control_group.json  (~10-20 dk, SEC'ten canlı)

case_studies.py modelin batan şirketleri yakalayıp yakalamadığını gösterir. Bu betik
madalyonun öbür yüzünü ölçer: SEC'te kayıtlı şirketlerden rastgele (tohum sabit) seçilen
finans dışı şirketlerin FY2019-2024 10-K'ları, vaka çalışmalarıyla AYNI yöntemle
(piyasa değeri = SEC public float) skorlanır ve kaçına alarm verildiği sayılır.

Etiket: 10-K yayımından sonraki 365 gün içinde 8-K Madde 1.03 (iflas / kayyum) bildirimi.
Yayımdan önceki 365 günde zaten iflas bildirimi olan şirket-yılları (iflas sürecindeki
şirketler) değerlendirme dışıdır.

Sınırlama: örneklem, bugün SEC'in hisse tablosunda bulunan şirketlerden çekilir; bu yüzden
batıp borsadan silinen şirketler eksik kalır (hayatta kalma yanlılığı). Ölçülen şey esas
olarak YANLIŞ ALARM oranıdır; yakalama oranı için case_studies.py'ye bakın.
"""
from __future__ import annotations

import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bankruptcy import sec_edgar as sec
from bankruptcy.features import RAW_COLS
from bankruptcy.model import RiskModel
from bankruptcy.validation import ERROR, check_statement

ROOT = Path(__file__).resolve().parent
TARGET_COMPANIES, MAX_TRIES, SEED = 300, 1000, 42
FY_FIRST, FY_LAST = 2019, 2024
PAUSE = 0.15  # SEC fair-access limit is 10 requests / second


def score_company(model: RiskModel, cik: int, ticker: str) -> tuple[dict, list[dict]]:
    sub = sec.company_submissions(cik)
    time.sleep(PAUSE)
    sic = sub.get("sic")
    info = {"cik": cik, "ticker": ticker, "name": sub.get("name"), "sic": sic,
            "industry": sub.get("sicDescription")}
    if not sic or str(sic) == "0" or sec.is_financial_sic(sic) or int(sic) == 9995:
        info["skip"] = "finans sektörü / SIC yok"
        return info, []
    facts = sec.company_facts(cik)
    time.sleep(PAUSE)
    years = sec.extract_fiscal_years(facts, 10)
    sec.fill_market_values(years, None)          # same market value source as the case studies
    h = sec.years_to_frame(years).sort_values("fiscal_year").reset_index(drop=True)
    bk = sec.bankruptcy_filings(sub, since=date(FY_FIRST - 1, 1, 1))
    time.sleep(PAUSE)
    rows = []
    by_year = h.set_index("fiscal_year")
    for _, r in h.iterrows():
        fy = int(r["fiscal_year"])
        if not (FY_FIRST <= fy <= FY_LAST) or pd.isna(r.get("filed")):
            continue
        filed = pd.Timestamp(r["filed"]).date()
        if any(filed - timedelta(days=365) < b <= filed for b in bk):
            continue  # already in bankruptcy proceedings when the report came out
        cur = {c: float(r[c]) for c in RAW_COLS}
        if any(lvl == ERROR for lvl, _ in check_statement(cur)):
            continue
        prev = by_year.reindex([fy - 1])[RAW_COLS].reset_index(drop=True)
        prev = None if prev.isna().all(axis=None) else prev
        p = model.predict(pd.DataFrame([cur]), prev, years=[fy]).iloc[0]
        rows.append({**{k: info[k] for k in ("cik", "ticker", "name", "sic")}, "fiscal_year": fy,
                     "filed": str(filed), "pd_1y": float(p["pd_1y"]), "grade": p["grade"], "variant": p["variant"],
                     "alarm_f1": bool(p["pd_1y"] >= model.threshold(p["variant"], 1, "f1")),
                     "alarm_f2": bool(p["pd_1y"] >= model.threshold(p["variant"], 1, "f2")),
                     "altman_z": None if pd.isna(p["altman_z"]) else float(p["altman_z"]),
                     "zmijewski_pd": None if pd.isna(p["zmijewski_pd"]) else float(p["zmijewski_pd"]),
                     "bankrupt_within_1y": any(filed < b <= filed + timedelta(days=365) for b in bk)})
    return info, rows


def main() -> None:
    t0 = time.time()
    os.environ.setdefault("SEC_CACHE_DIR", str(ROOT / ".sec_cache"))  # re-scoring after retraining is fast
    model = RiskModel(ROOT / "models")
    table = sec.load_ticker_table().drop_duplicates("cik")
    order = np.random.default_rng(SEED).permutation(len(table))
    rows, used, skipped, tries = [], [], {}, 0
    for i in order:
        if len(used) >= TARGET_COMPANIES or tries >= MAX_TRIES:
            break
        tries += 1
        t = table.iloc[i]
        try:
            info, r = score_company(model, int(t["cik"]), t["ticker"])
        except Exception as e:  # foreign filers (20-F), no XBRL, network
            skipped[type(e).__name__] = skipped.get(type(e).__name__, 0) + 1
            continue
        if info.get("skip"):
            skipped[info["skip"]] = skipped.get(info["skip"], 0) + 1
            continue
        if r:
            used.append(info)
            rows.extend(r)
        else:
            skipped["değerlendirilebilir yıl yok"] = skipped.get("değerlendirilebilir yıl yok", 0) + 1
        if tries % 25 == 0:
            print(f"{tries} denendi, {len(used)} şirket, {len(rows)} şirket-yılı ({time.time() - t0:.0f} sn)", flush=True)

    df = pd.DataFrame(rows)
    neg = df[~df.bankrupt_within_1y]
    pos = df[df.bankrupt_within_1y]
    z = neg["altman_z"].dropna()
    zm = neg["zmijewski_pd"].dropna()
    summary = {
        "companies": len(used), "firm_years": int(len(df)), "tried": tries, "skipped": skipped,
        "bankruptcies_within_1y": int(len(pos)),
        "false_alarm_rate_f1": float(neg.alarm_f1.mean()), "false_alarm_rate_f2": float(neg.alarm_f2.mean()),
        "b_or_worse_rate": float(neg.grade.isin(["B", "CCC", "CC-C"]).mean()),
        "altman_distress_rate": float((z < 1.81).mean()), "zmijewski_distress_rate": float((zm > 0.5).mean()),
        "median_pd_1y": float(neg.pd_1y.median()),
        "grades": neg.grade.value_counts().reindex(["AA", "A", "BBB", "BB", "B", "CCC", "CC-C"], fill_value=0).to_dict(),
        "by_year": {int(y): {"n": int(len(g)), "alarm_f1": float(g.alarm_f1.mean()), "median_pd": float(g.pd_1y.median())}
                    for y, g in neg.groupby("fiscal_year")},
        "generated": time.strftime("%Y-%m-%d"),
    }
    # Combine with the recall measured on the 29 real bankruptcies (case_studies.py).
    cs = ROOT / "reports" / "case_studies.json"
    if cs.exists():
        c = json.loads(cs.read_text(encoding="utf-8"))["summary"]
        rec = c["alarm_f1"] / c["n"]
        for base in (0.005, 0.01, 0.02):
            fp = summary["false_alarm_rate_f1"]
            summary[f"implied_precision_f1_at_base_{base}"] = rec * base / (rec * base + fp * (1 - base))
        summary["case_recall_f1"] = rec
    top = neg.sort_values("pd_1y", ascending=False).head(20)
    out = {"summary": summary, "events": pos.to_dict(orient="records"),
           "highest_pd_without_bankruptcy": top.to_dict(orient="records"), "rows": df.to_dict(orient="records")}
    (ROOT / "reports" / "control_group.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str),
                                                         encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"Bitti: {time.time() - t0:.0f} sn -> reports/control_group.json")


if __name__ == "__main__":
    main()
