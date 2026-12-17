"""Kurumsal İflas Riski Analizi — ABD halka açık şirketleri.

    streamlit run app.py

Model: XGBoost, 1-2-3 yıllık iflas olasılığı (PD), finansal oranlar,
monoton kısıtlar, zaman-dışı doğrulama. Veri: SEC EDGAR (canlı) veya
manuel giriş / toplu dosya. Modeli yeniden üretmek için: python train.py
"""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from bankruptcy import sec_edgar as sec
from bankruptcy.features import (DERIVED_COLS, FEATURE_FORMAT, FEATURE_LABELS_TR, INPUT_COLS, RAW_COLS,
                                 PREV_INPUT_COLS, RAW_LABELS, VARIANTS, complete_identities)
from bankruptcy.model import RiskModel
from bankruptcy.scenario import PRESETS, apply_scenario
from bankruptcy.validation import ERROR, check_statement

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Kurumsal İflas Riski Analizi", page_icon="📉", layout="wide")

RED, GREEN, AMBER, BLUE, GREY = "#c0392b", "#1e8449", "#d68910", "#1f618d", "#7f8c8d"
GRADE_COLOR = {"AA": "#145a32", "A": "#1e8449", "BBB": "#7dae3b", "BB": "#d4ac0d",
               "B": "#e67e22", "CCC": "#c0392b", "CC-C": "#78281f", "-": GREY}
PREV_COLS = PREV_INPUT_COLS

# Companies that filed for bankruptcy years after the training data ends (2018):
# a genuine out-of-sample check. Label -> (SEC CIK, Chapter 11 filing date).
CASES = {
    "Bed Bath & Beyond (2023)": ("886158", "2023-04-23"),
    "WeWork (2023)": ("1813756", "2023-11-06"),
    "Rite Aid (2023)": ("84129", "2023-10-15"),
    "Big Lots (2024)": ("768835", "2024-09-09"),
    "Tupperware (2024)": ("1008654", "2024-09-17"),
    "J.C. Penney (2020)": ("1166126", "2020-05-15"),
    "SmileDirectClub (2023)": ("1775625", "2023-09-29"),
    "Hertz (2020)": ("1657853", "2020-05-22"),
}
POPULAR = ["AAPL", "MSFT", "NVDA", "KO", "WMT", "F", "BA", "INTC", "AAL", "CCL", "M", "PTON"]


# ---------------------------------------------------------------------------
# Formatting (Turkish number style: 1.234,5)
# ---------------------------------------------------------------------------
def _isnan(x) -> bool:
    try:
        return x is None or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def num(x, d: int = 1) -> str:
    if _isnan(x):
        return "–"
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def pct(x, d: int = 1) -> str:
    return "–" if _isnan(x) else "%" + num(x * 100, d)


def pd_str(p) -> str:
    if _isnan(p):
        return "–"
    return pct(p, 3 if p < 0.001 else 2 if p < 0.10 else 1)


def pp_delta(new, old):
    """Change in percentage points for st.metric; None (no arrow) when it rounds to zero."""
    if _isnan(new) or _isnan(old):
        return None
    dv = (new - old) * 100
    if abs(dv) < 0.005:
        return None
    return f"{'+' if dv > 0 else '-'}{num(abs(dv), 2)} puan"


def md(text: str) -> str:
    """Escape '$' so Streamlit markdown does not render text between two dollars as LaTeX."""
    return str(text).replace("$", "\\$")


def z_text(z) -> str:
    """Altman Z for tables: '–' when it cannot be computed (no current assets/liabilities)."""
    return "–" if z is None or _isnan(z) else num(z, 2)


def money(x) -> str:
    if _isnan(x):
        return "–"
    if abs(x) < 1:  # below one million: show thousands so small values do not read as 0
        return f"{num(x * 1000, 0 if abs(x) >= 0.1 else 1)} bin $"
    return f"{num(x, 0 if abs(x) >= 100 else 1)} mn $"


def fmt_feature(f: str, v) -> str:
    if _isnan(v):
        return "–"
    if f in FEATURE_FORMAT:
        return pct(v, 1)
    if f in ("neg_equity", "ni_neg_two"):
        return "Evet" if v >= 0.5 else "Hayır"
    if f in ("dso", "dio"):
        return f"{num(v, 0)} gün"
    if f == "log_mtb":
        return f"{num(np.exp(v), 2)}x"
    if f.startswith("log_"):
        return f"{money(np.expm1(v))} (2018 $)"
    return num(v, 2)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Model yükleniyor…")
def get_model() -> RiskModel:
    return RiskModel(ROOT / "models")


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_tickers() -> pd.DataFrame:
    return sec.load_ticker_table()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_company(cik: int, ticker: str | None, n_years: int = 6) -> dict:
    facts = sec.company_facts(cik)
    years = sec.extract_fiscal_years(facts, n_years)
    info = sec.fill_market_values(years, ticker)
    hist = sec.years_to_frame(years)
    hist["_score"] = True
    try:  # industry code and bankruptcy notices (8-K Item 1.03) from the filing index
        sub = sec.company_submissions(cik)
        info["sic"], info["industry"] = sub.get("sic"), sub.get("sicDescription")
        since = min(years[0].end, date.today()).replace(month=1, day=1) if years else None
        info["bankruptcy_filings"] = [str(d) for d in sec.bankruptcy_filings(sub, since=since)]
    except Exception:
        pass
    return {"key": f"sec-{cik}", "title": facts.get("entityName") or f"CIK {cik}", "cik": cik,
            "ticker": ticker, "source": "sec", "history": hist,
            "sources": {fy.fiscal_year: fy.sources for fy in years},
            "notes": {fy.fiscal_year: fy.notes for fy in years}, "info": info}


def lookup_company(query: str, n_years: int = 8) -> dict:
    cik, name, ticker = sec.resolve_company(query, get_tickers())
    return get_company(cik, ticker, n_years)


if not (ROOT / "models" / "model_card.json").exists():
    st.error("Model dosyaları bulunamadı. Proje klasöründe önce `python train.py` komutunu çalıştırın.")
    st.stop()
model = get_model()
card = model.card
MAIN = model.variant_map.get("market_dynamic", "market_dynamic")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Ayarlar")
    policy = st.radio(
        "Erken uyarı alarmı politikası",
        ["Dengeli (F1-optimum)", "Temkinli — iflası kaçırma (F2)", "Özel eşik"],
        help="Alarm, 1 yıllık iflas olasılığı (PD) eşiği aştığında çalar. Eşikler 2005-2014 "
             "backtest'inde belirlendi. 'Temkinli' daha çok iflası yakalar, daha çok yanlış alarm verir.")
    custom_thr = None
    if policy == "Özel eşik":
        custom_thr = st.slider("1 yıllık PD eşiği (%)", 0.1, 30.0, 5.0, 0.1) / 100
        st.caption("İpucu: Kaçırılan bir iflasın maliyeti yanlış alarmın k katı ise, kalibre edilmiş "
                   "olasılıklar için optimum eşik ≈ 1 / (1 + k).")
    st.divider()
    t1 = card["variants"][MAIN]["test"]["h1"]
    st.markdown("**Model özeti**")
    st.caption(
        f"XGBoost · {num(card['data']['companies'], 0)} ABD şirketi · {num(card['data']['rows'], 0)} şirket-yılı "
        f"({card['data']['years'][0]}–{card['data']['years'][1]})  \n"
        f"Zaman-dışı test (2015–2018, 1 yıl): **AUC {num(t1['auc'], 3)}**, PR-AUC {num(t1['pr_auc'], 3)}; "
        f"en riskli %10'luk dilimde iflasların **{pct(t1['top10_capture'], 0)}**'i  \n"
        f"Eğitim: {card['trained_at']}")
    st.divider()
    st.caption("⚠️ Bu araç karar destek amaçlıdır; yatırım tavsiyesi veya resmi kredi notu değildir. "
               "Finans sektörü (banka, sigorta) şirketleri için uygun değildir.")


def alarm_threshold(variant: str) -> float:
    if custom_thr is not None:
        return custom_thr
    return model.threshold(variant, 1, "f2" if policy.startswith("Temkinli") else "f1")


# ---------------------------------------------------------------------------
# Analysis rendering (shared by live + manual tabs)
# ---------------------------------------------------------------------------
KEY_RATIOS = ["tl_ta", "wc_ta", "current_ratio", "roa", "ebit_ta", "re_ta", "ffo_tl", "mve_tl",
              "sales_ta", "net_margin", "ebit_margin", "cash_like_ta"]
HIGHER_IS_SAFER = {"tl_ta": False, "cl_ta": False, "ltd_ta": False, "debt_ebitda": False}


def score_history(hist: pd.DataFrame) -> pd.DataFrame:
    h = hist[hist["_score"]].sort_values("fiscal_year").reset_index(drop=True)
    years = h["fiscal_year"].astype(int).to_numpy()
    all_rows = hist.set_index("fiscal_year")
    prev = all_rows.reindex(years - 1)[RAW_COLS].reset_index(drop=True)
    preds = model.predict(h[RAW_COLS], prev, years=years)
    preds["fiscal_year"] = years
    return preds


def unusual_values(cur: dict, prev_df, year: int, variant: str) -> list[str]:
    """Ratios outside the 0.1-99.9 % range of the training data (typos, unit errors)."""
    ranges = card.get("feature_ranges") or {}
    if not ranges:
        return []
    feats = model.feature_frame(pd.DataFrame([cur]), prev_df, year).iloc[0]
    out = []
    for f, (lo, hi) in ranges.items():
        v = feats.get(f)
        if f in VARIANTS[variant] and not _isnan(v) and (v < lo or v > hi):
            if f.startswith("log_"):  # size: only the bound that is crossed is meaningful
                bound = f"eğitimde en fazla ~{fmt_feature(f, hi)}" if v > hi else f"eğitimde en az ~{fmt_feature(f, lo)}"
            else:
                bound = f"eğitim aralığı {fmt_feature(f, lo)} … {fmt_feature(f, hi)}"
            out.append(f"{FEATURE_LABELS_TR.get(f, f)} = {fmt_feature(f, v)} ({bound})")
    return out


def classic_zone(name: str, v) -> tuple[str, str]:
    if _isnan(v):
        return "–", GREY
    if name == "z":
        return ("Güvenli", GREEN) if v > 2.99 else ("Gri bölge", AMBER) if v > 1.81 else ("Sıkıntı", RED)
    if name == "z2":
        return ("Güvenli", GREEN) if v > 2.6 else ("Gri bölge", AMBER) if v > 1.1 else ("Sıkıntı", RED)
    return ("Sıkıntı", RED) if v > 0.5 else ("Normal", GREEN)


def grade_badge(grade: str, label: str) -> str:
    c = GRADE_COLOR.get(grade, GREY)
    return (f"<span style='background:{c};color:white;padding:4px 12px;border-radius:14px;"
            f"font-weight:600'>{grade} · {label}</span>")


def render_analysis(an: dict, kp: str) -> None:
    hist = an["history"].copy()
    if "_score" not in hist:
        hist["_score"] = True
    title = an["title"]
    if an.get("case"):
        title = f"{an['case']['label'].split(' (')[0]} — SEC kaydındaki güncel ad: {an['title']}"
    st.markdown(f"### {title}")
    meta = []
    if an.get("ticker"):
        meta.append(f"Hisse: **{an['ticker']}**")
    if an.get("cik"):
        meta.append(f"CIK: {an['cik']}")
        meta.append(f"[SEC 10-K raporları](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={an['cik']}&type=10-K)")
    info = an.get("info") or {}
    if info.get("latest_price"):
        meta.append(f"Son fiyat: {num(info['latest_price'], 2)} $ ({pd.Timestamp(info['latest_date']).date()})")
    if info.get("industry"):
        meta.append(f"Sektör: {info['industry'].title()} (SIC {info['sic']})")
    if meta:
        st.caption(" · ".join(meta))
    if sec.is_financial_sic(info.get("sic")):
        st.warning(f"Bu şirket finans sektöründe (SIC {info['sic']}: {info.get('industry')}). Model banka, sigorta, "
                   "aracı kurum ve GYO'lar için tasarlanmadı: bilançoları farklı yapıdadır (mevduat, poliçe "
                   "yükümlülükleri, kaldıraç normları). Sonucu güvenilir bir risk ölçüsü olarak kullanmayın.",
                   icon="🏦")
    if info.get("bankruptcy_filings") and not an.get("case"):
        dates = ", ".join(info["bankruptcy_filings"])
        hist_ = an.get("history")
        last_end = (pd.to_datetime(hist_["period_end"]).max()
                    if hist_ is not None and "period_end" in hist_ else pd.NaT)
        recent = pd.isna(last_end) or pd.Timestamp(info["bankruptcy_filings"][-1]) >= last_end - pd.DateOffset(years=2)
        if recent:
            st.error("**SEC kaydına göre bu şirket iflas / kayyum bildirimi yaptı** (8-K Madde 1.03): "
                     f"{dates}. Şirket iflas sürecindeyse veya süreçten yeni çıktıysa, finansal tablolar ve "
                     "model sonucu bu durumu henüz yansıtmıyor olabilir.", icon="⚖️")
        else:
            st.info(f"**Geçmişte iflas / kayyum bildirimi** (8-K Madde 1.03): {dates}. Son analiz edilen "
                    "dönemden 2 yıldan eski; şirket süreci tamamlamış olabilir. Yeniden yapılanma sonrası "
                    "tablolar (taze başlangıç muhasebesi) önceki yıllarla tam karşılaştırılabilir olmayabilir.",
                    icon="⚖️")
    if an.get("conversion"):
        st.caption("💱 " + md(an["conversion"]))
    if an.get("foreign"):
        st.info("Model ABD şirketleriyle eğitildi. ABD dışı şirketlerde muhasebe standardı, ülke riski ve faiz "
                "ortamı farklı olduğundan sonucu **göreli bir risk göstergesi** olarak yorumlayın.", icon="🌍")

    with st.expander("🧾 Finansal veriler (milyon USD) — hücreleri düzenleyip sonucu yeniden hesaplatabilirsiniz"):
        cols = ["fiscal_year"] + INPUT_COLS
        cfg = {c: st.column_config.NumberColumn(f"{c} {RAW_LABELS[c][0]}", format="%.1f",
                                                help=RAW_LABELS[c][1]) for c in INPUT_COLS}
        cfg["fiscal_year"] = st.column_config.NumberColumn("Mali yıl", format="%d")
        edited = st.data_editor(hist[cols], column_config=cfg, hide_index=True, disabled=["fiscal_year"],
                                key=f"{kp}_editor_{an['key']}")
        st.caption("FAVÖK (X4), Net satış (X9), Brüt kâr (X13) ve Toplam faaliyet gideri (X18) muhasebe "
                   "özdeşliklerinden otomatik türetilir: X4 = X12 + X3, X9 = X16, X13 = X16 − X2, X18 = X16 − X4.")
        for c in INPUT_COLS:
            hist[c] = edited[c].to_numpy()
        for c in DERIVED_COLS:
            hist[c] = np.nan
        hist = complete_identities(hist)

    scorable = hist[hist["_score"]].sort_values("fiscal_year")
    years = scorable["fiscal_year"].astype(int).tolist()
    if not years:
        st.warning("Skorlanacak yıl yok.")
        return
    options = years[::-1]
    default_idx = 0
    case = an.get("case")
    if case and "filed" in scorable:
        fd = pd.Timestamp(case["filing_date"])
        known = scorable[pd.to_datetime(scorable["filed"]) < fd]
        if len(known):
            default_idx = options.index(int(known["fiscal_year"].iloc[-1]))
    by_year = scorable.set_index("fiscal_year")

    def _label(y: int) -> str:
        if "period_end" not in by_year:
            return str(y)
        s = f"{y} (dönem sonu {by_year.loc[y, 'period_end']}"
        if "filed" in by_year and not _isnan(by_year.loc[y, "filed"]):
            s += f", 10-K yayını {by_year.loc[y, 'filed']}"
        return s + ")"

    sel = st.selectbox("Analiz edilen mali yıl", options, index=default_idx, key=f"{kp}_year_{an['key']}",
                       format_func=_label)
    if case:
        sel_filed = by_year.loc[sel, "filed"] if "filed" in by_year else None
        before = not _isnan(sel_filed) and pd.Timestamp(sel_filed) < pd.Timestamp(case["filing_date"])
        st.info(f"**Geriye dönük test:** {case['label'].split(' (')[0]} {pd.Timestamp(case['filing_date']).date()} "
                f"tarihinde iflas başvurusu yaptı. Model 1999–2018 verisiyle eğitildi ve bu şirketi hiç görmedi. "
                + ("Seçili yıl, iflastan **önce** yayımlanmış son 10-K: sonuç, o tarihte bir analistin "
                   "elde edeceği uyarıdır." if before else
                   "⚠️ Seçili yılın raporu iflas başvurusundan **sonra** yayımlandı; adil test için iflas "
                   "öncesi yılı seçin."), icon="🧪")
    cur_row = scorable[scorable.fiscal_year == sel].iloc[0]
    cur = {c: float(cur_row[c]) if not _isnan(cur_row[c]) else np.nan for c in RAW_COLS}
    msgs = check_statement(cur)
    errors = [m for lvl, m in msgs if lvl == ERROR]
    if errors:
        for m in errors:
            st.error(md(m))
        st.info("Verileri yukarıdaki tablodan düzelttiğinizde analiz otomatik güncellenir.")
        return
    for lvl, m in msgs:
        st.warning(md(m), icon="⚠️")
    notes = (an.get("notes") or {}).get(sel, [])
    if len(notes) == 1:
        st.info(md(notes[0]), icon="ℹ️")
    elif notes:
        st.info("**Veri notları**\n" + "\n".join(f"- {md(n)}" for n in notes), icon="ℹ️")

    preds = score_history(hist)
    r = preds[preds.fiscal_year == sel].iloc[0]
    prev_r = preds[preds.fiscal_year == sel - 1]
    prev_df = hist.set_index("fiscal_year").reindex([sel - 1])[RAW_COLS].reset_index(drop=True)
    prev_df = None if prev_df.isna().all(axis=None) else prev_df
    variant = r["variant"]
    thr = alarm_threshold(variant)
    alarm = r["pd_1y"] >= thr
    odd = unusual_values(cur, prev_df, sel, variant)
    if odd:
        st.warning("**Eğitim verisinin dışında kalan değer:** " + md("; ".join(odd)) + ". Eğitimdeki şirket-yıllarının "
                   "%99,8'i bu aralıkta. Yazım veya birim hatası olup olmadığını kontrol edin; gerçekse, model bu "
                   "bölgeyi en yakın gözlenen değerlerle değerlendirir.", icon="🔎")
    rev_, ta_ = cur.get("X16"), cur.get("X10")
    if not _isnan(rev_) and not _isnan(ta_) and ta_ > 0 and rev_ < max(1.0, 0.02 * ta_):
        st.warning("**Gelir üretmeyen (veya çok düşük hasılatlı) şirket.** Model bu tür şirketlerde zayıftır: "
                   "bunlar genellikle nakit tükenince batar ve eğitim verisinde azdır. 2025–2026 testinde hasılatı "
                   "olmayan 14 iflasın yalnızca 3'üne alarm verildi. Nakit varlıkların yıllık faaliyet zararını kaç "
                   "yıl karşıladığına (nakit ömrü) ve finansman takvimine ayrıca bakın.", icon="🧪")

    # --- headline ------------------------------------------------------
    st.markdown(grade_badge(r["grade"], r["grade_label"] + " risk"), unsafe_allow_html=True)
    c = st.columns(5)
    delta = None
    if len(prev_r):
        delta = pp_delta(r["pd_1y"], prev_r.iloc[0]["pd_1y"])
    c[0].metric("1 yıllık iflas olasılığı", pd_str(r["pd_1y"]), delta=delta, delta_color="inverse", border=True,
                help="Bu mali yıl sonundan itibaren 12 ay içinde iflas başvurusu (Chapter 7/11) olasılığı. "
                     "Alttaki değişim, bir önceki mali yıla göredir (yüzde puan).")
    c[1].metric("3 yıllık iflas olasılığı", pd_str(r["pd_3y"]), border=True,
                help="Önümüzdeki 3 yıl içinde kümülatif iflas olasılığı.")
    c[2].metric("Gösterge risk notu", r["grade"], border=True,
                help="1 yıllık PD'nin, derecelendirme kategorilerinin uzun dönem temerrüt oranlarına göre "
                     "eşlenmesi. Resmi kredi notu değildir.")
    c[3].metric("Göreli konum", f"%{num(r['percentile'], 0)}", border=True,
                help="ABD halka açık şirketlerinin (2015-2018) yüzde kaçından daha riskli olduğu.")
    c[4].metric("Erken uyarı alarmı", "🚨 VAR" if alarm else "✅ YOK", border=True,
                help=f"Eşik (1 yıllık PD): {pd_str(thr)} — kenar çubuğundan değiştirilebilir.")
    model_note = {"market_dynamic": "piyasa + muhasebe + yıllık değişim", "market_static": "piyasa + muhasebe",
                  "book_dynamic": "yalnızca muhasebe + yıllık değişim (piyasa değeri yok)",
                  "book_static": "yalnızca muhasebe (piyasa değeri yok)"}[variant]
    st.caption(f"Kullanılan model: **{variant}** ({model_note}). "
               f"Halka açık ABD şirketlerinde yıllık ortalama iflas oranı ≈ {pct(card['data']['event_rate_h1'], 1)}.")

    if r["grade"] in ("CCC", "CC-C"):
        st.error(f"**{r['grade_label']} risk.** Şirketin 1 yıl içinde iflas olasılığı ortalama bir ABD şirketinin "
                 f"yaklaşık {num(r['pd_1y'] / card['data']['event_rate_h1'], 0)} katı.", icon="🚨")
    elif r["grade"] == "B" or alarm:
        st.warning(f"**Yüksek risk / izlemeye alınmalı.** 1 yıllık PD {pd_str(r['pd_1y'])}.", icon="⚠️")
    else:
        st.success(f"**{r['grade_label']} risk.** Finansal göstergeler kısa vadeli iflas riskine işaret etmiyor.",
                   icon="✅")

    # --- charts ----------------------------------------------------------
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("**Vade yapısı ve tarihsel gelişim**")
        ts = pd.DataFrame({"Ufuk": [f"{h} yıl" for h in model.horizons],
                           "PD": [r[f"pd_{h}y"] for h in model.horizons]})
        ts["Etiket"] = ts["PD"].map(pd_str)
        bars = alt.Chart(ts).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Ufuk:N", title="Tahmin ufku", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("PD:Q", title="Kümülatif PD",
                                                                     axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("Ufuk:N"), alt.Tooltip("Etiket:N", title="PD")])
        text = bars.mark_text(dy=-8, color="#333").encode(text="Etiket:N")
        st.altair_chart((bars + text).properties(height=210), width="stretch")
        if len(preds) > 1:
            tr = preds.melt(id_vars="fiscal_year", value_vars=["pd_1y", "pd_3y"], var_name="Ufuk", value_name="PD")
            tr["Ufuk"] = tr["Ufuk"].map({"pd_1y": "1 yıllık PD", "pd_3y": "3 yıllık PD"})
            tr["Etiket"] = tr["PD"].map(pd_str)
            line = alt.Chart(tr).mark_line(point=True).encode(
                x=alt.X("fiscal_year:O", title="Mali yıl", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("PD:Q", title="İflas olasılığı", axis=alt.Axis(format="%")),
                color=alt.Color("Ufuk:N", scale=alt.Scale(range=[RED, AMBER]), legend=alt.Legend(orient="bottom")),
                tooltip=["fiscal_year:O", "Ufuk:N", alt.Tooltip("Etiket:N", title="PD")])
            rule = alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(strokeDash=[5, 4], color=GREY).encode(y="y:Q")
            st.altair_chart((line + rule).properties(height=230), width="stretch")
            st.caption("Kesikli çizgi: alarm eşiği (1 yıllık PD).")

    with right:
        hsel = st.segmented_control("Açıklanan ufuk", [f"{h} yıl" for h in model.horizons], default="1 yıl",
                                    key=f"{kp}_h_{an['key']}") or "1 yıl"
        h = int(hsel.split()[0])
        cur_df = pd.DataFrame([cur])
        tab, base = model.explain(cur_df, prev_df, sel, horizon=h, variant=variant)
        top = tab.head(10).copy()
        top["Etki"] = np.where(top.contribution > 0, "Riski artırıyor", "Riski azaltıyor")
        top["Değer"] = [fmt_feature(f, v) for f, v in zip(top.feature, top.value)]
        top["Sağlıklı şirket medyanı"] = [fmt_feature(f, v) for f, v in zip(top.feature, top.healthy_median)]
        top["İflas öncesi medyan"] = [fmt_feature(f, v) for f, v in zip(top.feature, top.distress_median)]
        top["abs"] = top.contribution.abs()
        st.markdown(f"**Riskin kaynakları ({h} yıllık PD) — SHAP katkıları**")
        ch = alt.Chart(top).mark_bar().encode(
            x=alt.X("contribution:Q", title="Riske katkı (log-odds)"),
            y=alt.Y("label:N", title=None, sort=alt.EncodingSortField(field="abs", order="descending"),
                    axis=alt.Axis(labelLimit=280, labelOverlap=False, labelFontSize=11)),
            color=alt.Color("Etki:N", scale=alt.Scale(domain=["Riski artırıyor", "Riski azaltıyor"],
                                                      range=[RED, GREEN]), legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("label:N", title="Gösterge"), "Değer:N", "Sağlıklı şirket medyanı:N",
                     "İflas öncesi medyan:N", alt.Tooltip("contribution:Q", title="Katkı", format="+.3f")])
        st.altair_chart(ch.properties(height=380), width="stretch")
        ups = tab[tab.contribution > 0].head(3)
        downs = tab[tab.contribution < 0].head(2)
        def factor(a, with_median: bool) -> str:
            if _isnan(a.value):
                return f"{a.label} (veri yok — hesaplanamadı)"
            txt = f"{a.label} = {fmt_feature(a.feature, a.value)}"
            return txt + (f" (sağlıklı medyan {fmt_feature(a.feature, a.healthy_median)})" if with_median else "")

        lines = []
        if len(ups):
            lines.append("**Riski artıran başlıca faktörler:** " + "; ".join(factor(a, True) for a in ups.itertuples()))
        if len(downs):
            lines.append("**Riski azaltan faktörler:** " + "; ".join(factor(a, False) for a in downs.itertuples()))
        if tab.head(10).value.isna().any():
            lines.append("_Eksik göstergeler de modelde bir yöne gider; bu katkılar verinin yokluğunu yansıtır._")
        st.markdown(md("  \n".join(lines)))

    # --- classic scores and ratios ---------------------------------------
    st.divider()
    a, b = st.columns([1, 1.6], gap="large")
    with a:
        st.markdown("**Klasik iflas modelleriyle karşılaştırma**")
        z_zone, z2_zone, zm_zone = classic_zone("z", r["altman_z"]), classic_zone("z2", r["altman_z2"]), \
            classic_zone("zm", r["zmijewski_pd"])
        rows = [("Bu model (XGBoost, 1 yıl)", pd_str(r["pd_1y"]), f"{r['grade']} · {r['grade_label']}"),
                ("Altman Z (1968)", num(r["altman_z"], 2), z_zone[0]),
                ("Altman Z'' (1995, defter değeri)", num(r["altman_z2"], 2), z2_zone[0]),
                ("Zmijewski (1984) olasılığı", pd_str(r["zmijewski_pd"]), zm_zone[0])]
        st.dataframe(pd.DataFrame(rows, columns=["Model", "Skor", "Bölge"]), hide_index=True, width="stretch")
        st.caption("Altman Z: > 2,99 güvenli, 1,81–2,99 gri, < 1,81 sıkıntı. Z'': > 2,6 / 1,1–2,6 / < 1,1. "
                   "Zmijewski: olasılık > %50 sıkıntı. Zaman-dışı testte bu modelin ayırt etme gücü klasik "
                   "skorlardan belirgin şekilde yüksektir (bkz. 'Model & Metodoloji').")
    with b:
        st.markdown("**Finansal oran analizi (benchmark: 8.971 ABD şirketi, 1999–2018)**")
        F = model.feature_frame(pd.DataFrame([cur]), prev_df, sel).iloc[0]
        bench = card["benchmarks"]
        rows = []
        for f in KEY_RATIOS:
            v, hm, dm = F.get(f), bench[f]["healthy_median"], bench[f]["distress_median"]
            status = "–"
            if not _isnan(v) and not _isnan(hm) and not _isnan(dm) and hm != dm:
                pos = (v - hm) / (dm - hm)  # 0 = healthy median, 1 = pre-bankruptcy median
                status = "🔴 İflas öncesi profile yakın" if pos >= 0.66 else "🟠 Zayıf" if pos >= 0.33 else "🟢 Sağlıklı"
            rows.append({"Oran": FEATURE_LABELS_TR[f], "Şirket": fmt_feature(f, v),
                         "Sağlıklı medyan": fmt_feature(f, hm), "İflastan 1 yıl önce (medyan)": fmt_feature(f, dm),
                         "Durum": status})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=458)

    # --- stress test -----------------------------------------------------
    st.divider()
    st.markdown("**🧪 Stres testi / senaryo analizi**")
    st.caption("Senaryo, bu mali yılın tablolarına uygulanır. Satışların maliyeti hasılatla değişir, diğer faaliyet "
               "giderleri sabit kalır (faaliyet kaldıracı); kâr değişimi %21 vergi sonrası nakde ve geçmiş yıl "
               "kârlarına yansır; yeni borç nakit olarak tutulur ve yıllık %7 faiz gideri doğurur (geri ödenen borç faiz "
               "tasarrufu sağlar).")
    preset = st.selectbox("Hazır senaryo", list(PRESETS), key=f"{kp}_preset_{an['key']}")
    p = PRESETS[preset]
    k = f"{kp}_{an['key']}_{preset}"
    s = st.columns(4)
    rv = s[0].slider("Hasılat değişimi (%)", -70, 70, int(round(p["revenue_pct"] * 100)), 5, key=k + "rv")
    gm = s[1].slider("Brüt marj değişimi (puan)", -20, 20, int(round(p["gross_margin_pp"] * 100)), 1, key=k + "gm")
    mv = s[2].slider("Piyasa değeri değişimi (%)", -95, 100, int(round(p["mv_pct"] * 100)), 5, key=k + "mv")
    db = s[3].slider("Toplam borçta değişim (%)", -50, 100, int(round(p["debt_pct"] * 100)), 5, key=k + "db")
    stressed = apply_scenario(cur, rv / 100, gm / 100, mv / 100, db / 100)
    ps = model.predict(pd.DataFrame([stressed]), prev_df, years=sel, force_variant=variant).iloc[0]
    m = st.columns(4)
    m[0].metric("1 yıllık PD (senaryo)", pd_str(ps["pd_1y"]),
                delta=pp_delta(ps["pd_1y"], r["pd_1y"]),
                delta_color="inverse", border=True)
    m[1].metric("3 yıllık PD (senaryo)", pd_str(ps["pd_3y"]),
                delta=pp_delta(ps["pd_3y"], r["pd_3y"]),
                delta_color="inverse", border=True)
    m[2].metric("Risk notu (senaryo)", f"{ps['grade']}", delta=None if ps["grade"] == r["grade"] else f"önce: {r['grade']}",
                delta_color="off", delta_arrow="off", border=True)
    m[3].metric("Alarm (senaryo)", "🚨 VAR" if ps["pd_1y"] >= thr else "✅ YOK", border=True)
    comp = pd.DataFrame({
        "Kalem": ["Hasılat", "FAVÖK", "FVÖK", "Net kâr", "Toplam varlık", "Toplam yükümlülük", "Piyasa değeri"],
        "Mevcut": [money(cur["X16"]), money(complete_identities(pd.DataFrame([cur])).iloc[0]["X4"]), money(cur["X12"]),
                   money(cur["X6"]), money(cur["X10"]), money(cur["X17"]), money(cur["X8"])],
        "Senaryo": [money(stressed["X16"]), money(stressed["X4"]), money(stressed["X12"]), money(stressed["X6"]),
                    money(stressed["X10"]), money(stressed["X17"]), money(stressed["X8"])]})
    with st.expander("Senaryonun tablolara etkisi"):
        st.dataframe(comp, hide_index=True, width="stretch")

    # --- data lineage ----------------------------------------------------
    srcs = (an.get("sources") or {}).get(sel)
    if srcs:
        with st.expander("🔗 Veri kaynağı (XBRL etiketleri)"):
            st.dataframe(pd.DataFrame([{"Kalem": f"{k_} {RAW_LABELS[k_][0]}" if k_ in RAW_LABELS else k_,
                                        "Kaynak": v_ or "–"} for k_, v_ in srcs.items()]),
                         hide_index=True, width="stretch")
            st.caption("Kaynak: SEC EDGAR XBRL Company Facts API (10-K). Piyasa değeri: mali yıl sonu kapanış fiyatı × "
                       "hisse sayısı (hisse bölünmeleri düzeltilmiş) veya SEC 'public float'.")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.title("📉 Kurumsal İflas Riski Analizi")
st.caption("ABD halka açık şirketleri için 1–3 yıllık iflas olasılığı · SEC EDGAR canlı veri · "
           "Açıklanabilir yapay zekâ (XGBoost + SHAP) · Stres testi · Portföy taraması")
tab_live, tab_manual, tab_batch, tab_model = st.tabs(
    ["🔎 Canlı Şirket Analizi", "✍️ Manuel Giriş", "📂 Portföy / Toplu Analiz", "📊 Model & Metodoloji"])

# --- live -------------------------------------------------------------------
with tab_live:
    st.markdown("Şirketin SEC'e verdiği **10-K yıllık raporlarını canlı** olarak çeker (son 8 mali yıl), "
                "18 finansal kalemi otomatik hesaplar ve risk analizini yapar. API anahtarı gerekmez.")

    def _queue(key: str) -> None:
        v = st.session_state.get(key)
        if not v:
            return
        if v in CASES:
            st.session_state["live_run"] = CASES[v][0]
            st.session_state["live_case"] = {"label": v, "filing_date": CASES[v][1]}
        else:
            st.session_state["live_run"] = v
            st.session_state.pop("live_case", None)

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    q = c1.text_input("Hisse kodu, şirket adı veya CIK", placeholder="ör. AAPL · Ford · 320193", key="live_q")
    if c2.button("Analiz et", type="primary", width="stretch") and q.strip():
        st.session_state["live_run"] = q.strip()
        st.session_state.pop("live_case", None)
    st.pills("Popüler şirketler", POPULAR, key="pick_pop", on_change=_queue, args=("pick_pop",))
    st.pills("Gerçek iflas vakaları — model 2018'e kadar veriyle eğitildi, bu şirketleri hiç görmedi",
             list(CASES), key="pick_case", on_change=_queue, args=("pick_case",))

    query = st.session_state.pop("live_run", None)
    if query:
        try:
            with st.spinner(f"SEC EDGAR'dan '{query}' verileri alınıyor…"):
                an = dict(lookup_company(query, 12 if st.session_state.get("live_case") else 8))  # copy of cache
                case = st.session_state.get("live_case")
                if case:
                    an["case"] = case
                    an["key"] = f"{an['key']}-case"
                st.session_state["live"] = an
        except LookupError as e:
            st.error(str(e))
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            msg = f"SEC EDGAR isteği başarısız (HTTP {code})."
            if code == 403:
                msg += (" SEC, otomatik istemcilerden iletişim bilgisi içeren bir User-Agent ister: "
                        "`SEC_USER_AGENT` ortam değişkenini veya Streamlit secret'ını "
                        "'Kurum Adı eposta@adres.com' biçiminde ayarlayın.")
            st.error(msg)
        except requests.RequestException as e:
            st.error(f"Bağlantı hatası: {e}")
    if "live" in st.session_state:
        render_analysis(st.session_state["live"], "live")

# --- manual -----------------------------------------------------------------
EXAMPLES = {
    # Real company-years from the training data (company names are anonymised in the source).
    # C_675, FY2016: a profitable industrial company that stayed alive.
    "Sağlıklı şirket örneği": {"name": "Örnek A — veri setinden C_675 (2016)", "year": 2016, "cur": {
        "X1": 3020.2, "X2": 5845.9, "X3": 248.9, "X5": 1406.5, "X6": 605.9, "X7": 1223.1, "X8": 13657.2,
        "X10": 5694.3, "X11": 1840.9, "X12": 1214.3, "X14": 1628.9, "X15": 6841.3, "X16": 10137.2, "X17": 3788.5},
        "prev": {"X1": 3048.6, "X6": 769.0, "X8": 12566.5, "X10": 5857.8, "X12": 1345.7, "X14": 1788.5,
                 "X15": 6581.0, "X16": 9973.4, "X17": 3505.0}},
    # C_6315, FY2014: its last statement before filing. Debt moved from long- to short-term
    # (covenant breach) and the market value fell 93 % within a year.
    "Sıkıntılı şirket örneği": {"name": "Örnek B — veri setinden C_6315 (2014, iflastan önceki son yıl)",
                                "year": 2014, "cur": {
        "X1": 423.3, "X2": 373.0, "X3": 61.1, "X5": 8.3, "X6": -103.1, "X7": 65.2, "X8": 35.7,
        "X10": 1214.3, "X11": 0.0, "X12": 88.0, "X14": 2141.0, "X15": -1867.6, "X16": 569.4, "X17": 2352.2},
        "prev": {"X1": 394.0, "X6": 161.6, "X8": 544.3, "X10": 1369.7, "X12": 125.3, "X14": 134.8,
                 "X15": -1726.5, "X16": 561.6, "X17": 2375.7}},
}
GROUPS = {
    "Bilanço": ["X10", "X1", "X5", "X7", "X14", "X11", "X17", "X15"],
    "Gelir tablosu": ["X16", "X2", "X3", "X12", "X6"],
    "Piyasa": ["X8"],
}
HELP = {
    "X8": "Hisse fiyatı × dolaşımdaki hisse sayısı (mali yıl sonu). Halka açık değilse 0 bırakın: "
          "model yalnızca muhasebe verisiyle çalışan varyantı kullanır.",
    "X12": "Esas faaliyet kârı (amortisman sonrası, faiz ve vergi öncesi).",
    "X15": "Birikmiş kârlar; birikmiş zarar varsa negatif girin.",
    "X11": "Uzun vadeli finansal borçların kısa vadeli kısmı hariç tutarı.",
}

UNITS = {"Milyon": 1.0, "Bin": 1e-3, "Tam tutar": 1e-6}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_fx(ccy: str, year: int):
    return sec.fx_per_usd(ccy, year)


with tab_manual:
    st.markdown("Herhangi bir şirketin (halka açık olmayan veya ABD dışı şirketler dahil) finansal tablolarını "
                "girin. Tutarları **raporlandığı birim ve para biriminde** yazın: uygulama, her yılı kendi yıl sonu "
                "kuruyla USD'ye çevirir. FAVÖK, net satış, brüt kâr ve faaliyet giderleri otomatik hesaplanır.")
    st.caption("Model, ABD'de halka açık, finans dışı şirketlerle eğitildi. Banka, sigorta ve aracı kurumlar için "
               "uygun değildir; ABD dışı şirketlerde sonuç göstergedir.")

    def _load_example() -> None:
        ex = EXAMPLES.get(st.session_state.get("m_example"))
        if not ex:
            return
        st.session_state["m_name"] = ex["name"]
        st.session_state["m_year"] = ex["year"]
        st.session_state["m_unit"] = "Milyon"
        st.session_state["m_ccy"] = "USD"
        st.session_state["m_fx"] = None
        st.session_state["m_fx_prev"] = None
        for c_ in INPUT_COLS:
            st.session_state[f"m_{c_}"] = ex["cur"].get(c_, 0.0)
        st.session_state["m_has_prev"] = True
        for c_ in PREV_COLS:
            st.session_state[f"mp_{c_}"] = ex["prev"].get(c_, 0.0)

    st.segmented_control("Örnek veri yükle", list(EXAMPLES), key="m_example", on_change=_load_example)
    st.session_state.setdefault("m_name", "")
    st.session_state.setdefault("m_year", date.today().year - 1)
    st.session_state.setdefault("m_has_prev", False)
    st.session_state.setdefault("m_unit", "Milyon")
    st.session_state.setdefault("m_ccy", "USD")
    st.session_state.setdefault("m_fx", None)
    st.session_state.setdefault("m_fx_prev", None)
    for c_ in INPUT_COLS:
        st.session_state.setdefault(f"m_{c_}", None)
    for c_ in PREV_COLS:
        st.session_state.setdefault(f"mp_{c_}", None)

    with st.form("manual_form"):
        h1, h2 = st.columns([3, 1])
        h1.text_input("Şirket adı (isteğe bağlı)", key="m_name")
        h2.number_input("Mali yıl", min_value=1990, max_value=2035, step=1, key="m_year")
        h3, h4, f1, f2 = st.columns(4)
        h3.selectbox("Tutar birimi", list(UNITS), key="m_unit",
                     help="Tablolardaki tutarların birimi: milyon (ör. 2,5 milyar = 2500), bin veya tam tutar.")
        h4.selectbox("Para birimi", list(sec.CURRENCIES), key="m_ccy",
                     format_func=lambda c: f"{c} — {sec.CURRENCIES[c]}")
        f1.number_input("Kur, mali yıl sonu (1 USD = ?)", min_value=0.0, value=None, format="%.4f", key="m_fx",
                        placeholder="otomatik", help="USD dışı para biriminde boş bırakırsanız yıl sonu kuru "
                        "Yahoo Finance'ten otomatik alınır. Mali yılınız Aralık'ta bitmiyorsa dönem sonu kurunu girin.")
        f2.number_input("Kur, önceki yıl sonu (1 USD = ?)", min_value=0.0, value=None, format="%.4f",
                        key="m_fx_prev", placeholder="otomatik",
                        help="Önceki yıl verisi için. Enflasyon muhasebesi (TMS 29) uygulanan tablolarda önceki yıl "
                             "rakamları cari yılın satın alma gücüyle yeniden düzenlendiğinden, buraya cari yıl "
                             "kurunu girin.")
        cols = st.columns(3, gap="large")
        for col, (gname, items) in zip(cols, GROUPS.items()):
            with col:
                st.markdown(f"**{gname}**")
                for c_ in items:
                    tr, en = RAW_LABELS[c_]
                    st.number_input(f"{tr} ({c_})", value=None, step=1.0, format="%.1f", key=f"m_{c_}",
                                    help=f"{en}. " + HELP.get(c_, ""), placeholder="tutar")
        with st.expander("Önceki mali yıl (isteğe bağlı) — trend göstergelerini etkinleştirir"):
            st.toggle("Önceki yıl verilerini kullan", key="m_has_prev")
            pc = st.columns(3)
            for i, c_ in enumerate(PREV_COLS):
                pc[i % 3].number_input(f"{RAW_LABELS[c_][0]} ({c_}) — önceki yıl", value=None, step=1.0,
                                       format="%.1f", key=f"mp_{c_}")
        submitted = st.form_submit_button("Risk analizini çalıştır", type="primary", width="stretch")

    if submitted:
        year = int(st.session_state["m_year"])
        unit, ccy = st.session_state["m_unit"], st.session_state["m_ccy"]
        has_prev = bool(st.session_state.get("m_has_prev"))
        rates, fx_err = {}, None
        for y_, key_ in [(year, "m_fx")] + ([(year - 1, "m_fx_prev")] if has_prev else []):
            given = st.session_state.get(key_)
            if ccy == "USD":
                rates[y_] = (1.0, None)
            elif given:
                rates[y_] = (float(given), "kullanıcı")
            else:
                got = get_fx(ccy, y_)
                if got is None:
                    fx_err = (f"{y_} yıl sonu {ccy}/USD kuru alınamadı; lütfen kur alanına elle girin "
                              f"(1 USD kaç {ccy}).")
                    break
                rates[y_] = (got[0], f"Yahoo Finance, {got[1].date()}")
        if fx_err:
            st.error(fx_err)
        else:
            def _to_musd(v, y_):
                return np.nan if v is None else float(v) * UNITS[unit] / rates[y_][0]

            cur_in = {c_: _to_musd(st.session_state.get(f"m_{c_}"), year) for c_ in INPUT_COLS}
            for c_ in ("X5", "X7", "X11", "X3", "X8"):
                if _isnan(cur_in[c_]):
                    cur_in[c_] = 0.0
            errs = [m_ for lvl, m_ in check_statement(cur_in) if lvl == ERROR]
            if errs:
                for m_ in errs:
                    st.error(md(m_))
            else:
                rows = [{"fiscal_year": year, **cur_in, "_score": True}]
                if has_prev:
                    pv = {c_: _to_musd(st.session_state.get(f"mp_{c_}"), year - 1) for c_ in PREV_COLS}
                    if not _isnan(pv.get("X10")) and pv["X10"] > 0:
                        rows.append({"fiscal_year": year - 1, **pv, "_score": False})
                hist = complete_identities(pd.DataFrame(rows))
                name = st.session_state.get("m_name") or "Manuel giriş"
                conv = None
                if ccy != "USD" or unit != "Milyon":
                    parts = [f"Girilen tutarlar ({unit.lower()} {ccy}) milyon USD'ye çevrildi."]
                    if ccy != "USD":
                        parts += [f"{y_}: 1 USD = {num(r_, 4)} {ccy} ({src_})" for y_, (r_, src_) in sorted(rates.items())]
                    conv = " ".join(parts)
                st.session_state["manual"] = {"key": f"man-{abs(hash((name, year, str(rows)))) % 10**8}",
                                              "title": name, "source": "manual", "history": hist,
                                              "conversion": conv, "foreign": ccy != "USD"}
    if "manual" in st.session_state:
        st.divider()
        render_analysis(st.session_state["manual"], "manual")

# --- batch ------------------------------------------------------------------
ALIASES = {"company_name": "company", "sirket": "company", "şirket": "company", "year": "fiscal_year",
           "yil": "fiscal_year", "yıl": "fiscal_year", "mali_yil": "fiscal_year"}


def read_table(upload) -> pd.DataFrame:
    name = upload.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(upload)
    raw = upload.getvalue().decode("utf-8-sig", errors="replace")
    first = raw.splitlines()[0] if raw else ""
    sep = ";" if first.count(";") > first.count(",") else ","
    return pd.read_csv(io.StringIO(raw), sep=sep, decimal="," if sep == ";" and "." not in first else ".")


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.rename(columns={c: ALIASES.get(str(c).strip().lower(), str(c).strip()) for c in df.columns}).copy()
    missing = [c for c in INPUT_COLS if c not in d]
    if missing:
        raise ValueError("Eksik sütunlar: " + ", ".join(missing))
    if "company" not in d:
        d["company"] = [f"Satır {i + 1}" for i in range(len(d))]
    if "fiscal_year" not in d:
        d["fiscal_year"] = date.today().year - 1
    for c in RAW_COLS:
        if c in d:
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(" ", "").str.replace(",", "."), errors="coerce") \
                if d[c].dtype == object else pd.to_numeric(d[c], errors="coerce")
    for c in DERIVED_COLS:
        d[c] = np.nan
    d = complete_identities(d)
    d["fiscal_year"] = pd.to_numeric(d["fiscal_year"], errors="coerce").fillna(date.today().year - 1).astype(int)
    key = d[["company", "fiscal_year"]].copy()
    prev = d.assign(fiscal_year=d["fiscal_year"] + 1).drop_duplicates(["company", "fiscal_year"])
    prev = key.merge(prev, on=["company", "fiscal_year"], how="left")[RAW_COLS]
    preds = model.predict(d[RAW_COLS], prev, years=d["fiscal_year"].to_numpy())
    checks = [check_statement({c: d.iloc[i][c] for c in RAW_COLS}) for i in range(len(d))]
    out = pd.DataFrame({"Şirket": d["company"].astype(str), "Mali yıl": d["fiscal_year"]})
    for h in model.horizons:
        out[f"PD {h} yıl"] = preds[f"pd_{h}y"].round(5)
    out["Risk notu"] = preds["grade"]
    out["Risk düzeyi"] = preds["grade_label"]
    out["Alarm"] = [p >= alarm_threshold(v) for p, v in zip(preds["pd_1y"], preds["variant"])]
    out["Altman Z"] = preds["altman_z"].round(2)
    out["Zmijewski PD"] = preds["zmijewski_pd"].round(4)
    out["Model"] = preds["variant"]
    out["Veri kontrolü"] = ["; ".join(m for lvl, m in c if lvl == ERROR) or
                            ("uyarı: " + "; ".join(m for _, m in c) if c else "OK") for c in checks]
    bad = [any(lvl == ERROR for lvl, _ in c) for c in checks]
    for h in model.horizons:
        out.loc[bad, f"PD {h} yıl"] = np.nan
    out.loc[bad, ["Risk notu", "Risk düzeyi"]] = "-"
    out.loc[bad, "Alarm"] = False
    return out


def show_results(res: pd.DataFrame, fname: str) -> None:
    n_alarm = int(res["Alarm"].sum())
    c = st.columns(3)
    c[0].metric("Analiz edilen", f"{len(res)}", border=True)
    c[1].metric("Alarm veren", f"{n_alarm}", border=True)
    c[2].metric("Medyan 1 yıllık PD", pd_str(res["PD 1 yıl"].median()), border=True)
    cfg = {f"PD {h} yıl": st.column_config.ProgressColumn(f"PD {h} yıl", format="percent", min_value=0,
                                                          max_value=max(0.3, float(res[f'PD {h} yıl'].max() or 0)))
           for h in model.horizons}
    cfg["Zmijewski PD"] = st.column_config.NumberColumn("Zmijewski PD", format="percent",
                                                        help="Zmijewski (1984) probit modelinin iflas olasılığı")
    cfg["Altman Z"] = st.column_config.NumberColumn("Altman Z", format="%.2f",
                                                    help="Altman (1968) Z-skoru: >2,99 güvenli, <1,81 sıkıntı")
    st.dataframe(res.sort_values("PD 1 yıl", ascending=False), hide_index=True, width="stretch", column_config=cfg)
    order = [g["grade"] for g in card["grades"]]
    cnt = res[res["Risk notu"] != "-"].groupby("Risk notu").size().reindex(order, fill_value=0).reset_index(name="Adet")
    chart = alt.Chart(cnt).mark_bar().encode(
        x=alt.X("Risk notu:N", sort=order, title="Gösterge risk notu", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Adet:Q", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Risk notu:N", scale=alt.Scale(domain=order, range=[GRADE_COLOR[g] for g in order]),
                        legend=None), tooltip=["Risk notu", "Adet"])
    st.altair_chart(chart.properties(height=220), width="stretch")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter") as xw:
        res.to_excel(xw, index=False, sheet_name="Risk")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Excel olarak indir", buf.getvalue(), f"{fname}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    d2.download_button("⬇️ CSV olarak indir", res.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                       f"{fname}.csv", "text/csv", width="stretch")


with tab_batch:
    mode = st.segmented_control("Veri kaynağı", ["📄 Dosya yükle (CSV / Excel)", "📡 Hisse listesi (SEC canlı)"],
                                default="📄 Dosya yükle (CSV / Excel)", key="batch_mode")
    if mode == "📡 Hisse listesi (SEC canlı)":
        st.markdown("Bir izleme listesindeki şirketlerin en son 10-K verileriyle risk taraması (en fazla 30 şirket).")
        txt = st.text_area("Hisse kodları (virgül veya satır ile ayırın)",
                           "AAPL, MSFT, KO, F, GM, BA, AAL, CCL, M, KSS, LUMN, AMC, BYND, PTON", key="batch_tickers")
        if st.button("Taramayı başlat", type="primary", key="batch_go"):
            tickers = [t.strip().upper() for t in txt.replace("\n", ",").split(",") if t.strip()][:30]
            rows, errs = [], []
            bar = st.progress(0.0, text="Başlıyor…")
            for i, t in enumerate(tickers):
                bar.progress((i + 1) / len(tickers), text=f"{t} alınıyor ({i + 1}/{len(tickers)})")
                try:
                    an = lookup_company(t)
                    hst = an["history"].sort_values("fiscal_year")
                    last = hst.iloc[-1]
                    rows.append({"company": f"{t} — {an['title']}", "fiscal_year": int(last["fiscal_year"]),
                                 **{c: last[c] for c in RAW_COLS}})
                    if len(hst) > 1:
                        pr = hst.iloc[-2]
                        rows.append({"company": f"{t} — {an['title']}", "fiscal_year": int(pr["fiscal_year"]),
                                     **{c: pr[c] for c in RAW_COLS}, "_prev_only": True})
                except Exception as e:  # noqa: BLE001 - show every failure to the user
                    errs.append(f"{t}: {e}")
            bar.empty()
            if rows:
                tbl = pd.DataFrame(rows)
                res = score_table(tbl.drop(columns=["_prev_only"], errors="ignore"))
                keep = ~tbl.get("_prev_only", pd.Series(False, index=tbl.index)).fillna(False).astype(bool).to_numpy()
                st.session_state["batch_live"] = res[keep].reset_index(drop=True)
            for e in errs:
                st.warning(e)
        if "batch_live" in st.session_state:
            show_results(st.session_state["batch_live"], "izleme_listesi_risk")
    else:
        st.markdown("Her satır bir şirket-yılı olmalı. Gerekli sütunlar: **" + ", ".join(INPUT_COLS) +
                    "** (milyon USD). İsteğe bağlı: `company`, `fiscal_year`. Aynı şirketin önceki yılı da "
                    "dosyadaysa trend göstergeleri otomatik kullanılır. Eğitim veri setinin kendi formatı "
                    "(`company_name;status_label;year;X1…X18`) da doğrudan yüklenebilir.")
        tmpl = pd.DataFrame([{"company": "Örnek A", "fiscal_year": 2016, **EXAMPLES["Sağlıklı şirket örneği"]["cur"]},
                             {"company": "Örnek B", "fiscal_year": 2014, **EXAMPLES["Sıkıntılı şirket örneği"]["cur"]}])
        st.download_button("⬇️ Şablon CSV indir", tmpl.to_csv(index=False).encode("utf-8-sig"), "sablon.csv",
                           "text/csv")
        up = st.file_uploader("CSV veya Excel dosyası", type=["csv", "xlsx"], key="batch_file")
        if up is not None:
            try:
                df_in = read_table(up)
                if len(df_in) > 50_000:
                    st.warning("İlk 50.000 satır analiz edildi.")
                    df_in = df_in.head(50_000)
                with st.spinner(f"{len(df_in):,} satır skorlanıyor…"):
                    res = score_table(df_in)
                show_results(res, Path(up.name).stem + "_risk")
            except Exception as e:  # noqa: BLE001
                st.error(f"Dosya okunamadı: {e}")

# --- model & methodology ----------------------------------------------------
with tab_model:
    v = card["variants"][MAIN]
    t1, t3 = v["test"]["h1"], v["test"]["h3"]
    la = card["legacy_audit"]
    st.markdown("#### Zaman-dışı test: model hiç görmediği 2015–2018 mali yıllarında")
    c = st.columns(5)
    c[0].metric("AUC (1 yıl)", num(t1["auc"], 3), border=True, help="Rastgele bir iflas eden şirketi rastgele bir "
                "sağlam şirketten daha riskli sıralama olasılığı. 0,5 = yazı-tura.")
    c[1].metric("PR-AUC (1 yıl)", num(t1["pr_auc"], 3), border=True,
                help=f"Dengesiz veride asıl ölçüt. Rastgele model = olay oranı ({pct(t1['event_rate'], 1)}).")
    c[2].metric("İlk %10 yakalama", pct(t1["top10_capture"], 0), border=True,
                help="En riskli %10'luk dilim incelendiğinde yakalanan iflasların payı.")
    c[3].metric("Brier skoru", num(t1["brier"], 4), border=True, help="Olasılık kalibrasyonu (düşük = iyi).")
    c[4].metric("AUC (3 yıl)", num(t3["auc"], 3), border=True)

    st.markdown("#### Eski uygulama ile karşılaştırma (aynı test seti, 1 yıllık iflas)")
    old = la["legacy_recipe_oot_h1"]
    comp = pd.DataFrame([
        {"Yaklaşım": "Eski: ham X1-X18, şirket bazlı etiket, scale_pos_weight + eşik 0,40",
         "Doğruluk": old["accuracy"], "Kesinlik": old["precision"], "Duyarlılık": old["recall"], "F1": old["f1"],
         "AUC": old["auc"], "PR-AUC": old["pr_auc"], "Brier": old["brier"], "Alarm sayısı": old["alarms"]},
        {"Yaklaşım": "Yeni: oranlar + iflas ufku etiketi + monoton XGBoost (F1 eşiği)",
         "Doğruluk": t1["accuracy"], "Kesinlik": t1["precision"], "Duyarlılık": t1["recall"], "F1": t1["f1"],
         "AUC": t1["auc"], "PR-AUC": t1["pr_auc"], "Brier": t1["brier"], "Alarm sayısı": t1["alarms"]},
        {"Yaklaşım": "Yeni, temkinli (F2 eşiği)", **{k_: t1["at_f2_threshold"][k2] for k_, k2 in
         [("Doğruluk", "accuracy"), ("Kesinlik", "precision"), ("Duyarlılık", "recall"), ("F1", "f1"),
          ("AUC", "auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier"), ("Alarm sayısı", "alarms")]}},
    ])
    fmt = {k_: st.column_config.NumberColumn(format="%.3f") for k_ in
           ["Doğruluk", "Kesinlik", "Duyarlılık", "F1", "AUC", "PR-AUC", "Brier"]}
    st.dataframe(comp, hide_index=True, width="stretch", column_config=fmt)
    st.caption(f"Test: {t1['n']:,} şirket-yılı, {t1['events']} iflas (olay oranı {pct(t1['event_rate'], 2)}). "
               f"Her şeye 'hayatta' diyen model bile %{num((1 - t1['event_rate']) * 100, 1)} doğruluk alır; bu yüzden "
               "doğruluk (accuracy) bu problemde yanıltıcıdır.".replace(",", "."))

    g1, g2 = st.columns(2, gap="large")
    curves = v.get("test_curves_h1") or card["variants"]["market_static"]["test_curves_h1"]
    with g1:
        roc = pd.DataFrame(curves["roc"])
        chart = alt.Chart(roc).mark_line(color=BLUE).encode(
            x=alt.X("fpr:Q", title="Yanlış alarm oranı"), y=alt.Y("tpr:Q", title="Yakalanan iflas oranı"))
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=GREY).encode(x="x", y="y")
        st.markdown("**ROC eğrisi (test, 1 yıl)**")
        st.altair_chart((chart + diag).properties(height=260), width="stretch")
    with g2:
        cal = pd.DataFrame(curves["calibration"])
        mx = float(max(cal["pred"].max(), cal["actual"].max()))
        pts = alt.Chart(cal).mark_line(point=True, color=RED).encode(
            x=alt.X("pred:Q", title="Tahmin edilen PD (ondalık dilim ort.)", axis=alt.Axis(format="%")),
            y=alt.Y("actual:Q", title="Gerçekleşen iflas oranı", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("pred:Q", format=".2%"), alt.Tooltip("actual:Q", format=".2%"), "n:Q"])
        diag = alt.Chart(pd.DataFrame({"x": [0, mx], "y": [0, mx]})).mark_line(strokeDash=[4, 4], color=GREY).encode(x="x", y="y")
        st.markdown("**Kalibrasyon (test, 1 yıl)** — çizgiye yakın = olasılıklar güvenilir")
        st.altair_chart((pts + diag).properties(height=260), width="stretch")

    st.markdown("**Risk notlarının gerçekleşen iflas oranları (test 2015–2018)**")
    gr = pd.DataFrame(curves["grades"]).rename(columns={"grade": "Not", "n": "Şirket-yılı", "events": "İflas",
                                                        "realized": "Gerçekleşen oran", "mean_pd": "Ortalama PD"})
    st.dataframe(gr, hide_index=True, width="stretch", column_config={
        "Gerçekleşen oran": st.column_config.NumberColumn(format="percent"),
        "Ortalama PD": st.column_config.NumberColumn(format="percent")})

    st.markdown("**Klasik iflas modelleriyle karşılaştırma (test 2015–2018, 1 yıl)**")
    base_rows = [{"Model": "Bu model — dengeli eşik", "AUC": t1["auc"], "PR-AUC": t1["pr_auc"],
                  "İlk %10 yakalama": t1["top10_capture"], "Alarm verilen şirket oranı": t1["alarms"] / t1["n"],
                  "Yakalanan iflas (duyarlılık)": t1["recall"], "Alarmların isabeti (kesinlik)": t1["precision"]},
                 {"Model": "Bu model — temkinli eşik", "AUC": t1["auc"], "PR-AUC": t1["pr_auc"],
                  "İlk %10 yakalama": t1["top10_capture"],
                  "Alarm verilen şirket oranı": t1["at_f2_threshold"]["alarms"] / t1["n"],
                  "Yakalanan iflas (duyarlılık)": t1["at_f2_threshold"]["recall"],
                  "Alarmların isabeti (kesinlik)": t1["at_f2_threshold"]["precision"]}]
    zone = {"Altman Z (1968)": "Z < 1,81", "Altman Z'' (1995)": "Z'' < 1,1", "Zmijewski (1984)": "PD > %50"}
    for k_, v_ in card["baselines_test_h1"].items():
        base_rows.append({"Model": f"{k_} — sıkıntı bölgesi ({zone.get(k_, '')})", "AUC": v_["auc"],
                          "PR-AUC": v_["pr_auc"], "İlk %10 yakalama": v_["top10_capture"],
                          "Alarm verilen şirket oranı": v_.get("flag_rate"),
                          "Yakalanan iflas (duyarlılık)": v_.get("recall"),
                          "Alarmların isabeti (kesinlik)": v_.get("precision")})
    pc = st.column_config.NumberColumn(format="percent")
    st.dataframe(pd.DataFrame(base_rows), hide_index=True, width="stretch",
                 column_config={"AUC": st.column_config.NumberColumn(format="%.3f"),
                                "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                                "İlk %10 yakalama": pc, "Alarm verilen şirket oranı": pc,
                                "Yakalanan iflas (duyarlılık)": pc, "Alarmların isabeti (kesinlik)": pc})
    if "auc_ci95" in t1:
        st.caption(f"%95 bootstrap güven aralıkları — AUC: {num(t1['auc_ci95'][0], 3)}–{num(t1['auc_ci95'][1], 3)}, "
                   f"PR-AUC: {num(t1['pr_auc_ci95'][0], 3)}–{num(t1['pr_auc_ci95'][1], 3)}. Klasik modeller iflasları "
                   "yakalar gibi görünür, ancak bunu şirketlerin üçte biri ile yarısına alarm vererek yapar.")

    cs_path = ROOT / "reports" / "case_studies.json"
    if cs_path.exists():
        import json as _json
        cs_data = _json.loads(cs_path.read_text(encoding="utf-8"))
        sm = cs_data["summary"]
        st.markdown(f"**Gerçek dünya testi: 2020–2024 arasında iflas eden {sm['n']} ABD şirketi** — her biri için "
                    "iflas başvurusundan *önce* yayımlanmış son 10-K, SEC EDGAR'dan canlı çekilip skorlandı.")
        k = st.columns(4)
        k[0].metric("Dengeli eşikte alarm", f"{sm['alarm_f1']} / {sm['n']}", border=True)
        k[1].metric("Temkinli eşikte alarm", f"{sm['alarm_f2']} / {sm['n']}", border=True)
        k[2].metric("B veya daha kötü not", f"{sm['grade_b_or_worse']} / {sm['n']}", border=True)
        k[3].metric("Medyan göreli konum", f"en riskli %{num(100 - sm['median_percentile'], 0)}", border=True)
        cst = pd.DataFrame(cs_data["cases"])[["company", "filing_date", "fiscal_year", "report_filed",
                                              "months_before_filing", "pd_1y", "grade", "alarm_f1", "altman_z"]]
        cst.columns = ["Şirket", "İflas başvurusu", "Mali yıl", "10-K yayını", "Başvurudan kaç ay önce",
                       "1 yıllık PD", "Not", "Alarm", "Altman Z"]
        cst["Altman Z"] = cst["Altman Z"].map(z_text)
        st.dataframe(cst.sort_values("İflas başvurusu"), hide_index=True, width="stretch", column_config={
            "1 yıllık PD": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=0.2)})
        st.caption("Bilinen iflaslardan oluşur (seçim yanlılığı); yanlış alarm oranı aşağıdaki kontrol grubunda "
                   "ölçülür. Kaçırılan vakalar öğreticidir: Hertz'in iflası COVID-19 kaynaklı ani bir şoktu; "
                   "Lordstown gelir üretmeyen bir girişimdi (veri setinde benzeri az).")

    cg_path = ROOT / "reports" / "control_group.json"
    if cg_path.exists():
        import json as _json
        cg = _json.loads(cg_path.read_text(encoding="utf-8"))
        sm = cg["summary"]
        st.markdown(f"**Kontrol grubu: rastgele seçilen {sm['companies']} finans dışı ABD şirketi, "
                    f"{num(sm['firm_years'], 0)} şirket-yılı (FY2019–2024)** — vaka çalışmalarıyla aynı yöntemle skorlandı. "
                    "Bu şirketlerin raporlarından sonraki 12 ayda iflas bildirimi yoksa her alarm bir *yanlış alarm*dır.")
        k = st.columns(4)
        k[0].metric("Yanlış alarm", pct(sm["false_alarm_rate_f1"], 1), border=True,
                    help="Dengeli (F1) eşikte, iflas etmeyen şirket-yıllarına verilen alarm oranı.")
        k[1].metric("Temkinli", pct(sm["false_alarm_rate_f2"], 1), border=True,
                    help="Temkinli (F2) eşikte, iflas etmeyen şirket-yıllarına verilen alarm oranı.")
        k[2].metric("Altman Z", pct(sm["altman_distress_rate"], 0), border=True,
                    help="Aynı şirketlerde Altman Z < 1,81 oranı (klasik modelin yanlış alarmı).")
        k[3].metric("Medyan PD", pd_str(sm["median_pd_1y"]), border=True,
                    help="Kontrol grubundaki şirket-yıllarının medyan 1 yıllık iflas olasılığı.")
        if "implied_precision_f1_at_base_0.01" in sm:
            st.caption(f"Vaka çalışmalarındaki yakalama oranı (%{num(100 * sm['case_recall_f1'], 0)}) ile birlikte: "
                       f"yılda şirketlerin %1'inin battığı bir evrende, dengeli eşikteki bir alarmın gerçekten iflasla "
                       f"sonuçlanma olasılığı yaklaşık %{num(100 * sm['implied_precision_f1_at_base_0.01'], 0)} "
                       f"(taban oranın ~{num(sm['implied_precision_f1_at_base_0.01'] / 0.01, 0)} katı). "
                       f"Örneklem bugün listede olan şirketlerden çekildi (hayatta kalma yanlılığı); "
                       f"{sm['bankruptcies_within_1y']} şirket-yılında 12 ay içinde iflas bildirimi var.")
        with st.expander("En yüksek PD alan ve iflas etmeyen şirketler (yanlış alarmların niteliği)"):
            top = pd.DataFrame(cg["highest_pd_without_bankruptcy"])[["name", "ticker", "fiscal_year", "pd_1y",
                                                                     "grade", "altman_z"]]
            top.columns = ["Şirket", "Hisse", "Mali yıl", "1 yıllık PD", "Not", "Altman Z"]
            top["Altman Z"] = top["Altman Z"].map(z_text)
            st.dataframe(top, hide_index=True, width="stretch", column_config={
                "1 yıllık PD": st.column_config.NumberColumn(format="percent")})

    rt_path = ROOT / "reports" / "recent_test.json"
    if rt_path.exists():
        import json as _json
        rt = _json.loads(rt_path.read_text(encoding="utf-8"))
        a, m_ = rt["all"], rt["material"]
        st.markdown(f"**En güncel test: {rt['window'][0][:4]}–{rt['window'][1][:4]} iflasları** — SEC'e "
                    f"{rt['window'][0]} ile {rt['window'][1]} arasında verilen *tüm* 8-K Madde 1.03 (iflas) "
                    f"bildirimleri tarandı ({rt['companies']} şirket; liste elle seçilmedi). Finans dışı ve iflastan "
                    f"önce güncel 10-K'sı olan {a['bankrupt']} şirket, son 10-K'sıyla skorlandı; aynı dönemde "
                    f"batmayan {a['survivors']} kontrol şirketiyle karşılaştırıldı.")
        k = st.columns(4)
        k[0].metric("AUC", num(a["auc"], 3), border=True,
                    help=f"%95 güven aralığı {num(a['auc_ci95'][0], 2)}–{num(a['auc_ci95'][1], 2)}. "
                         f"Altman Z'nin aynı örneklemdeki AUC'si {num(a['altman_auc'], 2)}.")
        k[1].metric("Yakalama", pct(a["recall_f1"], 0), border=True,
                    help=f"Alarm verilen iflasların oranı (dengeli eşik). Temkinli eşikte {pct(a['recall_f2'], 0)}.")
        k[2].metric("B ve altı", pct(a["b_or_worse"], 0), border=True,
                    help="B veya daha kötü risk notu alan iflasların oranı.")
        k[3].metric("Yanlış alarm", pct(a["false_alarm_f1"], 1), border=True,
                    help="Aynı dönemde iflas etmeyen kontrol şirketlerinde, dengeli eşikte.")
        st.caption(f"Varlıkları 100 milyon $'ın üzerindeki {m_['bankrupt']} şirkette: AUC {num(m_['auc'], 3)}, "
                   f"yakalanan iflas {pct(m_['recall_f1'], 0)}. Raporu iflastan en az 6 ay önce yayımlanmış "
                   f"{rt['report_6m_before']['bankrupt']} şirkette: AUC {num(rt['report_6m_before']['auc'], 3)}, "
                   f"yakalanan {pct(rt['report_6m_before']['recall_f1'], 0)}. Model {rt.get('model_trained_at', '')} "
                   "tarihinde 1999–2018 verisiyle eğitildi; bu şirketlerin hiçbirini görmedi.")
        with st.expander(f"{a['bankrupt']} şirketin listesi"):
            cdf = pd.DataFrame(rt["cases"])[["name", "filing_date", "fiscal_year", "months_before_filing",
                                             "total_assets", "pd_1y", "grade", "alarm_f1"]]
            cdf.columns = ["Şirket", "İflas bildirimi", "Mali yıl", "Rapordan iflasa (ay)", "Toplam varlık (mn $)",
                           "1 yıllık PD", "Not", "Alarm"]
            st.dataframe(cdf.sort_values("İflas bildirimi"), hide_index=True, width="stretch", column_config={
                "1 yıllık PD": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=0.2),
                "Toplam varlık (mn $)": st.column_config.NumberColumn(format="%.0f")})

    oc_path = ROOT / "reports" / "overfit_check.json"
    if oc_path.exists():
        import json as _json
        oc = _json.loads(oc_path.read_text(encoding="utf-8"))
        o = oc.get("market_dynamic", {})
        if o:
            g_, pm, ho, sv = o["1_gap"], o["2_label_permutation"], o["3_company_holdout"], o["4_seen_vs_unseen"]
            st.markdown("**Veri sızıntısı ve aşırı öğrenme denetimi** (`python overfit_check.py`; eğitim ≤2014, "
                        "test 2015–2018, 1 yıllık ufuk)")
            st.dataframe(pd.DataFrame([
                {"Kontrol": "Eğitim verisindeki başarı ↔ hiç görülmemiş test", "Sonuç":
                    f"AUC {num(g_['train_in_sample']['auc'], 3)} ↔ {num(g_['test_2015_2018']['auc'], 3)}",
                 "Anlamı": "Fark yok: model eğitim verisini ezberlemiyor"},
                {"Kontrol": f"Etiketler karıştırılarak eğitim ({pm['runs']} deneme)", "Sonuç":
                    f"en yüksek AUC {num(pm['null_auc_max'], 2)} (gerçek {num(pm['real_auc'], 3)})",
                 "Anlamı": "Başarı tesadüf veya sızıntıdan gelmiyor"},
                {"Kontrol": "Etiketsiz 'olağandışılık' skoru", "Sonuç": f"AUC {num(o['2b_unsupervised_anomaly_auc'], 2)}",
                 "Anlamı": "Şans seviyesinin neden 0,5'in üstünde olduğunu açıklar"},
                {"Kontrol": "Şirketlerin yarısıyla eğitim, diğer yarısında test", "Sonuç":
                    f"AUC {num(ho['train_half_A_test_half_B']['auc'], 3)} (tüm şirketlerle {num(ho['train_all_test_half_B']['auc'], 3)})",
                 "Anlamı": "Şirket ezberi yok"},
                {"Kontrol": "Eğitimde görülen ↔ yeni şirketler", "Sonuç":
                    f"AUC {num(sv['seen_in_training']['auc'], 3)} ↔ {num(sv['new_companies']['auc'], 3)}",
                 "Anlamı": "Yeni şirketlerde de aynı başarı"},
                {"Kontrol": "Yalnızca 2010'a kadar veriyle eğitim", "Sonuç": f"AUC {num(o['7_trained_to_2010']['auc'], 3)}",
                 "Anlamı": "Eski veriyle bile yüksek: dönem ezberi yok"},
            ]), hide_index=True, width="stretch")

    ra_path = ROOT / "reports" / "rationality.json"
    if ra_path.exists():
        import json as _json
        ra = _json.loads(ra_path.read_text(encoding="utf-8"))
        st.markdown(f"**Rasyonellik testi:** {ra['sample']} gerçek şirket-yılına ({ra['period']}) muhasebe olarak "
                    "tutarlı şoklar uygulandı; 1 yıllık PD'nin beklenen yönde değişip değişmediği sayıldı "
                    "(`python rationality_check.py`).")
        rr, ambiguous = [], []
        for label, mres in ra["models"].items():
            for r_ in mres["shocks"]:
                if r_["size"] != max(ra["sizes"]):
                    continue
                if r_["expected"] == 0:  # no economically clear direction: reported in the caption
                    ambiguous.append(f"{label.split(' (')[0].lower()}: artan %{num(r_['up_pct'], 0)}, "
                                     f"azalan %{num(r_['down_pct'], 0)}")
                    continue
                exp = {1: "↑ artmalı", -1: "↓ azalmalı"}[r_["expected"]]
                rr.append({"Model": label.split(" (")[0], "Şok (varlıkların %25'i / hasılat −%50)": r_["shock"],
                           "Beklenen": exp, "Doğru yön": r_.get("right_pct"), "Yanlış yön": r_.get("wrong_pct"),
                           "Yanlışların %90'ı en fazla (puan)": r_.get("wrong_p90_pp")})
        rdf = pd.DataFrame(rr)
        for c_ in ("Doğru yön", "Yanlış yön"):
            rdf[c_] = rdf[c_] / 100
        st.dataframe(rdf, hide_index=True, width="stretch", column_config={
            "Doğru yön": st.column_config.NumberColumn(format="percent"),
            "Yanlış yön": st.column_config.NumberColumn(format="percent"),
            "Yanlışların %90'ı en fazla (puan)": st.column_config.NumberColumn(format="%.2f")})
        amb = f" ({'; '.join(ambiguous)})" if ambiguous else ""
        st.caption("Doğru ve yanlış yönün toplamı %100 değildir: ağaç modelleri basamaklı olduğundan bazı şirketlerde "
                   "şok PD'yi anlamlı değiştirmez (0,05 puan veya %5'ten az). 'Borç alıp nakit tutma' net borcu "
                   f"değiştirmediği için ekonomik yönü belirsizdir ve tabloda yer almaz{amb}. "
                   "Ek yön kısıtları denendi; doğrulama (backtest) isabetini düşürdüğü için uygulanmadı.")

    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.markdown("**Model varyantları (test, 1 yıl)**")
        names = {"market_dynamic": "Piyasa + muhasebe + trend", "market_static": "Piyasa + muhasebe",
                 "book_dynamic": "Yalnız muhasebe + trend (halka açık olmayan)", "book_static": "Yalnız muhasebe"}
        vr = pd.DataFrame([{"Varyant": names[k_], "AUC": vv["test"]["h1"]["auc"], "PR-AUC": vv["test"]["h1"]["pr_auc"],
                            "AUC (3 yıl)": vv["test"]["h3"]["auc"], "Brier": vv["test"]["h1"]["brier"]}
                           for k_, vv in card["variants"].items()])
        st.dataframe(vr, hide_index=True, width="stretch", column_config={
            c_: st.column_config.NumberColumn(format="%.3f") for c_ in ["AUC", "PR-AUC", "AUC (3 yıl)"]} |
            {"Brier": st.column_config.NumberColumn(format="%.4f")})
    with b2:
        st.markdown("**Kayan pencereli backtest (1 yıl, her dönem ayrı eğitim)**")
        bt = pd.DataFrame(v["backtest_by_period"]).rename(columns={"period": "Dönem", "events": "İflas",
                                                                   "auc": "AUC", "pr_auc": "PR-AUC",
                                                                   "top10_capture": "İlk %10 yakalama"})
        st.dataframe(bt, hide_index=True, width="stretch",
                     column_config={"AUC": st.column_config.NumberColumn(format="%.3f"),
                                    "PR-AUC": st.column_config.NumberColumn(format="%.3f"),
                                    "İlk %10 yakalama": st.column_config.NumberColumn(format="percent")})

    if "resampling_study" in card:
        st.markdown("**Sınıf dengesizliği stratejileri (aynı sızıntısız protokol, test 2015–2018)**")
        rs = card["resampling_study"]
        rr = pd.DataFrame([{"Yöntem": x["method"], "Eğitim sınıf sayıları (sağlam / iflas)":
                            f"{x['counts_after'][0]:,} / {x['counts_after'][1]:,}".replace(",", "."),
                            "PR-AUC": x["pr_auc"], "AUC": x["auc"], "Brier": x["brier"],
                            "Ortalama tahmin PD": x["mean_pd"]} for x in rs["results"]])
        st.dataframe(rr, hide_index=True, width="stretch", column_config={
            "PR-AUC": st.column_config.NumberColumn(format="%.3f"), "AUC": st.column_config.NumberColumn(format="%.3f"),
            "Brier": st.column_config.NumberColumn(format="%.4f"),
            "Ortalama tahmin PD": st.column_config.NumberColumn(format="percent")})
        st.caption(f"Gerçek olay oranı ≈ {pct(t1['event_rate'], 2)}. SMOTE ailesi sentetik iflaslar ürettiği için "
                   "olasılıkları ~20 kat şişirir ve sıralama gücünü de düşürür. İkili sınıflandırmada "
                   "SMOTETomek'in sampling_strategy='all' ve 'minority' ayarları birebir aynı sonucu verir.")

    imp = pd.DataFrame(list(card["variants"][MAIN]["importance"].items())[:15], columns=["f", "Önem"])
    imp["Gösterge"] = imp["f"].map(FEATURE_LABELS_TR).fillna(imp["f"])
    st.markdown("**En önemli 15 gösterge (kazanç payı)**")
    st.altair_chart(alt.Chart(imp).mark_bar(color=BLUE).encode(
        x=alt.X("Önem:Q", axis=alt.Axis(format="%")),
        y=alt.Y("Gösterge:N", sort="-x", title=None, axis=alt.Axis(labelLimit=280)),
        tooltip=["Gösterge", alt.Tooltip("Önem:Q", format=".1%")]).properties(height=380), width="stretch")

    with st.expander("📘 Metodoloji ve eski uygulamada düzeltilen sorunlar", expanded=False):
        report = ROOT / "reports" / "MODEL_RAPORU.md"
        st.markdown(md(report.read_text(encoding="utf-8")) if report.exists() else "Rapor bulunamadı.")

    st.markdown("#### Veri bağlantısı")
    ua_src = sec.user_agent_source()
    if ua_src in ("secrets", "env"):
        where = "Streamlit secrets" if ua_src == "secrets" else "ortam değişkeni"
        st.caption(f"✅ SEC EDGAR iletişim bilgisi tanımlı ({where}). Canlı analiz istekleri bu bilgiyle "
                   "gönderiliyor; değerin kendisi burada gösterilmez.")
    elif ua_src == "secrets_error":
        st.warning("Secrets ayarı okunamadı (biçim hatası), bu yüzden SEC isteklerinde varsayılan iletişim "
                   "bilgisi kullanılıyor. Değeri tırnak içinde yazın: "
                   '`SEC_USER_AGENT = "Ad Soyad eposta@adres.com"`')
    else:
        st.caption("ℹ️ SEC EDGAR iletişim bilgisi tanımlı değil; varsayılan bilgi kullanılıyor. SEC otomatik "
                   "istemcilerden iletişim bilgisi istediği için `SEC_USER_AGENT` secret'ını eklemeniz önerilir.")
