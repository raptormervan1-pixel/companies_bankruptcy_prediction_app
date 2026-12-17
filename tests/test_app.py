"""User-interface tests: the Streamlit app is driven like a user would (streamlit.testing AppTest).

    python -m pytest -q tests/test_app.py          # SEC tests are skipped when sec.gov is unreachable
"""
import ast
import io
import json
from pathlib import Path

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from bankruptcy.model import RiskModel

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
CARD = json.loads((ROOT / "models" / "model_card.json").read_text(encoding="utf-8"))


def _examples() -> dict:
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    i = src.index("{", src.index("EXAMPLES = {"))
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return ast.literal_eval(src[i:j + 1])
    raise AssertionError("EXAMPLES not found")


EXAMPLES = _examples()


def _sec_reachable() -> bool:
    try:
        return requests.head("https://www.sec.gov/", timeout=5).status_code < 500
    except requests.RequestException:
        return False


network = pytest.mark.skipif(not _sec_reachable(), reason="sec.gov erişilemiyor")


def fresh() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    return at.run()


def metric(at: AppTest, label: str) -> str:
    vals = [m.value for m in at.metric if m.label == label]
    assert vals, f"metric '{label}' not shown"
    return vals[0]


def no_exception(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def run_manual_example(name: str) -> AppTest:
    at = fresh()
    at.button_group(key="m_example").set_value(name).run()
    submit = [b for b in at.button if b.label == "Risk analizini çalıştır"]
    submit[0].click().run()
    no_exception(at)
    return at


# ---------------------------------------------------------------------------
def test_app_starts_and_shows_every_tab():
    at = fresh()
    no_exception(at)
    assert len(at.tabs) == 4
    # the Model tab reads its numbers from the model card
    assert metric(at, "AUC (1 yıl)") == f"{CARD['variants']['market_dynamic']['test']['h1']['auc']:.3f}".replace(".", ",")
    assert not at.error


@pytest.mark.parametrize("secret, shown", [(None, "tanımlı değil"),
                                            ("Test Lab test@example.edu", "tanımlı (Streamlit secrets)")])
def test_model_tab_tells_whether_the_sec_contact_is_set(monkeypatch, secret, shown):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    at = AppTest.from_file(APP, default_timeout=180)
    if secret:
        at.secrets["SEC_USER_AGENT"] = secret
    at.run()
    no_exception(at)
    captions = " ".join(c.value for c in at.caption)
    assert shown in captions
    page = captions + " ".join(m.value for m in at.markdown)
    assert "test@example.edu" not in page  # the value itself is never shown


@pytest.mark.parametrize("name, good", [("Sağlıklı şirket örneği", True), ("Sıkıntılı şirket örneği", False)])
def test_manual_entry_matches_the_model(name, good):
    at = run_manual_example(name)
    ex = EXAMPLES[name]
    m = RiskModel(ROOT / "models")
    exp = m.predict(pd.DataFrame([ex["cur"]]), pd.DataFrame([ex["prev"]]), years=[ex["year"]]).iloc[0]
    assert metric(at, "Gösterge risk notu") == exp["grade"]
    alarm = metric(at, "Erken uyarı alarmı")
    assert ("YOK" in alarm) if good else ("VAR" in alarm)
    assert (exp["pd_1y"] < 0.005) if good else (exp["pd_1y"] > 0.05)


def test_manual_entry_rejects_an_empty_form():
    at = fresh()
    [b for b in at.button if b.label == "Risk analizini çalıştır"][0].click().run()
    no_exception(at)
    assert any("boş bırakılamaz" in e.value for e in at.error)
    assert not [m for m in at.metric if m.label == "Gösterge risk notu"]


def test_manual_entry_in_another_currency_and_unit():
    """Same statements typed in thousands of TRY with explicit rates: analysis runs, size shrinks -> PD changes."""
    at = fresh()
    at.button_group(key="m_example").set_value("Sağlıklı şirket örneği").run()
    for k, v in EXAMPLES["Sağlıklı şirket örneği"]["cur"].items():
        at.session_state[f"m_{k}"] = v * 1000
    for k, v in EXAMPLES["Sağlıklı şirket örneği"]["prev"].items():
        at.session_state[f"mp_{k}"] = v * 1000
    at.session_state["m_unit"] = "Bin"
    at.session_state["m_ccy"] = "TRY"
    at.session_state["m_fx"] = 3.5176
    at.session_state["m_fx_prev"] = 2.9201
    [b for b in at.button if b.label == "Risk analizini çalıştır"][0].click().run()
    no_exception(at)
    assert metric(at, "Gösterge risk notu") in {"AA", "A"}


def test_portfolio_upload_scores_every_row():
    tmpl = pd.DataFrame([{"company": "Örnek A", "fiscal_year": 2016, **EXAMPLES["Sağlıklı şirket örneği"]["cur"]},
                         {"company": "Örnek B", "fiscal_year": 2014, **EXAMPLES["Sıkıntılı şirket örneği"]["cur"]}])
    at = fresh()
    at.file_uploader(key="batch_file").upload("portfoy.csv", tmpl.to_csv(index=False).encode("utf-8"), "text/csv").run()
    no_exception(at)
    assert metric(at, "Analiz edilen") == "2"
    assert metric(at, "Alarm veren") == "1"


def test_portfolio_accepts_the_training_file_format():
    d = pd.read_csv(ROOT / "american_bankruptcy_temizlenmis.csv", sep=";")
    sub = d[d.company_name.isin(d.company_name.drop_duplicates().head(25))]
    buf = io.StringIO()
    sub.to_csv(buf, sep=";", index=False)
    at = fresh()
    at.file_uploader(key="batch_file").upload("veri.csv", buf.getvalue().encode("utf-8"), "text/csv").run()
    no_exception(at)
    assert metric(at, "Analiz edilen") == str(len(sub))


def test_portfolio_reports_a_broken_file():
    at = fresh()
    at.file_uploader(key="batch_file").upload("bozuk.csv", b"a,b\n1,2\n", "text/csv").run()
    no_exception(at)
    assert at.error, "a file without the required columns must produce a visible error"


# --- live SEC data ------------------------------------------------------------
@network
def test_live_analysis_of_a_healthy_large_company():
    at = fresh()
    at.text_input(key="live_q").input("AAPL")
    [b for b in at.button if b.label == "Analiz et"][0].click().run()
    no_exception(at)
    assert metric(at, "Gösterge risk notu") in {"AA", "A", "BBB"}
    assert "YOK" in metric(at, "Erken uyarı alarmı")


@network
def test_live_analysis_of_a_real_bankruptcy_case():
    at = fresh()
    at.button_group(key="pick_case").set_value("Bed Bath & Beyond (2023)").run()
    no_exception(at)
    assert metric(at, "Gösterge risk notu") in {"B", "CCC", "CC-C"}


@network
def test_live_analysis_of_an_unknown_company_shows_a_message():
    at = fresh()
    at.text_input(key="live_q").input("QQZZXX olmayan şirket")
    [b for b in at.button if b.label == "Analiz et"][0].click().run()
    no_exception(at)
    assert at.error
