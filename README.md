# Kurumsal İflas Riski Analizi (ABD halka açık şirketleri)

Bir şirketin **önümüzdeki 1, 2 ve 3 yıl içinde iflas başvurusu yapma olasılığını (PD)** tahmin eden,
gerçek zamanlı veriyle çalışan ve kararlarını açıklayan bir Streamlit uygulaması.

| Özellik | Açıklama |
|---|---|
| 🔎 Canlı analiz | Hisse kodu / şirket adı / CIK girin; son 8 yılın 10-K verisi SEC EDGAR'dan canlı çekilir, 18 kalem otomatik hesaplanır. API anahtarı gerekmez. |
| 📈 PD vade yapısı | 1-2-3 yıllık kümülatif iflas olasılığı, gösterge risk notu (AA … CC-C), göreli konum, yıllara göre risk trendi |
| 🧠 Açıklanabilirlik | Her tahmin için SHAP katkıları: riski hangi oranın ne kadar artırdığı/azalttığı, sağlıklı ve iflas öncesi şirket medyanlarıyla kıyas |
| 🧪 Stres testi | Resesyon, talep çöküşü, kaldıraç artışı gibi hazır senaryolar veya özel şoklar; muhasebe tutarlılığı korunur |
| 📂 Portföy taraması | CSV/Excel yükleyin veya hisse listesi girin; tüm şirketler skorlanır, Excel/CSV olarak indirilir |
| ✍️ Manuel giriş | Halka açık olmayan ve ABD dışı şirketler dahil. Tutarlar milyon / bin / tam tutar ve USD, TRY, EUR, GBP, JPY, CHF, CAD olarak girilebilir; her yıl kendi yıl sonu kuruyla USD'ye çevrilir. Piyasa değeri yoksa yalnızca muhasebe verisiyle çalışan model kullanılır |
| 🛡️ Güvenlik kontrolleri | Eğitim aralığı dışındaki değerler (yazım/birim hatası), finans sektörü (SIC 6000–6799) ve SEC'e verilmiş iflas bildirimleri (8-K Madde 1.03) otomatik uyarılır |
| 📊 Şeffaf metodoloji | Zaman-dışı test, backtest, kalibrasyon, klasik modellerle (Altman, Zmijewski) ve eski uygulamayla karşılaştırma |

## Kurulum ve çalıştırma

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Modeli yeniden eğitmek (≈3 dakika) ve testleri çalıştırmak için:

```powershell
pip install -r requirements-train.txt
python train.py
python case_studies.py      # 2020-2024 gerçek iflaslar (duyarlılık)
python control_group.py     # aynı dönemde iflas etmeyen rastgele şirketler (yanlış alarm oranı)
python rationality_check.py # şok testleri: tahmin finansal mantıkla aynı yönde mi?
python overfit_check.py     # veri sızıntısı ve aşırı öğrenme denetimi
python recent_test.py       # 2025-2026 iflasları (SEC'teki tüm 8-K iflas bildirimleri)
python full_evaluation.py   # tüm performans metrikleri, anlamlılık testleri, alt gruplar, hız
python -m pytest -q         # 66 test: birim, arayüz (Streamlit AppTest), sağlamlık
```

### SEC EDGAR erişimi
SEC, otomatik istemcilerden iletişim bilgisi içeren bir `User-Agent` ister. Kendi bilginizi
`SEC_USER_AGENT` ortam değişkeni veya `.streamlit/secrets.toml` ile verin
(örnek: `.streamlit/secrets.toml.example`). Streamlit Community Cloud'da: *App settings → Secrets*.

## Proje yapısı

```
app.py                  Streamlit uygulaması
train.py                Tekrarlanabilir eğitim hattı (denetim, backtest, test, üretim modelleri)
case_studies.py         2020-2024 gerçek iflas vakalarıyla örneklem dışı kontrol
control_group.py        Aynı dönemde iflas etmeyen rastgele SEC şirketleri: yanlış alarm oranı
rationality_check.py    Şok testleri (zarar, borç, hasılat, piyasa değeri, sermaye artırımı)
overfit_check.py        Sızıntı / aşırı öğrenme: etiket karıştırma, şirket ayrımı, eğitim-test farkı
recent_test.py          2025-2026'da iflas eden tüm finans dışı SEC şirketleri (zaman dışı test)
full_evaluation.py      Kalibrasyon, DeLong testi, alt gruplar, kararlılık, eğitim-uygulama tutarlılığı, hız
bankruptcy/
  features.py           Finansal oranlar, Altman/Zmijewski, yıllık değişim özellikleri
  labels.py             Hedef tanımı (h yıl içinde iflas) ve sızıntısız zaman bölmeleri
  model.py              Skorlama, risk notu, SHAP açıklamaları
  sec_edgar.py          SEC XBRL → X1..X18 eşlemesi, bölünme düzeltmeli piyasa değeri,
                        döviz kurları, sektör (SIC) ve 8-K iflas bildirimleri
  scenario.py           Stres testi senaryoları
  validation.py         Girdi tutarlılık kontrolleri
models/                 XGBoost modelleri (JSON) + model_card.json (tüm metrikler)
reports/                MODEL_RAPORU.md (sorunlar ve çözümler), PERFORMANS_RAPORU.md (tüm testler ve
                        metrikler), case_studies.json, control_group.json, rationality.json,
                        overfit_check.json, recent_test.json, full_evaluation.json, ui_timing.json
legacy/                 Eski uygulama ve model (karşılaştırma için korunuyor)
tests/                  Birim (test_core), arayüz (test_app) ve sağlamlık (test_robustness) testleri
```

Ayrıntılı teknik rapor: [reports/MODEL_RAPORU.md](reports/MODEL_RAPORU.md) · Performans ve test raporu: [reports/PERFORMANS_RAPORU.md](reports/PERFORMANS_RAPORU.md)

> Bu araç karar destek amaçlıdır; yatırım tavsiyesi veya resmi kredi notu değildir.
> Finans sektörü (banka, sigorta) şirketleri için tasarlanmamıştır.
