# Model Raporu — Eski uygulamadaki sorunlar ve çözümleri

Tüm sayılar betik çıktılarından alınmıştır ve yeniden üretilebilir: `train.py` (`models/model_card.json`),
`case_studies.py`, `control_group.py`, `rationality_check.py`, `overfit_check.py`, `recent_test.py`
(`reports/*.json`).

## Özet

Aynı zaman-dışı test seti: **2015–2018 mali yılları, 12.282 şirket-yılı, 119 iflas** (model bu yılları
hiç görmedi). Hedef: bir yıl içinde iflas.

| | Eski yaklaşım | Yeni model (dengeli eşik) |
|---|---:|---:|
| Doğruluk (accuracy) | %50,5 | **%96,5** |
| Kesinlik (alarmların isabeti) | %1,8 | **%14,8** |
| Duyarlılık (yakalanan iflas) | %94,1 | %54,6 (temkinli eşikte %73,1) |
| F1 | 0,036 | **0,233** |
| ROC-AUC | 0,870 | **0,926** (%95 GA: 0,904–0,947) |
| PR-AUC | 0,123 | **0,182** (%95 GA: 0,133–0,259) |
| Brier (olasılık hatası) | 0,200 | **0,0089** |
| Alarm sayısı | 6.191 (şirketlerin yarısı) | **440** (%3,6) |

Eski model her iki şirketten birine "iflas edecek" diyordu; 6.191 alarmın yalnızca 112'si doğruydu.
Yeni model 14 kat daha az alarmla iflasların %55'ini, en riskli %10'luk dilimde ise **%81'ini** yakalıyor.

---

## 1. Tespit edilen sorunlar ve çözümleri

### Sorun 1 — Hedef değişken yanlış tanımlanmış (en büyük sorun)
**Kanıt:** Veri setinde `status_label` şirket bazında sabit: iflas eden 609 şirketin **tüm yılları**
(toplam 5.220 satır) "failed" olarak işaretli — iflastan 15 yıl önceki bilanço bile. Hiçbir şirkette
etiket yıllar arasında değişmiyor. Oysa finansal oranlar yalnızca iflastan önceki son 1–3 yılda bozuluyor:

| İflasa kalan yıl | Medyan ROA (iflas edenler) | Medyan Borç/Varlık | Medyan ROA (sağlamlar) |
|---|---:|---:|---:|
| son yıl | −%23,3 | %91,4 | −%1,2 |
| 2 yıl önce | −%11,1 | %76,7 | −%0,4 |
| 3 yıl önce | −%6,3 | %68,2 | %0,2 |
| 6+ yıl önce | ≈ −%2 | ≈ %57 | ≈ %2,5 |

Yani eski etiket, modele "hangi şirket bir gün batacak" sorusunu soruyor; 10 yıl önceki sağlıklı
bilançolar "failed" diye öğretilince model gürültü öğreniyor.

**Çözüm:** Analistin gerçekte sorduğu soru hedef yapıldı: *"Bu mali yıl sonundan itibaren h yıl içinde
iflas başvurusu olacak mı?"* (h = 1, 2, 3). Sonucu henüz bilinmeyen gözlemler (ör. 2017 bilançosu
için 3 yıllık sonuç) eğitimden çıkarıldı (sansür). Bu tek değişiklik PR-AUC'yi 0,113'ten 0,281'e çıkardı.

### Sorun 2 — Rastgele satır bölmesi → veri sızıntısı
**Kanıt:** `train_test_split(..., stratify=y)` aynı şirketin farklı yıllarını eğitime ve teste dağıtıyor:
test satırlarının **%98,4'ünün** şirketi eğitimde de var. Model şirketi "ezberleyebiliyor":
derin bir XGBoost rastgele bölmede PR-AUC 0,466 alırken şirket bazında ayrılmış bölmede 0,142'ye düşüyor.
Eski notebook'taki skorlar bu yüzden iyimser ve gerçek kullanıma genellenemez.

**Çözüm:** Kredi riskinde standart olan **zaman-dışı (out-of-time) doğrulama**: 2005–2014 arasında
5 dönemlik kayan pencereli backtest (model seçimi) + hiç dokunulmamış 2015–2018 testi. Eğitim setleri
"temizlendi" (purged): eğitim anında sonucu henüz gerçekleşmemiş hiçbir gözlem kullanılmadı; batmış
ve sağlam şirketler için aynı kural (sonuç penceresinin tamamen gözlenmesi) uygulanır (bkz. 9. bölüm).

### Sorun 3 — Doğruluğun %53'e düşmesinin asıl nedeni: üç kez uygulanan dengesizlik düzeltmesi
**Kanıt:** Eski kodda aynı anda (1) `scale_pos_weight ≈ 14`, (2) `RandomizedSearchCV(scoring='recall')`
ve (3) karar eşiği 0,50 → 0,40 kullanılıyor. Üçü de modeli "riskli" demeye itiyor; `recall` ile
hiperparametre seçmek, herkese "iflas" diyen modeli ödüllendirir. Sonuç: 15.737 test satırından
**8.023'üne alarm**, kesinlik %10,9, doğruluk %53,5.

**Çözüm:** Ağırlıklandırma yok; model doğal (kalibre) olasılık üretir. Hiperparametre ve ağaç sayısı
log-loss ile seçilir. Karar eşiği ayrı bir iş kararıdır: backtest'te F1 (dengeli) ve F2 (iflası
kaçırmama öncelikli) optimumları hesaplanır; kullanıcı kenar çubuğundan kendi maliyet oranına göre
özel eşik de seçebilir (kalibre olasılıklarda optimum eşik ≈ 1 / (1 + k), k = kaçırılan iflasın
yanlış alarma göre maliyeti).

### Sorun 4 — SMOTETomek ve `sampling_strategy` konusu
**Bulgu:** İkili sınıflandırmada `SMOTETomek(sampling_strategy='all')`, `'minority'` ve `'auto'`
**birebir aynı** veriyi üretir (bu projede eğitim seti 52.036 / 378 → üçünde de 52.007 / 52.007).
SMOTE çoğunluk sınıfını hiçbir ayarda büyütmez; Tomek adımı ise sınır bölgesindeki çiftlerden
çoğunluk örneklerini *siler*. Dolayısıyla "çoğunluğun artması" `'all'` parametresinden kaynaklanamaz;
olası nedenler: yeniden örneklemenin train/test bölmesinden **önce** yapılması (sentetik örnekler
teste sızar ve test dağılımı bozulur) veya sınıf sayılarının yeniden örneklenmiş veriden okunması.

**Daha önemlisi, SMOTE bu problemde zarar veriyor** (aynı sızıntısız protokol, test 2015–2018):

| Yöntem | PR-AUC | ROC-AUC | Brier | Ortalama tahmin PD (gerçek ≈ %1) |
|---|---:|---:|---:|---:|
| **Ağırlıksız (seçilen)** | **0,287** | **0,934** | **0,0085** | %0,7 |
| scale_pos_weight = 137 | 0,256 | 0,919 | 0,0866 | %19,6 |
| SMOTE (minority) | 0,114 | 0,893 | 0,0746 | %17,5 |
| SMOTETomek ('all') | 0,117 | 0,891 | 0,0751 | %17,6 |
| SMOTETomek ('minority') | 0,117 | 0,891 | 0,0751 | %17,6 |

SMOTE, iki farklı şirketin oranları arasında doğrusal ara değerler üreterek gerçekte var olmayan
"sentetik şirketler" yaratır, olasılıkları ~20 kat şişirir ve sıralama gücünü de düşürür. Gradient
boosting dengesiz veride yeniden örneklemeye ihtiyaç duymaz; doğru çözüm kalibre olasılık + iş
odaklı eşiktir. Yeniden örnekleme kullanılacaksa mutlaka yalnızca eğitim katmanında (imblearn
`Pipeline` içinde) yapılmalı, test setine asla uygulanmamalıdır.

### Sorun 5 — Ham dolar tutarları
**Kanıt:** X1–X18 milyon dolar cinsinden; değerler 0 ile 1 milyon arasında değişiyor. Ham tutarlar
çoğunlukla şirketin *büyüklüğünü* ölçer (100 kat büyük şirket 100 kat büyük borç taşır) ve
enflasyonla kayar (1999'daki 1 $ ≠ 2026'daki 1 $).

**Çözüm:** Literatürdeki (Beaver 1966, Altman 1968, Ohlson 1980, Zmijewski 1984, Shumway 2001)
oran aileleriyle 41 ölçekten bağımsız gösterge: likidite, kaldıraç, kârlılık, nakit akışı vekili,
faaliyet etkinliği, piyasa göstergeleri, enflasyondan arındırılmış (2018 $) büyüklük, Altman Z /
Zmijewski skorları ve yıllık değişimler (ROA değişimi, satış büyümesi, piyasa değeri değişimi,
üst üste iki yıl zarar…). Ham tutarlardan oranlara geçiş tek başına PR-AUC'yi 0,223 → 0,281 artırdı.

### Sorun 6 — Tekrarlı ve türetilmiş sütunlar
**Kanıt:** 78.682 satırın tamamında X9 (Net satışlar) = X16 (Toplam hasılat); ayrıca
X4 = X12 + X3 (FAVÖK = FVÖK + amortisman), X13 = X16 − X2 (brüt kâr), X18 = X16 − X4
(faaliyet giderleri) özdeşlikleri ≈ %100 satırda geçerli. Eski formda kullanıcı bu 4 kalemi
birbiriyle çelişen değerlerle girebiliyordu.

**Çözüm:** Kullanıcıdan yalnızca 14 bağımsız kalem istenir; diğer 4'ü otomatik hesaplanır.

### Sorun 7 — Yanlış başarı ölçütü (accuracy)
Olay oranı %0,8–1 iken her şeye "hayatta kalır" diyen model %99 doğruluk alır. **Çözüm:** ROC-AUC,
PR-AUC, KS, Brier, en riskli %10'da yakalama oranı ve kalibrasyon raporlanır; doğruluk yalnızca
bağlam için gösterilir.

### Sorun 8 — Olasılıklar kalibre değil, çıktı yalnızca "iflas / hayatta"
Eski modelin Brier skoru 0,19–0,20 (olasılıklar anlamsız); uygulama yalnızca 0/1 gösteriyordu.
**Çözüm:** Kalibre PD (test: ortalama tahmin %0,82, gerçekleşen %0,97), 1-2-3 yıllık vade yapısı,
gösterge risk notu ve ABD şirketleri içindeki göreli konum. Risk notları gerçekleşen iflas
oranlarıyla tutarlı ve monoton:

| Not | Şirket-yılı | Gerçekleşen 1 yıllık iflas oranı | Ortalama tahmin |
|---|---:|---:|---:|
| AA | 1.337 | %0,00 | %0,08 |
| A | 3.813 | %0,05 | %0,16 |
| BBB | 2.641 | %0,15 | %0,36 |
| BB | 2.843 | %0,49 | %0,88 |
| B | 1.333 | %3,15 | %2,58 |
| CCC | 298 | %17,5 | %7,3 |
| CC-C | 17 | %29,4 | %18,5 |

### Sorun 9 — Gereksiz ölçekleme, PCA ve kırılgan model dosyaları
`StandardScaler` ağaç tabanlı modellerde etkisizdir (bölünmeler sıralamaya dayanır); PCA ise
notebook'ta da görüldüğü gibi bilgiyi kaybettirip skoru düşürdü. `joblib/pickle` dosyaları sürüme
bağlıdır (scaler sklearn 1.8.0 ile kaydedilmişti, `requirements.txt` sürüm sabitlemiyordu) ve
güvenilmeyen pickle açmak kod çalıştırma riskidir. **Çözüm:** Ölçekleyici yok; modeller XGBoost'un
sürümden bağımsız JSON formatında; bağımlılıklar sabitlendi.

### Sorun 10 — Uygulama (app.py) hataları
| Sorun | Çözüm |
|---|---|
| `scaler.pkl` adıyla yükleniyor, indirilen dosya `scaler (1).pkl` → `FileNotFoundError` | Ölçekleyici kaldırıldı; yollar `Path(__file__)` ile mutlak |
| Göreli yollar: uygulama başka klasörden başlatılınca çöker | Mutlak yollar |
| Model her etkileşimde yeniden yükleniyor | `st.cache_resource` / `st.cache_data` |
| Scaler özellik adlarıyla eğitilmiş, numpy dizisi veriliyor → sklearn uyarısı | DataFrame + adlandırılmış özellikler |
| Tüm girdiler varsayılan 0 → anlamsız tahmin, birim belirtilmemiş | Boş alanlar + "milyon USD" uyarısı + gerçek veriden örnekler |
| Girdi doğrulaması yok (ör. dönen varlık > toplam varlık) | `validation.py`: hata/uyarı kuralları, birim hatası tespiti |
| `use_container_width` Streamlit'te kullanımdan kaldırıldı | `width="stretch"` |
| Neden sorusuna cevap yok | SHAP katkıları + benchmark karşılaştırması + metin özeti |
| Yalnızca tek şirket, manuel giriş | Canlı SEC verisi, portföy/toplu analiz, stres testi |

---

## 2. Yeni metodoloji

**Veri:** 8.971 ABD halka açık şirketi, 78.682 şirket-yılı (1999–2018), 609 iflas.
Yıllık 1 yıllık iflas oranı ≈ %0,77.

**Model:** XGBoost (`binary:logistic`, derinlik 4, η = 0,03, ~200 ağaç). Üç ufuk tek modelde
"yığılmış" olarak eğitilir (ufuk bir özelliktir) ve ufka göre monoton kısıt sayesinde her zaman
PD(1 yıl) ≤ PD(2 yıl) ≤ PD(3 yıl) olur. Doğrulamada tek-ufuklu modellerle doğruluk farkı yoktur
(farklı tohumlarda ±0,01 PR-AUC), ancak tutarlı vade yapısı garanti edilir.

**Ekonomik monoton kısıtlar:** Örneğin kaldıraç (borç/varlık) artarken risk *düşemez*; ROA,
geçmiş yıl kârları, piyasa değeri/borç artarken risk *artamaz*. Bu, kredi risk modellerinden
beklenen savunulabilirliği sağlar ve doğrulamada performansı düşürmemiştir.

**Dört varyant** (uygulama veriye göre otomatik seçer): piyasa + muhasebe (+ yıllık değişim),
yalnız muhasebe (+ yıllık değişim) — halka açık olmayan şirketler için Altman Z'' ile.

**Doğrulama protokolü:**
1. 2005–2014: 5 dönemlik kayan pencereli backtest (her dönem yalnızca o güne kadar bilinenle eğitilir)
   → ağaç sayısı ve alarm eşikleri.
2. 2015–2018: dokunulmamış zaman-dışı test → raporlanan tüm sayılar.
3. Üretim modeli: tüm veriyle yeniden eğitim.

| Backtest dönemi | İflas | AUC | En riskli %10'da yakalama |
|---|---:|---:|---:|
| 2005–2006 | 91 | 0,851 | %55 |
| 2007–2008 (kriz) | 117 | 0,875 | %59 |
| 2009–2010 | 58 | 0,893 | %64 |
| 2011–2012 | 51 | 0,949 | %82 |
| 2013–2014 | 61 | 0,916 | %69 |

## 3. Klasik modellerle karşılaştırma (test 2015–2018, 1 yıl)

| Model | AUC | Alarm verilen şirket oranı | Yakalanan iflas | Alarmların isabeti |
|---|---:|---:|---:|---:|
| **Bu model (dengeli eşik)** | **0,926** | **%3,6** | %54,6 | **%14,8** |
| Bu model (temkinli eşik) | 0,926 | %7,5 | %73,1 | %9,4 |
| Altman Z < 1,81 | 0,794 | %41,0 | %88,2 | %2,1 |
| Zmijewski PD > %50 | 0,818 | %30,3 | %84,9 | %2,7 |

Klasik skorlar iflasların çoğunu "yakalar", ancak bunu şirketlerin üçte biri ile yarısına alarm
vererek yapar; alarmlarının %97–98'i yanlıştır.

## 4. Gerçek dünya testi: 2020–2024 iflasları

Model 1999–2018 verisiyle eğitildi. 2020–2024 arasında Chapter 11 başvurusu yapan 29 ABD şirketi için,
**başvurudan önce yayımlanmış son 10-K** SEC EDGAR'dan canlı çekilip skorlandı
(`case_studies.py`):

- Dengeli eşikte **20/29**, temkinli eşikte **25/29** alarm
- **27/29** şirket B veya daha kötü notta (ABD şirketlerinin en riskli ~%14'ü)
- Medyan 1 yıllık PD **%7,5** (ortalama şirketin ~9 katı), medyan göreli konum: en riskli %1,3

B'nin altında kalan 2 vaka öğreticidir: Lordstown Motors (FY2022, PD %0,95, BB) gelir üretmeyen bir
girişimdi (eğitim verisinde benzeri az; 10. bölümdeki 2025–2026 testi aynı zayıflığı gösteriyor) ve
Hertz (FY2019, PD %1,2, BB): iflası COVID-19'un yarattığı ani bir şoktu ve 2019 tablolarından
öngörülmesi beklenemez. Alarm eşiğinin altında kalıp B notu alan 7 vaka (ör. Bed Bath & Beyond FY2021
%3,2, Spirit Airlines FY2023 %1,9) "yüksek risk" bandında işaretlendi. Not: bu liste bilinen
iflaslardan oluşur (seçim yanlılığı); tarafsız seçilmiş 2025–2026 iflasları 10. bölümde, iflas etmeyen
rastgele şirketlerdeki yanlış alarm oranı 8. bölümdedir. Büyük ve sağlam şirketlerden Apple, Microsoft,
Coca-Cola, Walmart, J&J, P&G, Costco ve Home Depot'nun güncel PD'leri AA/A aralığındadır.

## 5. Canlı veri: SEC EDGAR entegrasyonu

- Kaynak: SEC XBRL *Company Facts* API (ücretsiz, anahtarsız), 10-K yıllık raporları.
- Her kalem için öncelikli XBRL etiket listeleri ve muhasebe yedekleri (ör. toplam yükümlülük
  raporlanmamışsa *Yükümlülük+Özkaynak − Özkaynak*; FVÖK yoksa *vergi öncesi kâr + faiz gideri*).
  ASC 606 (2018) sonrası değişen hasılat etiketleri desteklenir. Kullanılan etiketler uygulamada gösterilir.
- Piyasa değeri = mali yıl sonu kapanış fiyatı × hisse sayısı. Yahoo fiyatları sonraki bölünmelere
  göre düzeltildiğinden, hisse sayısının tarihine göre bölünme düzeltmesi yapılır
  (ör. Walmart'ın Şubat 2024'teki 3:1 bölünmesi, düzeltme olmadan piyasa değerini 3 kat gösteriyordu).
  Fiyat yoksa SEC "public float" kullanılır; 1.000 kat ölçek hatasıyla etiketlenmiş değerler
  (Party City 2020–2022 dosyalarında görüldü) otomatik düzeltilir. Public float, tarih etiketine göre
  değil o mali yılın 10-K kapak sayfasından okunur (Hertz FY2019 dosyası tarihi bir yıl eksik etiketlemişti).
  Public float iştirak/yönetici paylarını içermediğinden piyasa değerini olduğundan düşük gösterebilir;
  bu, PD'yi temkinli (yüksek) yönde etkiler.
- Mali yıl, Compustat geleneğine göre etiketlenir (Ocak–Mayıs biten yıl önceki yıla sayılır).
- Mali yıllar tüm net kâr etiketlerinin birleşiminden belirlenir. Ford, FY2025 raporunda `NetIncomeLoss`
  yerine yalnızca `ProfitLoss` kullandığı için en güncel yılı önceden görünmüyordu; düzeltildi.
- Uzun vadeli borç standart etiketle raporlanmamışsa (Ford 2021'den beri şirkete özel etiket kullanıyor;
  companyfacts API bunları içermez) ve şirket o yıl önemli tutarda borç ihraç etmiş/geri ödemişse borç,
  *uzun vadeli yükümlülükler − borç dışı kalemler* olarak tahmin edilir (üst sınır) ve kullanıcıya not
  düşülür. Önceden 0 varsayılıyordu: Ford'un ~95 mlr $ borcu yok sayılıyor ve FY2025 için 3 yıllık PD
  %3,5 çıkıyordu; borç tahminiyle %4,6 (BB, 1 yıllık %1,36). Borç hareketi olmayan şirketler borçsuz kabul edilir.
  29 iflas vakasının sonuçları bu değişiklikten etkilenmedi.
- SEC *submissions* API'si ile sektör kodu (SIC) ve **8-K Madde 1.03 (iflas/kayyum)** bildirimleri okunur.
  Finans sektörü (SIC 6000–6799) şirketlerinde ve iflas bildirimi olan şirketlerde uygulama uyarı verir
  (doğrulama: Hertz 2020-05-26, Bed Bath & Beyond 2023-04-24, Spirit Airlines 2024-11-18 ve 2025-08-29;
  Apple ve Ford'da bildirim yok; JPMorgan SIC 6021 olarak finans sektöründe işaretlenir).

## 6. Manuel giriş: sıfırdan girilen bilanço doğru skorlanıyor mu?

- **Aynı yol, aynı sonuç:** Manuel giriş, SEC'ten çekilen veriyle aynı özellik hesaplamasını ve modeli
  kullanır. Apple, Ford, Kohl's, American Airlines ve Peloton'un SEC verileri forma elle girildiğinde PD
  birebir aynı çıktı (fark 0). Formdaki 9 önceki yıl kalemi, tüm trend göstergelerini hesaplamaya yeter
  (birim testi ile güvence altında).
- **Birim ve para birimi:** Tutarlar milyon, bin veya tam tutar; USD, TRY, EUR, GBP, JPY, CHF veya CAD
  olarak girilebilir. Her mali yıl kendi yıl sonu kuruyla (Yahoo Finance, otomatik; elle de girilebilir)
  USD'ye çevrilir. Aynı yılın tüm kalemleri aynı kurla çevrildiği için oranlar değişmez; kur yalnızca
  büyüklük ve büyüme göstergelerini etkiler. Örnek: sağlıklı örnek şirket USD olarak %0,048, aynı rakamlar
  TL kabul edildiğinde (2016 kuru 3,52, 2015 kuru 2,92) %0,059 PD aldı — şirket ~3,5 kat küçük
  görüldüğü için risk biraz arttı, not değişmedi (AA). Yüksek enflasyonlu ülkelerde (TMS 29) karşılaştırma
  yılı rakamları cari yıl birimine endekslendiği için, önceki yıl kuru alanına cari yıl kuru yazılması
  önerilir; bu, büyüme oranlarının kur farkından şişmesini önler.
- **Aralık dışı değer uyarısı:** Eğitim verisindeki şirket-yıllarının %99,8'inin bulunduğu aralığın
  (19 temel gösterge için %0,1–%99,9 yüzdelikleri, `model_card.json`) dışına çıkan değerler listelenir.
  Bu, en sık hata olan birim karışıklığını (ör. bin girilmesi gerekirken tam tutar) yakalar.
- **Sınıflandırılmamış bilanço:** Dönen varlık / kısa vadeli yükümlülük girilmezse analiz engellenmez;
  likidite göstergeleri olmadan skorlanır ve uyarı gösterilir.

## 7. Rasyonellik testi: tahmin finansal mantıkla aynı yönde mi?

`rationality_check.py`, test döneminden (2015–2018) rastgele 3.000 şirket-yılına tek bir finansal şok
uygular ve PD'nin yönünü ölçer. Değişimin sayılması için hem 0,05 puandan hem %5'ten büyük olması gerekir.
Büyük şok (varlıkların %25'i kadar; hasılatta %50 düşüş) sonuçları:

| Şok | Beklenen | Piyasa modeli: doğru / yanlış yön | Muhasebe modeli: doğru / yanlış yön |
|---|:---:|---:|---:|
| Faaliyet zararı (nakit çıkışı) | ↑ | %94,3 / %1,5 | %95,8 / %1,7 |
| Hasılat düşüşü (maliyet yapısı korunarak) | ↑ | %83,9 / %3,1 | %84,3 / %4,2 |
| Piyasa değeri düşüşü | ↑ | %79,2 / %0,1 | — |
| Borçla hisse geri alımı / temettü | ↑ | %72,4 / %0,8 | %74,0 / %0,8 |
| Tek seferlik zarar / değer düşüklüğü | ↑ | %41,3 / %1,3 | %76,5 / %0,03 |
| Uzun vadeli borcun kısa vadeye geçmesi | ↑ | %37,5 / %1,8 | %44,3 / %1,7 |
| Sermaye artırımı (nakit) | ↓ | %36,9 / %4,5 | %57,3 / %1,5 |

Yanlış yöndeki tahminler hem nadir hem küçüktür (yanlışların %90'ı çoğu şokta 1,3 puanın, her şokta 3 puanın altında). "Doğru"
olmayan geri kalan kısım, PD'nin anlamlı değişmediği durumlardır (ör. zaten çok sağlam bir şirkette
tek seferlik zarar). Borç alıp nakitte tutmanın (net borç sabit) yönü finansal olarak belirsizdir ve
puanlanmadı.

Test iki hata buldu ve ikisi de düzeltildi:
- **Stres testi hatası:** Hasılat düşüşü senaryosu satış maliyetinin tamamını değişken sayıyordu. Satış
  maliyeti hasılatı aşan zarardaki şirketlerde, hasılat düştükçe zarar *küçülüyor* ve PD düşüyordu
  (yanlış yön %7–10, en kötü 12 puan). Artık değişken maliyet oranı %100 ile sınırlı, aşan kısım sabit
  maliyet sayılır; zarardaki şirkete vergi kalkanı da yalnızca önceki kâr kadar verilir.
- **Model kısıtı denemesi:** Daha fazla göstergeye yön (monotonluk) kısıtı eklemek denendi; doğrulama
  (backtest 2005–2014) PR-AUC'si piyasa modelinde 0,116'dan 0,080'e, muhasebe modelinde 0,072'den 0,042'ye
  düştü. Karar yalnızca doğrulama sonucuyla verildi (test seti karara katılmadı); kısıt uygulanmadı.
  Kalan küçük sapmalar, gerçek verideki etkileşimlerden kaynaklanıyor.

## 8. Kontrol grubu: iflas etmeyen şirketlerde yanlış alarm oranı

4. bölümdeki vaka testi yalnızca iflas edenleri içerir; modelin herkese alarm verip vermediğini
göstermez. `control_group.py`, SEC'e rapor veren şirketlerden **rastgele 300 finans dışı şirketi**
(1.506 şirket-yılı, FY2019–2024) vakalarla aynı yöntemle skorlar. Bir raporun yayınından sonraki 12 ayda
8-K Madde 1.03 iflas bildirimi yoksa o şirket-yılındaki alarm *yanlış alarm* sayılır.

| | Bu model | Altman Z (< 1,81) | Zmijewski (> %50) |
|---|---:|---:|---:|
| Hayatta kalan şirketlere alarm oranı | **%6,7** (temkinli eşikte %12,4) | %51,3 | %35,6 |

- Medyan 1 yıllık PD %0,42. Yıllara göre alarm oranı %2,4 (2021) ile %8,9 (2020, COVID) arasında.
- Yanlış alarmların niteliği: en yüksek PD alan sağ kalanlar gerçekten sıkıntı yaşamış şirketlerdir:
  AMC (FY2020, %17,9; pandemide iflasın eşiğinden hisse satışlarıyla döndü), KLX Energy (FY2020),
  Hycroft Mining, USA Today/Gannett (FY2020), Senseonics, Solo Brands. Bunlar rastgele hatalar değil,
  "kurtulan hastalar"dır.
- Örneklemdeki 2 gerçek iflas: California Resources (FY2019, PD %4,7, alarm verildi) ve Garrett Motion
  (FY2019, PD %1,2, alarm yok). Garrett'in iflası Honeywell ile asbest tazminatı anlaşmazlığından doğdu:
  tablolarda görünmeyen dava kaynaklı bir şok.
- **Alarmın anlamı:** Vaka testindeki yakalama oranı (%69) ve bu yanlış alarm oranıyla, yılda şirketlerin
  %1'inin battığı bir evrende dengeli eşikteki bir alarmın gerçekten iflasla sonuçlanma olasılığı **≈%9**,
  yani taban oranın ~9 katıdır (%2 taban oranda ≈%17). Alarm bir "iflas kararı" değil, "yakından incele"
  sinyalidir; zaman-dışı testteki %14,8 kesinlik ile tutarlıdır.
- Yanlılık notu: örneklem bugün SEC listesinde olan şirketlerden çekildi (hayatta kalma yanlılığı) ve
  küçük şirket ağırlıklıdır; bu, alarm oranını test dönemindeki %3,6'nın üzerine çıkarır.

## 9. Veri sızıntısı ve aşırı öğrenme denetimi

Kod satır satır denetlendi ve ölçümle doğrulandı (`overfit_check.py`, `reports/overfit_check.json`).

**Kod denetimi**
- Özellikler yalnızca o yılın ve bir önceki yılın tablolarını kullanır; gelecek yıl verisi, şirket
  geneli ortalama veya etiketten türetilmiş hiçbir sütun yoktur (otomatik kontrol edildi). Enflasyon
  düzeltmesi o yılın TÜFE'siyle yapılır.
- Hiperparametre, ağaç sayısı, alarm eşikleri ve varyant seçimi yalnızca 2005–2014 backtest'iyle
  belirlenir; 2015–2018 testi hiçbir karara katılmaz. Önceki turda denenen ek yön kısıtları da
  yalnızca doğrulama sonucuyla reddedildi.
- Klasik skorlar (Altman, Zmijewski) literatürdeki sabit katsayılarla hesaplanır, veriye uydurulmaz.

**Bulunan ve düzeltilen sızıntı:** Etiketleme, son yıllardaki şirket-yıllarından *batmış olanları*
eğitime/teste alıyor, aynı yılların henüz sonucu bilinmeyen sağlam şirketlerini dışarıda bırakıyordu
(sonuca bağlı seçim). Etkilenen satırların tamamı pozitifti: testte 3 yıllık ufkun 256 iflasından
93'ü bu yolla gelmişti. Artık bir satır yalnızca sonuç penceresi (mali yıl + h) tamamen gözlenmişse
kullanılır. Etkisi:

| Test 2015–2018 (piyasa modeli) | Düzeltme öncesi | Sonrası |
|---|---:|---:|
| 1 yıllık AUC / PR-AUC | 0,926 / 0,194 | 0,926 / 0,182 |
| 3 yıllık AUC / PR-AUC | 0,871 / 0,312 | 0,855 / 0,203 |

Ana sonuç (1 yıllık) değişmedi, çünkü 1 yıllık pencereler zaten hep tamdı. 2–3 yıllık sonuçlar ise
olduğundan iyi görünüyordu; yeni değerler gerçekçi olanlardır. Üretim modelinde etkilenen satırlar
%0,1 idi (2–3 yıllık PD'yi hafifçe yukarı itiyordu).

**Ölçümle doğrulama** (eğitim ≤2014, test 2015–2018, 1 yıllık ufuk, piyasa modeli):

| Kontrol | Sonuç | Anlamı |
|---|---|---|
| Eğitim verisindeki başarı ↔ test | AUC 0,928 ↔ 0,926 | Fark yok: ezber yok |
| Etiketler karıştırılarak eğitim (20 deneme) | ortalama AUC 0,56, en yüksek 0,76 | Gerçek 0,926'ya hiçbiri yaklaşmadı |
| Etiket kullanmayan "olağandışılık" skoru | AUC 0,76 | Şans seviyesinin 0,5'in üstünde olmasının nedeni |
| Şirketlerin yarısıyla eğitim, diğer yarısında test | AUC 0,923 (tüm şirketlerle 0,922) | Şirket ezberi yok |
| Eğitimde görülen ↔ hiç görülmemiş şirketler | AUC 0,927 ↔ 0,924 | Yeni şirketlerde aynı başarı |
| Yalnızca 2010'a kadar veriyle eğitim | AUC 0,912 | Dönem ezberi yok, yavaş ve doğal bozulma |
| Yıllara göre test AUC'si | 0,886–0,943 | İstikrarlı |
| En güçlü tek gösterge (piyasa değeri / borç) | AUC 0,872 | "Fazla iyi" bir sızıntı sütunu yok |

Etiket karıştırma testinde şans seviyesi tam 0,5 değildir: gürültüye uydurulan ağaçlar olağandışı
görünen şirketlere uç skorlar verir; batmak üzere olan şirketler de olağandışı görünür. Hiç etiket
kullanmayan bir anomali modelinin tek başına 0,76 AUC alması bunu doğrular. Bu bir sızıntı değildir:
karıştırılmış etiketlerle modele hiçbir iflas bilgisi ulaşmaz.

## 10. En güncel test: 2025–2026 iflasları (model hiç görmedi)

`recent_test.py`, 1 Ocak 2025 – 15 Aralık 2026 arasında SEC'e verilen **tüm** 8-K Madde 1.03
(iflas / kayyum) bildirimlerini EDGAR tam metin aramasıyla toplar: 152 bildirim, 99 şirket. Liste elle
seçilmedi. Ortak bildirimlerde (ana şirket + bağlı şirket) olay bir kez sayıldı. Finans sektörü (8),
zaten iflas sürecinde olanlar (11) ve son 10-K'sı 18 aydan eski olanlar (6) çıkarıldı. Kalan
**74 şirketin iflastan önce yayımlanmış son 10-K'sı** uygulamadaki yöntemle skorlandı. Karşılaştırma
grubu: kontrol grubundan 2025'te raporu yayımlanan ve sonraki 12 ayda batmayan 266 şirket-yılı.

| | Tüm iflaslar (74) | Varlığı > 100 mn $ (41) | Raporu iflastan ≥6 ay önce (50) |
|---|---:|---:|---:|
| AUC (%95 GA) | **0,884** (0,84–0,92) | **0,939** (0,89–0,97) | 0,864 (0,82–0,91) |
| Altman Z'nin AUC'si | 0,754 | 0,651 | 0,762 |
| Alarm (dengeli / temkinli eşik) | %64 / %74 | **%83 / %90** | %58 / %68 |
| B veya daha kötü not | %85 | %95 | %82 |
| Medyan 1 yıllık PD | %5,2 | %8,8 | %4,7 |
| Batmayanlarda yanlış alarm (dengeli / temkinli) | %8,6 / %16,5 | aynı | aynı |

- Model 2018'e kadar veriyle eğitildi; 7–8 yıl sonraki iflaslarda AUC 0,88–0,94 ile 2015–2018
  testindeki başarısını (0,926) korudu. Bu, aşırı öğrenme olmadığının en güçlü kanıtıdır.
- Yakalananlar: EchoStar, Sunnova, QVC, Getty Images, Trinseo, Mercer, ModivCare, Fat Brands, Sonder,
  Cumulus Media, Leslie's, Children's Place, Sleep Number, WW International, iRobot, Luminar, Canoo ve
  diğerleri (tam liste `reports/recent_test.json` ve uygulamada).
- Kaçanlar ağırlıkla **gelir üretmeyen şirketler**: hasılatı 1 mn $'ın altındaki 14 iflasın (çoğu
  biyoteknoloji) yalnızca 3'üne alarm verildi. Hasılatı olan 60 şirkette alarm oranı %73, B veya daha
  kötü not %92'dir. Uygulama artık gelir üretmeyen şirketlerde bu zayıflık için uyarı gösterir.
- Varlığı 100 mn $'ın üzerinde olup alarm almayanlar: Wolfspeed (B, %2,8), 23andMe (B, %3,8),
  Benson Hill (B), Omega Therapeutics (B), Nikola (B, %1,5), Mondee (BB) ve Zynex (BBB). Yedisinden
  beşi "yüksek risk" (B) bandındaydı.
- Test sırasında bulunan ve düzeltilen veri hataları: standart hasılat etiketi olmayan şirketler
  (Nikola ve gelir üretmeyen biyoteknoloji şirketleri) uygulamada analiz edilemiyordu; hasılat artık
  brüt kâr + satış maliyetinden türetiliyor, hiç bilgi yoksa 0 alınıp not düşülüyor. Birikim (accretion)
  nedeniyle negatif görünen amortisman etiketleri atlanıyor. SEC bağlantı hatalarında otomatik yeniden
  deneme eklendi.

## 11. Sınırlamalar

- Eğitim verisi 2018'de bitiyor; 2020 sonrası faiz ortamı ve sektör yapısı farklı olabilir.
  2020–2024 ve 2025–2026 testleri bu açıdan güven veriyor, ancak model periyodik olarak yeni veriyle
  güncellenmeli.
- Finans sektörü (banka, sigorta) için uygun değildir. Gelir üretmeyen şirketlerde (biyoteknoloji,
  girişimler) zayıftır: 2025–2026'da bu tür 14 iflasın yalnızca 3'üne alarm verildi; bu şirketlerde
  nakit ömrüne ayrıca bakılmalıdır.
- Sınıflandırılmamış bilanço raporlayan şirketlerde (araç kiralama, GYO, bazı enerji şirketleri)
  dönen varlık / kısa vadeli yükümlülük yoktur. Eğitim verisinde bu kalemler hep dolu olduğundan model
  bu şirketleri likidite göstergeleri eksik hâlde skorlar; uygulama bunu uyarıyla belirtir.
- Ani dış şoklar (pandemi, dolandırıcılık, dava) bilançoya yansımadan önce yakalanamaz
  (Hertz 2020: COVID; Garrett Motion 2020: asbest davası).
- Alarmların çoğu yanlış alarmdır (≈%9 isabet, taban oranın 9 katı); model kredi kararının yerine değil,
  inceleme listesini önceliklendirmek için kullanılmalıdır.
- ABD dışı şirketlerde (manuel giriş, kur çevrimi) sonuç göstergedir: muhasebe standardı, ülke riski ve
  faiz ortamı eğitim verisinden farklıdır.
- Risk notları gösterge niteliğindedir; resmi kredi notu değildir. Model yatırım tavsiyesi vermez.
- Muhasebe verisinin XBRL'den otomatik eşlenmesi her şirkette kusursuz değildir; uygulamadaki
  veri tablosundan değerler kontrol edilip düzeltilebilir.
