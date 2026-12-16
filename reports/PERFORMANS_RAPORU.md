# Performans ve Test Raporu

15 Aralık 2026. Tüm sayılar aşağıdaki komutlarla yeniden üretilebilir (bkz. son bölüm). Model ana metni
ve yöntem için `MODEL_RAPORU.md`'ye bakın.

## Özet

| Alan | Sonuç |
|---|---|
| Yazılım testleri | **63 / 63 geçti** (birim 21, arayüz 11, sağlamlık 31); kod kapsamı **%87**; statik analiz (pyflakes) temiz |
| Zaman-dışı test 2015–2018, 1 yıl (12.282 şirket-yılı, 119 iflas) | **AUC 0,927** (%95 GA 0,903–0,950) · PR-AUC 0,186 · Gini 0,853 · KS 0,723 |
| Erken uyarı (dengeli eşik) | İflasların **%56'sı** yakalanıyor, şirketlerin yalnız **%3,9'una** alarm; alarm isabeti %14,1 (taban oranın **14,6 katı**) |
| Erken uyarı (temkinli eşik) | İflasların **%75'i** yakalanıyor, alarm oranı %7,9 |
| En riskli %10 | İflasların **%80'i** bu dilimde |
| Klasik modellere üstünlük | Altman Z (AUC 0,794), Zmijewski (0,818), eski uygulama (0,870), lojistik regresyon (0,895): AUC farklarının hepsi istatistiksel olarak anlamlı (DeLong p < 0,01) |
| Hiç görülmemiş 2025–2026 iflasları (74 şirket) | AUC **0,884**; varlığı 100 mn $ üzerindekilerde AUC **0,939**, bu iflasların %83'üne alarm |
| Batmayan şirketlerde yanlış alarm (300 şirket) | **%6,7** (Altman Z: %51, Zmijewski: %36) |
| Tekrarlanabilirlik | Yeniden eğitilen 4 model, model kartındaki sonuçları birebir üretti; 5 farklı tohumda AUC standart sapması 0,0004 |
| Hız | Tek şirket 0,1 sn; 10.000 şirket 0,25 sn; canlı SEC analizi ilk seferde ~4,8 sn, tekrarında 0,6 sn |

**Bulunan zayıflıklar** (ayrıntı 12. bölümde): (1) Yüksek risk notlarında PD'nin mutlak seviyesi düşük
kalıyor (CCC: tahmin %7,4, gerçekleşen %17,3); sıralama başarısını etkilemiyor. (2) En küçük şirketlerde
(varlıkça alt %25) ayrım gücü belirgin biçimde düşük (AUC 0,75). (3) Gelir üretmeyen şirketlerde zayıf.
Bu turda bulunan ve **düzeltilen** hata: stres testinde yeni borcun faiz gideri hesaplanmıyordu.

---

## 1. Yazılım testleri

| Dosya | Test | Neyi doğrular |
|---|---:|---|
| `tests/test_core.py` | 21 | Özellik hesapları, etiketleme ve sızıntı kuralı, doğrulama kuralları, kur ve birim çevrimi, SEC XBRL ayrıştırma (hasılat ve borç tahmini dahil), senaryo muhasebesi |
| `tests/test_app.py` | 11 | Uygulama gerçek bir kullanıcı gibi çalıştırılır (Streamlit AppTest): 4 sekme açılıyor; manuel girişteki sonuç modelin doğrudan çıktısıyla aynı; boş form reddediliyor; TL ve bin birimiyle giriş; portföy dosyası yükleme (şablon, eğitim verisi formatı, bozuk dosya); canlı SEC: Apple, Bed Bath & Beyond, olmayan şirket |
| `tests/test_robustness.py` | 31 | 2.000 rastgele şirket; 10⁻⁶ ile 10⁷ arası uç büyüklükler; hasılatsız, yükümlülüksüz, özkaynağı negatif şirketler; her kalemin tek tek eksik bırakılması; tekrar, toplu ↔ tekil ve sıra tutarlılığı; tüm stres senaryoları |

Her tahminde kontrol edilenler: PD sonlu ve [0, 1] aralığında; **PD(1 yıl) ≤ PD(2 yıl) ≤ PD(3 yıl)**;
risk notu ve göreli konum geçerli. Eksik bırakılan her kalem ya açık bir hata mesajıyla reddediliyor
ya da sorunsuz skorlanıyor.

**Kod kapsamı** (`bankruptcy` paketi, tüm testlerle): features %96, labels %94, model %97, scenario %100,
sec_edgar %81, validation %91; **toplam %87**. SEC modülündeki kapsanmayan satırlar ağırlıkla ağ hatası
dallarıdır.

**Bu turda testlerle bulunup düzeltilenler**
- *Stres testinde faizsiz borç:* "Borç artışı" senaryosu yeni borcu nakit olarak ekliyor ama faizini
  hesaplamıyordu. Bu yüzden borçlanma çoğu şirkette riski neredeyse hiç değiştirmiyordu. Artık yeni
  borç yıllık %7 faiz gideri doğuruyor (vergi kalkanı kuralıyla net kârdan ve nakitten düşüyor), geri
  ödenen borç faiz tasarrufu sağlıyor. 3.000 gerçek şirkette %30 borç artışı artık PD'yi şirketlerin
  %68'inde yükseltiyor (ortalama PD %0,84 → %0,91; faizsiz hâlinde %65 ve %0,88). Birim testi eklendi.
- Kullanılmayan bir içe aktarma temizlendi (pyflakes).

## 2. Ayrım gücü (zaman-dışı test 2015–2018)

Model, 2014'e kadarki veriyle (sonuç penceresi tamamlanmış satırlar) eğitilip hiç görmediği 2015–2018
şirket-yıllarında ölçüldü. Her satır uygulamanın yaptığı gibi yönlendirildi: önceki yıl varsa trend
modeli (%95,1), yoksa statik model (%4,9).

| Ufuk | Şirket-yılı | İflas | AUC | PR-AUC | Gini | KS | En riskli %10'daki iflas payı |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 yıl | 12.282 | 119 | **0,927** | 0,186 | 0,853 | 0,723 | %80 |
| 2 yıl | 9.559 | 166 | 0,894 | 0,197 | 0,788 | 0,650 | %67 |
| 3 yıl | 6.545 | 163 | 0,857 | 0,204 | 0,713 | 0,555 | %58 |

1 yıllık ufukta tabakalı bootstrap ile (1.000 tekrar) %95 güven aralıkları: AUC 0,903–0,950;
PR-AUC 0,139–0,252; Brier 0,0087–0,0090.

PR-AUC'nin düşük görünmesi beklenen bir şeydir: taban oran yalnızca %0,97 olduğundan rastgele bir
modelin PR-AUC'si 0,01'dir. Modelin değeri bunun ~19 katıdır.

## 3. Sınıflandırma (alarm) performansı

Eşikler test verisine değil, 2005–2014 doğrulamasına göre seçildi.

**1 yıllık ufuk**

| | Dengeli eşik (F1) | Temkinli eşik (F2) | Eski uygulama (eşik 0,40) | "Herkes hayatta" |
|---|---:|---:|---:|---:|
| Doğru alarm (TP) | 67 | 89 | 112 | 0 |
| Yanlış alarm (FP) | 408 | 885 | 6.079 | 0 |
| Kaçırılan iflas (FN) | 52 | 30 | 7 | 119 |
| Doğru "sağlam" (TN) | 11.755 | 11.278 | 6.084 | 12.163 |
| Alarm oranı | %3,9 | %7,9 | %50,4 | %0 |
| Doğruluk (accuracy) | %96,3 | %92,6 | %50,4 | **%99,0** |
| Dengeli doğruluk | %76,5 | %83,8 | – | %50,0 |
| Duyarlılık (recall) | %56,3 | %74,8 | %94,1 | %0 |
| Özgüllük | %96,7 | %92,7 | %50,0 | %100 |
| Kesinlik (precision) | %14,1 | %9,1 | %1,8 | – |
| Negatif öngörü değeri | %99,6 | %99,7 | – | %99,0 |
| F1 / F2 | 0,226 / 0,352 | 0,163 / 0,307 | 0,035 / 0,084 | 0 / 0 |
| MCC / Cohen kappa | 0,269 / 0,213 | 0,245 / 0,148 | – | 0 / 0 |
| Lift (kesinlik ÷ taban oran) | 14,6× | 9,4× | 1,9× | – |

Doğruluk bu problemde yanıltıcıdır: hiçbir iflası yakalamayan "herkes hayatta" kuralı %99,0 doğruluk
alır. Eski uygulama ise iflasların çoğunu yakalıyor görünse de şirketlerin yarısına alarm veriyordu.
Doğru ölçütler duyarlılık, kesinlik, F1/F2, MCC, PR-AUC ve alarm oranıdır.

**2 ve 3 yıllık ufuk (dengeli eşik):** 2 yıl: duyarlılık %56, kesinlik %13,6, alarm oranı %7,2.
3 yıl: duyarlılık %57, kesinlik %14,8, alarm oranı %9,6.

## 4. Alarm bütçesine göre performans (1 yıl)

Bir banka veya yatırımcı belirli sayıda şirketi inceleyebilir. Model en riskli X% şirketi seçtiğinde:

| İncelenen pay | Yakalanan iflas | İsabet (kesinlik) | Lift |
|---|---:|---:|---:|
| En riskli %1 | %27 | %26,0 | 26,9× |
| En riskli %2 | %41 | %19,9 | 20,6× |
| En riskli %5 | %63 | %12,2 | 12,6× |
| En riskli %10 | %80 | %7,7 | 8,0× |
| En riskli %20 | %89 | %4,3 | 4,5× |


## 5. Kalibrasyon: tahmin edilen PD gerçekleşenle uyumlu mu?

| | 1 yıl | 2 yıl | 3 yıl |
|---|---:|---:|---:|
| Ortalama tahmin / gerçekleşen oran | %0,85 / %0,97 | %1,53 / %1,74 | %2,21 / %2,49 |
| Gözlenen ÷ beklenen (O/E) | 1,14 | 1,13 | 1,12 |
| Brier skoru / Brier beceri skoru | 0,0089 / 0,075 | 0,0155 / 0,090 | 0,0221 / 0,091 |
| Beklenen kalibrasyon hatası (ECE) | 0,0056 | 0,0059 | 0,0067 |
| Kalibrasyon eğimi (ideal 1) | 1,63 | 1,38 | 1,26 |
| Hosmer-Lemeshow p | < 0,001 | < 0,001 | 0,021 |

**Risk notlarına göre (1 yıl, test)**

| Not | Şirket-yılı | İflas | Gerçekleşen | Ortalama tahmin |
|---|---:|---:|---:|---:|
| AA | 1.295 | 0 | %0,00 | %0,08 |
| A | 3.697 | 2 | %0,05 | %0,17 |
| BBB | 2.622 | 4 | %0,15 | %0,36 |
| BB | 2.929 | 12 | %0,41 | %0,88 |
| B | 1.416 | 43 | %3,04 | %2,57 |
| CCC | 306 | 53 | %17,3 | %7,4 |
| CC-C | 17 | 5 | %29,4 | %18,5 |

**Yorum:** Notlar riski doğru sıralıyor: gerçekleşen iflas oranı AA'dan CC-C'ye kesintisiz artıyor ve
iflasların %85'i B veya daha kötü notta. Ancak PD'nin *mutlak* seviyesi uç noktalarda ılımlı kalıyor.
Düşük riskte olduğundan biraz yüksek, yüksek riskte olduğundan düşük (eğim > 1). CCC notlu bir şirketin
gerçek 1 yıllık iflas riski, tahmin edilen ~%7'nin yaklaşık 2 katıdır. Hosmer-Lemeshow testi bu farkı
istatistiksel olarak anlamlı buluyor.

**Düzeltme denendi, uygulanmadı:** 2005–2014 doğrulama tahminlerinden öğrenilen standart bir düzeltme
(Platt ölçeklemesi) test döneminde sonucu iyileştirmedi:
- 1 yılda Brier 0,0089'dan 0,0087'ye indi (çok küçük bir kazanç);
- 2 ve 3 yılda kalibrasyonu kötüleştirdi (ECE 0,0055 → 0,0100 ve 0,0070 → 0,0152);
- O/E oranını 1,18'den 0,65'e itti, yani model bu kez fazla tahmin yapmaya başladı.

Sebep, iflas oranlarının ekonomik döngüyle değişmesi: doğrulama dönemi 2008–2009 krizini içeriyor.
Test verisine göre düzeltme yapmak ise sızıntı olurdu. Bu nedenle model olduğu gibi bırakıldı.
**Pratik kural:** PD'yi sıralama ve not için kullanın; CCC ve altında mutlak PD'yi alt sınır olarak okuyun.

## 6. Karşılaştırma ve istatistiksel anlamlılık (1 yıl, aynı test seti)

| Model | AUC | PR-AUC | AUC farkı (%95 GA) | DeLong p | PR-AUC farkı, p |
|---|---:|---:|---:|---:|---:|
| **Bu uygulama** | **0,927** | **0,186** | – | – | – |
| Lojistik regresyon (aynı 41 oran) | 0,895 | 0,161 | +0,032 (0,013–0,051) | 0,001 | +0,025, p = 0,41 |
| Eski uygulama tarifi | 0,870 | 0,123 | +0,057 (0,030–0,084) | 3·10⁻⁵ | +0,063, p = 0,05 |
| Zmijewski (1984) | 0,818 | 0,032 | +0,108 (0,084–0,133) | 4·10⁻¹⁸ | +0,153, p ≤ 0,001 |
| Altman Z (1968) | 0,794 | 0,026 | +0,132 (0,104–0,160) | 3·10⁻²⁰ | +0,159, p ≤ 0,001 |
| Altman Z'' (1995) | 0,772 | 0,024 | +0,154 (0,126–0,183) | 2·10⁻²⁶ | +0,162, p ≤ 0,001 |

AUC farkları DeLong testiyle, PR-AUC farkları 1.000 tekrarlı eşleştirilmiş bootstrap ile sınandı.
Uygulama, AUC'de bütün alternatiflerden anlamlı biçimde iyi. Aynı oranlarla kurulan lojistik regresyon
güçlü bir rakip: PR-AUC farkı istatistiksel olarak anlamlı değil. Yani kazancın önemli bir kısmı
modelin kendisinden değil, iyi tasarlanmış finansal oranlardan ve sızıntısız kurulumdan geliyor.

## 7. Alt gruplar (1 yıl, dengeli eşik)

| Grup | Şirket-yılı | İflas | AUC | PR-AUC | Duyarlılık | Kesinlik | Alarm oranı |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 3.354 | 33 | 0,940 | 0,283 | %70 | %15,0 | %4,6 |
| 2016 | 3.191 | 29 | 0,887 | 0,142 | %55 | %14,6 | %3,5 |
| 2017 | 3.014 | 21 | 0,948 | 0,125 | %43 | %8,6 | %3,5 |
| 2018 | 2.723 | 36 | 0,934 | 0,245 | %53 | %17,8 | %3,9 |
| Varlıkça en küçük %25 | 3.071 | 27 | **0,750** | 0,027 | **%15** | %1,9 | %6,8 |
| 2. çeyrek | 3.070 | 36 | 0,951 | 0,265 | %72 | %18,3 | %4,6 |
| 3. çeyrek | 3.070 | 35 | 0,965 | 0,399 | %66 | %28,1 | %2,7 |
| En büyük %25 | 3.071 | 21 | **0,971** | 0,505 | %67 | %33,3 | %1,4 |
| Kâr eden | 6.735 | 10 | 0,879 | 0,134 | %20 | %13,3 | %0,2 |
| Zarar eden | 5.547 | 109 | 0,892 | 0,193 | %60 | %14,1 | %8,3 |
| Önceki yıl var (trend modeli) | 11.683 | 116 | 0,927 | 0,186 | %56 | %14,8 | %3,8 |
| Önceki yıl yok (statik model) | 599 | 3 | – | – | 2/3 | %5,7 | %5,8 |

- **En küçük şirketler belirgin bir zayıflık.** Varlıkça alt çeyrekte (toplam varlık 57 mn $'ın altında,
  medyan 13 mn $) AUC 0,75'e düşüyor ve dengeli eşikte iflasların yalnızca %15'i yakalanıyor. Bu grubun
  %77'si zarar ediyor, %25'inin hasılatı 1 mn $'ın altında: batan ve batmayan şirketler benzer
  "kırılgan" görünüyor. Büyüklük arttıkça model belirgin biçimde güçleniyor (en büyük çeyrekte zarar
  edenlerin payı %18). 2025–2026 testindeki "gelir üretmeyen şirket" zayıflığıyla tutarlı.
- Kâr eden şirketlerde iflas çok nadir (6.735 şirket-yılında 10). Model bu grupta yalnızca %0,2 alarm
  veriyor ve 2'sini yakalıyor.
- Önceki yılı olmayan grupta yalnızca 3 iflas var; ayrı bir AUC hesaplamak anlamlı değil.

## 8. Kararlılık ve tutarlılık

| Kontrol | Sonuç |
|---|---|
| Tekrarlanabilirlik | 4 modelin yeniden eğitimi, model kartındaki test AUC'lerini **birebir** üretti |
| Rastgele tohum (5 farklı seed, trend modeli) | AUC 0,9242 ± 0,0004; PR-AUC 0,180 ± 0,006 |
| Eğitim ↔ uygulama özellik tutarlılığı | Uygulamanın ham X1…X18'den hesapladığı 42 özellik, eğitimdekiyle 12.282 satırın **%100'ünde** aynı; PD farkı 0 |
| Ufuk tutarlılığı | 4 modelde de her şirket için PD(1) ≤ PD(2) ≤ PD(3) (**%100**) |
| Öğrenme eğrisi (eğitim şirketlerinin payı) | %10 → AUC 0,884 · %25 → 0,912 · %50 → 0,917 · %100 → 0,926: veri arttıkça iyileşiyor, ezber belirtisi yok |
| Ablasyon: klasik skorlar çıkarılınca | AUC 0,927, PR-AUC 0,200 (değişmedi) |
| Ablasyon: trend göstergeleri çıkarılınca | AUC 0,927, PR-AUC 0,213 |
| Ablasyon: piyasa değeri çıkarılınca | AUC 0,893, PR-AUC 0,146 (en önemli bilgi kaynağı) |

Ablasyon sonuçları test döneminde klasik skorlar ve trend göstergeleri olmadan da benzer başarı
gösteriyor. Ancak PR-AUC'nin tohumlar arası oynaklığı (±0,006) ve güven aralığı (0,14–0,25) göz önüne
alındığında bu farklar gürültü sınırında. Model seçimi kurala uygun olarak yalnızca 2005–2014
doğrulamasıyla yapıldı. Test sonucuna bakarak modeli değiştirmek sızıntı olurdu.

## 9. Gerçek dünya testleri

| Test | Örneklem | Başlıca sonuç |
|---|---|---|
| 2020–2024 bilinen iflaslar (`case_studies.py`) | 29 şirket, iflas öncesi son 10-K | Dengeli eşikte 20/29, temkinli eşikte 25/29 alarm; 27/29 B veya altı; medyan PD %7,5 (en riskli %1,3) |
| 2025–2026 tüm SEC iflas bildirimleri (`recent_test.py`) | 74 iflas + 266 kontrol | AUC 0,884 (0,84–0,92); alarm %64 / %74; büyük şirketlerde AUC 0,939, alarm %83 / %90; Altman Z AUC 0,754 |
| Kontrol grubu (`control_group.py`) | 300 rastgele şirket, 1.506 şirket-yılı (2019–2024) | Yanlış alarm %6,7 (temkinli %12,4); Altman Z %51,3, Zmijewski %35,6; medyan PD %0,42 |
| Rasyonellik (`rationality_check.py`) | 3.000 gerçek şirket-yılı, muhasebe tutarlı şoklar | Büyük faaliyet zararı → PD %94 artıyor (%1,5 ters); hasılat düşüşü %84 / %3; piyasa değeri düşüşü %79 / %0,1 |
| Sızıntı ve aşırı öğrenme (`overfit_check.py`) | Eğitim ≤2014, test 2015–2018 | Eğitim ↔ test AUC 0,928 ↔ 0,926; karıştırılmış etiketlerde en iyi 0,76; şirket ayrımıyla 0,923; yeni şirketlerde 0,924 |

## 10. Sağlamlık

- 2.000 rastgele şirket, önceki yıllı ve önceki yılsız. Mikro girişimden dev şirkete, hasılatsızdan
  özkaynağı negatife kadar uzanıyor. Hiçbir hata yok; PD'lerin hepsi geçerli ve ufukla artıyor.
- 10⁻⁶ ile 10⁷ kat ölçeklenmiş tablolar, sıfır yükümlülük, varlığın 3 katı zarar, sınıflandırılmamış
  bilanço, piyasa değeri yok: tümü sonlu ve geçerli sonuç veriyor.
- 14 giriş kaleminin her biri tek tek boş bırakıldı. Zorunlu dört kalem (varlık, yükümlülük, hasılat,
  net kâr) adıyla birlikte reddediliyor; diğerleri sorunsuz skorlanıyor.
- Aynı girdi her zaman aynı sonucu veriyor. Toplu ve tekil tahmin aynı (fark < 10⁻⁷). Satır sırası
  sonucu değiştirmiyor.
- Olumsuz senaryolar 3.000 gerçek şirkette (2015–2018) riski artırıyor; testler 1.500 şirketlik bir
  örneklemde çoğunluğun riskinin arttığını kontrol eder:

  | Senaryo | PD'si artan şirketler | Ortalama PD |
  |---|---:|---:|
  | Hafif resesyon | %95 | %0,84 → %1,11 |
  | Ağır resesyon | %98 | %0,84 → %1,72 |
  | Talep çöküşü | %98 | %0,84 → %1,94 |
  | Faizli %30 borç artışı | %68 | %0,84 → %0,91 |
  | Borcun %30'unu nakitle geri ödeme | %43 (azalan %29) | %0,84 → %0,87 |

  Borcu nakitle ödemek net borcu değiştirmez ama likiditeyi azaltır; model bunu nötr ile hafif
  olumsuz arasında görüyor (medyan değişim 0 bp). Ekonomik olarak da yönü belirsiz bir işlemdir.

## 11. Hız (bu bilgisayarda)

| İşlem | Süre |
|---|---:|
| Modellerin yüklenmesi | 0,08 sn |
| Tek şirket tahmini (medyan / %95) | 104 / 107 ms |
| SHAP açıklaması | 92 ms |
| 10.000 şirket toplu tahmin | 0,25 sn (≈39.600 şirket/sn) |
| SEC'ten veri indirme + ayrıştırma (AAPL / F / KO) | 0,83 / 0,92 / 1,32 sn |
| Uygulamanın ilk açılışı | 3,8 sn |
| Manuel analizin tam ekranı (grafikler, açıklama, stres testi) | 0,57 sn |
| Canlı SEC analizi, ilk / tekrar (MSFT, F) | 4,9 / 0,6 sn · 4,7 / 0,6 sn |

Tek şirket tahminindeki ~0,1 sn, pandas'ın sütun başına sabit maliyetinden gelir; satır sayısıyla
büyümez. Kullanıcı deneyimi için yeterlidir.

## 12. Zayıflıklar ve öneriler

1. **Yüksek risk notlarında PD seviyesi düşük kalıyor** (5. bölüm). Sıralama doğru, ama CCC ve altında
   mutlak PD'yi alt sınır kabul edin. Döngüye duyarlı bir kalibrasyon için daha güncel iflas verisi
   (2019 sonrası etiketli bir panel) gerekir.
2. **Mikro şirketler ve gelir üretmeyen şirketler**: AUC 0,75; uygulama gelir üretmeyen şirketlerde
   uyarı gösteriyor. Bu şirketlerde nakit ömrüne ve finansman takvimine bakılmalı.
3. **Ani dış şoklar** (pandemi, dava, ana müşteri kaybı) tablolara yansımadan yakalanamaz.
4. **Eğitim verisi 2018'de bitiyor.** 2025–2026 testi başarının korunduğunu gösteriyor, ama model yeni
   etiketli veriyle periyodik olarak güncellenmeli.

## Yeniden üretme

```
python -m pytest -q                 # 63 test (SEC testleri ağ yoksa atlanır)
python -m coverage run --source=bankruptcy -m pytest -q && python -m coverage report
python full_evaluation.py           # 2-8 ve 11. bölümler -> reports/full_evaluation.json (~1-2 dk)
python overfit_check.py             # sızıntı / aşırı öğrenme -> reports/overfit_check.json
python rationality_check.py         # şok testleri -> reports/rationality.json
python case_studies.py              # 2020-2024 vakaları -> reports/case_studies.json
python control_group.py             # yanlış alarm -> reports/control_group.json
python recent_test.py               # 2025-2026 iflasları -> reports/recent_test.json
```
