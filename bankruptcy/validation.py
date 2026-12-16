"""Sanity checks on user-entered financial statements (USD millions)."""
from __future__ import annotations

import math

from .features import complete_identities

ERROR, WARN = "error", "warning"


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def check_statement(values: dict) -> list[tuple[str, str]]:
    """Return a list of (level, message). Errors block scoring, warnings do not."""
    import pandas as pd

    v = complete_identities(pd.DataFrame([values])).iloc[0].to_dict()
    msgs: list[tuple[str, str]] = []
    g = lambda k: v.get(k)  # noqa: E731

    required = {"X10": "Toplam Varlıklar", "X17": "Toplam Yükümlülükler", "X16": "Toplam Hasılat",
                "X6": "Net Kâr"}
    for k, name in required.items():
        if _nan(g(k)):
            msgs.append((ERROR, f"{name} ({k}) boş bırakılamaz."))
    if msgs:
        return msgs
    # Unclassified balance sheets (car rental, REITs, utilities...) report no current
    # assets / liabilities. The model scores them with those ratios missing.
    unclassified = [name for k, name in [("X1", "dönen varlıklar"), ("X14", "kısa vadeli yükümlülükler")]
                    if _nan(g(k))]
    if unclassified:
        msgs.append((WARN, f"{' ve '.join(unclassified).capitalize()} yok (sınıflandırılmamış bilanço olabilir). "
                           "Cari oran, işletme sermayesi, Altman Z ve Zmijewski hesaplanamaz; model bu "
                           "göstergeler olmadan tahmin yapar, sonucu daha temkinli yorumlayın."))

    if g("X10") <= 0:
        msgs.append((ERROR, "Toplam varlıklar sıfırdan büyük olmalı."))
    for k, name in [("X1", "Dönen varlıklar"), ("X5", "Stoklar"), ("X7", "Ticari alacaklar"),
                    ("X14", "Kısa vadeli yükümlülükler"), ("X17", "Toplam yükümlülükler"),
                    ("X11", "Uzun vadeli borç"), ("X16", "Hasılat"), ("X3", "Amortisman"),
                    ("X8", "Piyasa değeri")]:
        if not _nan(g(k)) and g(k) < 0:
            msgs.append((ERROR, f"{name} negatif olamaz."))
    if any(m[0] == ERROR for m in msgs):
        return msgs

    if g("X1") > g("X10") * 1.001:
        msgs.append((ERROR, "Dönen varlıklar toplam varlıklardan büyük olamaz."))
    if g("X14") > g("X17") * 1.001:
        msgs.append((ERROR, "Kısa vadeli yükümlülükler toplam yükümlülüklerden büyük olamaz."))
    if not _nan(g("X11")) and g("X11") + g("X14") > g("X17") * 1.02:
        msgs.append((WARN, "Uzun vadeli borç + kısa vadeli yükümlülükler toplam yükümlülükleri aşıyor; "
                           "kalemleri kontrol edin."))
    if not _nan(g("X5")) and not _nan(g("X7")) and g("X5") + g("X7") > g("X1") * 1.001:
        msgs.append((WARN, "Stok + alacak toplamı dönen varlıkları aşıyor."))
    if not _nan(g("X2")) and g("X2") > g("X16") * 3 and g("X16") > 0:
        msgs.append((WARN, "Satışların maliyeti hasılatın 3 katından fazla; değerleri kontrol edin."))
    if g("X16") > 0 and abs(g("X6")) > 5 * g("X16") and abs(g("X6")) > 0.5 * g("X10"):
        msgs.append((WARN, "Net kâr/zarar hasılata göre olağan dışı büyük; tek seferlik kalemler olabilir."))
    if g("X10") > 5_000_000:
        msgs.append((WARN, "Toplam varlıklar 5 trilyon $'ı aşıyor; muhtemelen birim hatası. Tutar birimini "
                           "kontrol edin (milyon USD karşılığı: 1,2 milyar $ = 1200)."))
    if g("X10") < 1 and g("X16") < 1:
        msgs.append((WARN, "Toplam varlıklar ve hasılat 1 milyon $'ın altında; muhtemelen birim hatası. "
                           "Tutar birimini kontrol edin (milyon USD karşılığı: 250 bin $ = 0,25)."))
    if _nan(g("X8")) or g("X8") == 0:
        msgs.append((WARN, "Piyasa değeri girilmedi; model halka açık şirketlerle eğitildi, piyasa "
                           "değeri risk tahmininde önemli bir göstergedir."))
    return msgs
