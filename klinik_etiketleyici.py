"""
Kural tabanlı radyoloji bulgu etiketleyicisi (CheXpert'in 14 gözlem sınıfına göre, basitleştirilmiş).

İki yerde kullanılır:
  1) Klinik etkinlik (CE) metrikleri: üretilen ve referans rapordan aynı etiketleyiciyle bulgular
     çıkarılır; kesinlik / duyarlılık / F1 hesaplanır (degerlendir_rapor_modelleri.py).
  2) Klinik triyaj (app.py): bulgular cümle düzeyinde, olumsuzluk dikkate alınarak çıkarılır.

Not: Bu, Stanford CheXpert etiketleyicisinin (NegBio tabanlı) yerine geçmez; aynı mantığı
(anahtar ifade + cümle içi olumsuzluk/belirsizlik) basitleştirilmiş biçimde uygular. Bu nedenle
hesaplanan CE değerleri "yaklaşık" olarak raporlanır.
"""
import re
from typing import Dict, List

# Gözlem -> anahtar ifadeler (küçük harf, kelime sınırıyla aranır)
GOZLEMLER: Dict[str, List[str]] = {
    "Enlarged Cardiomediastinum": [r"widened mediastinum", r"mediastinal widening", r"enlarged cardiomediastinal",
                                   r"cardiomediastinal (silhouette|contours?) (is |are )?(enlarged|widened)", r"mediastinum is widened"],
    "Cardiomegaly": [r"cardiomegaly", r"enlarged heart", r"heart (size )?is enlarged", r"enlarged cardiac silhouette",
                     r"cardiac silhouette is (mildly |moderately |severely |markedly )?enlarged", r"heart size is (mildly |moderately )?enlarged"],
    "Lung Opacity": [r"opacit(y|ies)", r"opacification", r"hazy", r"haziness", r"infiltrates?"],
    "Lung Lesion": [r"nodules?", r"mass(es)?", r"lesions?", r"neoplasm", r"tumou?r"],
    "Edema": [r"edema", r"vascular congestion", r"pulmonary congestion", r"interstitial (markings|prominence)", r"fluid overload"],
    "Consolidation": [r"consolidations?", r"consolidative"],
    "Pneumonia": [r"pneumonia", r"infectious process", r"infection"],
    "Atelectasis": [r"atelectasis", r"atelectatic", r"collapse"],
    "Pneumothorax": [r"pneumothora(x|ces)", r"\bptx\b"],
    "Pleural Effusion": [r"pleural effusions?", r"effusions?", r"pleural fluid", r"blunting of the (right |left |bilateral )?costophrenic"],
    "Pleural Other": [r"pleural thickening", r"pleural scarring", r"fibrothorax", r"pleural plaques?"],
    "Fracture": [r"fractures?", r"fractured"],
    "Support Devices": [r"tubes?", r"catheters?", r"\blines?\b", r"pacemaker", r"pacer", r"\bpicc\b", r"\bport\b", r"stents?",
                        r"sternotomy wires", r"\bwires?\b", r"\bclips?\b", r"\bdevices?\b", r"defibrillator", r"\bicd\b"],
}
GOZLEM_LISTESI = list(GOZLEMLER) + ["No Finding"]

# Türkçe adlar (triyaj ve arayüz için)
TURKCE = {
    "Enlarged Cardiomediastinum": "Kardiyomediastinal genişleme", "Cardiomegaly": "Kardiyomegali",
    "Lung Opacity": "Akciğer opasitesi", "Lung Lesion": "Akciğer lezyonu (nodül/kitle)", "Edema": "Ödem / vasküler konjesyon",
    "Consolidation": "Konsolidasyon", "Pneumonia": "Pnömoni", "Atelectasis": "Atelektazi", "Pneumothorax": "Pnömotoraks",
    "Pleural Effusion": "Plevral efüzyon", "Pleural Other": "Diğer plevral bulgu", "Fracture": "Kırık",
    "Support Devices": "Tıbbi cihaz / tüp / kateter", "No Finding": "Patolojik bulgu yok",
}

# Olumsuzluk: ifadeden ÖNCE gelen ipuçları (aynı cümlede, en fazla ~6 kelime uzakta)
_OLUMSUZ_ONCE = r"\b(no|not|without|free of|negative for|resolved|resolution of|no evidence of|no definite|absence of|clear of|rule out|ruled out|removed|removal of|interval removal of)\b"
# Olumsuzluk: ifadeden SONRA gelen ipuçları
_OLUMSUZ_SONRA = r"^\W*(\w+\s+){0,3}?(is|are|has|have)?\s*(not seen|not identified|not present|absent|resolved|removed|no longer (seen|present|visualized)|has resolved|have resolved)\b"
# Belirsizlik (CheXpert'teki gibi pozitif sayılır)
_BELIRSIZ = r"\b(may|might|possible|possibly|probable|probably|cannot be excluded|can not be excluded|could|suspicious for|concerning for|question of)\b"


def cumlelere_bol(metin: str) -> List[str]:
    """Noktalamalı metinde nokta ile; noktalamasız model çıktısında rapor_ceviri'nin kural tabanlı bölücüsüyle."""
    metin = (metin or "").lower()
    if re.search(r"[.!?]", metin):
        return [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", metin) if c.strip()]
    try:
        from rapor_ceviri import _cumlelere_bol
        return _cumlelere_bol(metin)
    except Exception:
        return [metin]


def _durum(cumle: str, desen: str):
    """Cümlede ifade varsa 1 (pozitif), 0 (olumsuz) veya None (yok)."""
    sonuc = None
    for m in re.finditer(rf"\b{desen}", cumle):
        once = cumle[max(0, m.start() - 60):m.start()]
        sonra = cumle[m.end():m.end() + 60]
        ipuclari = list(re.finditer(_OLUMSUZ_ONCE, once))
        olumsuz = False
        if ipuclari:
            # son olumsuzluk ipucu ile ifade arasında "but/however" gibi bir karşıtlık yoksa olumsuzlanmıştır
            ara = once[ipuclari[-1].end():]
            olumsuz = not re.search(r"\b(but|however|although|though)\b", ara)
        olumsuz = olumsuz or bool(re.search(_OLUMSUZ_SONRA, sonra))
        if not olumsuz:
            return 1
        sonuc = 0
    return sonuc


def etiketle(metin: str) -> Dict[str, int]:
    """Her gözlem için 1 (pozitif/belirsiz) veya 0 (olumsuz ya da hiç geçmiyor). 'No Finding' türetilir."""
    cumleler = cumlelere_bol(metin)
    etiket = {g: 0 for g in GOZLEM_LISTESI}
    for gozlem, desenler in GOZLEMLER.items():
        for c in cumleler:
            if any(_durum(c, d) == 1 for d in desenler):
                etiket[gozlem] = 1
                break
    patolojik = [g for g in GOZLEMLER if g != "Support Devices"]
    etiket["No Finding"] = int(not any(etiket[g] for g in patolojik))
    return etiket


def olumsuzlananlar(metin: str) -> List[str]:
    """Raporda açıkça olumsuzlanan (ör. 'no pneumothorax') gözlemler; triyajda 'yok' etiketi için."""
    cumleler = cumlelere_bol(metin)
    pozitif = etiketle(metin)
    sonuc = []
    for gozlem, desenler in GOZLEMLER.items():
        if pozitif[gozlem]:
            continue
        if any(_durum(c, d) == 0 for c in cumleler for d in desenler):
            sonuc.append(gozlem)
    return sonuc


_BOLUM_BASLIKLARI = r"(final report|examination|indication|history|clinical history|reason for exam(?:ination)?|technique|comparison|findings|impression|recommendations?|notification|wet read)"


def bulgu_bolumu(metin: str) -> str:
    """Raporun yalnızca FINDINGS + IMPRESSION kısmı. Endikasyon/öykü ('pnömoni açısından değerlendiriniz')
    bulgu değildir; klinik etiketleme ve triyaj bu kısımlardan yapılmamalıdır."""
    m = (metin or "").lower()
    parcalar = re.split(rf"\b{_BOLUM_BASLIKLARI}\b(\s*:)?", m)
    # re.split grupları da döndürür: [önce, başlık1, iki_nokta1, gövde1, başlık2, ...]
    bolumler, gecerli = {}, None
    for i in range(1, len(parcalar) - 2, 3):
        baslik, iki_nokta, govde = parcalar[i], parcalar[i + 1], parcalar[i + 2] or ""
        # FINDINGS/IMPRESSION başladıktan sonra "in comparison with", "history of" gibi metin içi kullanımlar
        # başlık sayılmaz (noktalamasız model çıktısında başlıklar iki nokta içermez); yalnızca "başlık:" biçimi bölüm açar.
        if gecerli in ("findings", "impression") and baslik not in ("findings", "impression") and not iki_nokta:
            bolumler[gecerli] += f" {baslik} {govde}"
            continue
        gecerli = baslik
        bolumler[baslik] = bolumler.get(baslik, "") + " " + govde
    bolumler = {k: v.strip() for k, v in bolumler.items()}
    secilen = " ".join(bolumler.get(b, "") for b in ("findings", "impression")).strip()
    if secilen:
        return secilen
    # Başlık yoksa: endikasyon/öykü/teknik/karşılaştırma dışındaki her şey
    return " ".join(v for k, v in bolumler.items() if k not in
                    ("examination", "indication", "history", "clinical history", "reason for exam", "reason for examination",
                     "technique", "comparison", "final report")).strip() or (parcalar[0] if len(parcalar) == 1 else "")


def ce_metrikleri(referanslar: List[str], tahminler: List[str]) -> Dict:
    """Klinik etkinlik: 14 gözlem üzerinden mikro/makro kesinlik, duyarlılık, F1 ve gözlem bazında F1.
    Her iki metin de önce bulgu_bolumu() ile FINDINGS + IMPRESSION kısmına indirgenir."""
    tp = {g: 0 for g in GOZLEM_LISTESI}; fp = dict(tp); fn = dict(tp); destek = dict(tp)
    for r, t in zip(referanslar, tahminler):
        er, et = etiketle(bulgu_bolumu(r)), etiketle(bulgu_bolumu(t))
        for g in GOZLEM_LISTESI:
            tp[g] += er[g] and et[g]
            fp[g] += (not er[g]) and et[g]
            fn[g] += er[g] and (not et[g])
            destek[g] += er[g]
    f1 = lambda p, r: 2 * p * r / (p + r) if p + r else 0.0
    gozlem = {}
    for g in GOZLEM_LISTESI:
        p = tp[g] / (tp[g] + fp[g]) if tp[g] + fp[g] else 0.0
        r = tp[g] / (tp[g] + fn[g]) if tp[g] + fn[g] else 0.0
        gozlem[g] = {"p": round(p * 100, 2), "r": round(r * 100, 2), "f1": round(f1(p, r) * 100, 2), "destek": destek[g]}
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    mp = TP / (TP + FP) if TP + FP else 0.0
    mr = TP / (TP + FN) if TP + FN else 0.0
    makro = [gozlem[g]["f1"] for g in GOZLEM_LISTESI if destek[g] > 0]
    return {"ce_kesinlik": round(mp * 100, 2), "ce_duyarlilik": round(mr * 100, 2), "ce_f1": round(f1(mp, mr) * 100, 2),
            "ce_makro_f1": round(sum(makro) / max(1, len(makro)), 2), "gozlem": gozlem}
