"""
model_kayitlari.json'daki tüm modelleri test setinde ölçer ve model_sonuclari.json'a yazar.
Web sayfasındaki "Model Kıyaslama" paneli bu dosyadan beslenir.

Kullanım:
    python degerlendir_rapor_modelleri.py                  # ağırlığı olan tüm modeller, tüm test seti (2.354)
    python degerlendir_rapor_modelleri.py --model resnet_lstm
    python degerlendir_rapor_modelleri.py --limit 200      # hızlı deneme

Akış web uygulamasıyla aynıdır:
    ham test röntgeni -> (bölütlemeli modellerde) YOLO akciğer maskesi -> rapor modeli -> metrikler
Metrikler: BLEU-1..4 (corpus), ROUGE-1/2/L (F1 ort.), METEOR (wordnet kuruluysa),
           benzersiz rapor oranı, ortalama rapor uzunluğu, ortalama çıkarım süresi.
METEOR için bir kez: python -m nltk.downloader wordnet omw-1.4
"""
import argparse
import csv
import json
import time
from datetime import datetime

import cv2
import numpy as np
import torch
from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer

import rapor_modelleri as rm


def meteor_fonksiyonu():
    try:
        import nltk
        nltk.data.find("corpora/wordnet")
        from nltk.translate.meteor_score import meteor_score
        return meteor_score
    except LookupError:
        return None


def yuzde(x):
    return round(float(x) * 100, 2)


def yolo_sonuclari():
    """YOLO satırı: yolo_dice_ham.py çıktısı + eğitimin results.csv'sindeki en iyi epoch."""
    sonuc = {"tur": "bolutleme", "tarih": datetime.now().isoformat(timespec="seconds")}
    dice_dosyasi = rm.BASE_DIR / "yolo_dice_ham_sonuclari.json"
    if dice_dosyasi.exists():
        d = json.loads(dice_dosyasi.read_text(encoding="utf-8"))
        yeni = next((v for k, v in d.items() if k.startswith("yeni")), None)
        eski = next((v for k, v in d.items() if k.startswith("eski")), None)
        if yeni:
            sonuc.update({"dice": yeni["dice_ort"], "dice_medyan": yeni["dice_medyan"], "iou": yeni["iou_ort"],
                          "maske_orani": yeni["maske_orani_ort"], "goruntu_sayisi": yeni["goruntu_sayisi"]})
        if eski:
            sonuc["eski_model"] = {"dice": eski["dice_ort"], "iou": eski["iou_ort"], "maske_orani": eski["maske_orani_ort"]}
    agirlik = rm.yolo_agirlik_yolu()
    sonuc["agirlik"] = str(agirlik).replace(str(rm.BASE_DIR) + "\\", "")
    csv_yolu = rm.BASE_DIR / sonuc["agirlik"]
    csv_yolu = csv_yolu.parent.parent / "results.csv"
    if csv_yolu.exists():
        with open(csv_yolu, newline="") as f:
            satirlar = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        en_iyi = max(satirlar, key=lambda r: float(r["metrics/mAP50-95(M)"]))
        sonuc.update({
            "epoch": int(float(en_iyi["epoch"])), "epoch_toplam": len(satirlar),
            "precision": yuzde(en_iyi["metrics/precision(M)"]), "recall": yuzde(en_iyi["metrics/recall(M)"]),
            "map50": yuzde(en_iyi["metrics/mAP50(M)"]), "map50_95": yuzde(en_iyi["metrics/mAP50-95(M)"]),
        })
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="yalnızca bu model(ler) (tekrarlanabilir)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayitlar = [k for k in rm.kayitlari_yukle() if not args.model or k["id"] in args.model]
    sonuclar = rm.sonuclari_yukle()

    if any(k["tur"] == "bolutleme" for k in kayitlar):
        sonuclar["yolo_seg"] = yolo_sonuclari()
        print("[YOLO] bölütleme sonuçları eklendi:", {k: sonuclar["yolo_seg"].get(k) for k in ("dice", "iou", "map50")})

    modeller = []
    for k in kayitlar:
        if k["tur"] != "rapor":
            continue
        m = rm.model_yukle(k, device)
        if m is None:
            print(f"[atlandı] {k['ad']}: ağırlık yok ({k.get('agirlik')}) - önce eğitilmeli")
            continue
        modeller.append((k, m))
        print(f"[yüklendi] {k['ad']}")
    if not modeller:
        rm.SONUC_DOSYASI.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Değerlendirilecek rapor modeli yok.")
        return

    yolo = None
    if any(k.get("bolutleme") for k, _ in modeller):
        from ultralytics import YOLO
        yolo = YOLO(rm.yolo_agirlik_yolu())

    dosyalar = sorted(rm.VERI["ham"]["test"].glob("*.jpg"))
    if args.limit:
        dosyalar = dosyalar[: args.limit]

    referanslar, tahminler = [], {k["id"]: [] for k, _ in modeller}
    sureler = {k["id"]: [] for k, _ in modeller}
    yolo_sureleri = []
    for i, yol in enumerate(dosyalar, 1):
        rapor_yolu = rm.VERI["rapor"]["test"] / f"{yol.stem}.json"
        if not rapor_yolu.exists():
            continue
        referanslar.append(rm.metni_tokenle(json.loads(rapor_yolu.read_text(encoding="utf-8")).get("clinical_report", "")))
        img = cv2.imread(str(yol))
        ham_t = rm.goruntu_tensoru(img, device)
        maskeli_t = None
        if yolo is not None:
            t0 = time.time()
            maske, _ = rm.akciger_maskesi(yolo, img)
            yolo_sureleri.append((time.time() - t0) * 1000)
            maskeli_t = rm.goruntu_tensoru(cv2.bitwise_and(img, img, mask=maske), device)
        for k, m in modeller:
            t0 = time.time()
            tahminler[k["id"]].append(rm.rapor_uret(m, k["mimari"], maskeli_t if k.get("bolutleme") else ham_t))
            sureler[k["id"]].append((time.time() - t0) * 1000)
        if i % 200 == 0 or i == len(dosyalar):
            print(f"  {i}/{len(dosyalar)}", flush=True)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    meteor = meteor_fonksiyonu()
    if meteor is None:
        print("[bilgi] METEOR atlandı (wordnet yok). Kurmak için: python -m nltk.downloader wordnet omw-1.4")
    refs_bleu = [[r] for r in referanslar]

    for k, _ in modeller:
        hyp = tahminler[k["id"]]
        r = [scorer.score(" ".join(a), " ".join(b)) for a, b in zip(referanslar, hyp)]
        bilgi = rm.egitim_bilgisi(k)
        sonuc = {
            "tur": "rapor",
            "goruntu_sayisi": len(hyp),
            "bleu1": yuzde(corpus_bleu(refs_bleu, hyp, weights=(1, 0, 0, 0))),
            "bleu2": yuzde(corpus_bleu(refs_bleu, hyp, weights=(0.5, 0.5, 0, 0))),
            "bleu3": yuzde(corpus_bleu(refs_bleu, hyp, weights=(1 / 3, 1 / 3, 1 / 3, 0))),
            "bleu4": yuzde(corpus_bleu(refs_bleu, hyp, weights=(0.25, 0.25, 0.25, 0.25))),
            "rouge1": yuzde(np.mean([s["rouge1"].fmeasure for s in r])),
            "rouge2": yuzde(np.mean([s["rouge2"].fmeasure for s in r])),
            "rougeL": yuzde(np.mean([s["rougeL"].fmeasure for s in r])),
            "meteor": yuzde(np.mean([meteor([a], b) for a, b in zip(referanslar, hyp)])) if meteor else None,
            "benzersiz_rapor_orani": yuzde(len({" ".join(h) for h in hyp}) / max(1, len(hyp))),
            "ort_uzunluk": round(float(np.mean([len(h) for h in hyp])), 1),
            "ref_ort_uzunluk": round(float(np.mean([len(x) for x in referanslar])), 1),
            "ort_sure_ms": round(float(np.mean(sureler[k["id"]])), 1),
            "yolo_sure_ms": round(float(np.mean(yolo_sureleri)), 1) if k.get("bolutleme") and yolo_sureleri else None,
            "agirlik": k.get("agirlik"),
            "epoch": bilgi["epoch_tamamlanan"] if bilgi else None,
            "epoch_toplam": bilgi["toplam_epoch"] if bilgi else None,
            "tarih": datetime.now().isoformat(timespec="seconds"),
        }
        sonuclar[k["id"]] = sonuc
        print(f"\n{k['ad']}: " + ", ".join(f"{a}={sonuc[a]}" for a in
              ("bleu1", "bleu4", "rouge1", "rougeL", "meteor", "benzersiz_rapor_orani", "ort_uzunluk", "ort_sure_ms")))

    rm.SONUC_DOSYASI.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSonuçlar kaydedildi: {rm.SONUC_DOSYASI.name}")


if __name__ == "__main__":
    main()
