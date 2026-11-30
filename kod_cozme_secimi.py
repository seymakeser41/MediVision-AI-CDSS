"""
Kod çözme (decoding) stratejisinin DOĞRULAMA kümesinde seçilmesi ve seçilen stratejinin test kümesinde ölçülmesi.
Eğitim yapmaz. Test kümesi seçimde kullanılmaz (veri sızıntısı olmaması için).

Kullanım:
    python kod_cozme_secimi.py --model swint_tr --n_val 500          # yalnız doğrulamada karşılaştır
    python kod_cozme_secimi.py --model swint_tr --n_val 500 --test   # + en iyi stratejiyi tüm test kümesinde ölç

Seçim ölçütü: doğrulamada BLEU-4, ROUGE-L, METEOR ve CE-F1'in ortalaması (her biri %).
Sonuçlar kod_cozme_sonuclari.json dosyasına yazılır.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer

import klinik_etiketleyici as ke
import rapor_modelleri as rm

STRATEJILER = [("açgözlü", 1, 0), ("açgözlü + 3-gram tekrar engelleme", 1, 3), ("ışın k=3", 3, 0),
               ("ışın k=3 + 3-gram tekrar engelleme", 3, 3), ("ışın k=5 + 3-gram tekrar engelleme", 5, 3)]
VAL = {"goruntu": Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\images\val"),
       "rapor": Path(r"C:\Users\Seyma\Desktop\doktor_raporlari\val")}


def olc(model, kayit, dosyalar, rapor_dir, device, beam, ngram, meteor):
    refs_tok, refs_ham, hyps, sure = [], [], [], []
    for yol in dosyalar:
        rj = rapor_dir / f"{yol.stem}.json"
        if not rj.exists():
            continue
        ham = json.loads(rj.read_text(encoding="utf-8")).get("clinical_report", "")
        t = rm.goruntu_tensoru(cv2.imread(str(yol)), device)
        t0 = time.time()
        with torch.no_grad():
            h = rm.rapor_uret(model, kayit["mimari"], t, beam=beam, tekrar_ngram=ngram)
        sure.append((time.time() - t0) * 1000)
        refs_tok.append(rm.metni_tokenle(ham)); refs_ham.append(ham); hyps.append(h)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    ce = ke.ce_metrikleri(refs_ham, [" ".join(h) for h in hyps])
    r = {"goruntu_sayisi": len(hyps),
         "bleu1": round(corpus_bleu([[x] for x in refs_tok], hyps, weights=(1, 0, 0, 0)) * 100, 2),
         "bleu4": round(corpus_bleu([[x] for x in refs_tok], hyps) * 100, 2),
         "rougeL": round(float(np.mean([sc.score(" ".join(a), " ".join(b))["rougeL"].fmeasure for a, b in zip(refs_tok, hyps)])) * 100, 2),
         "meteor": round(float(np.mean([meteor([a], b) for a, b in zip(refs_tok, hyps)])) * 100, 2),
         "ce_f1": ce["ce_f1"], "ce_kesinlik": ce["ce_kesinlik"], "ce_duyarlilik": ce["ce_duyarlilik"],
         "benzersiz_rapor_orani": round(len({" ".join(h) for h in hyps}) / max(1, len(hyps)) * 100, 2),
         "ort_uzunluk": round(float(np.mean([len(h) for h in hyps])), 1), "ort_sure_ms": round(float(np.mean(sure)), 1)}
    r["secim_skoru"] = round((r["bleu4"] + r["rougeL"] + r["meteor"] + r["ce_f1"]) / 4, 3)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="swint_tr")
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dogrulamayi_kullan", action="store_true", help="kayıtlı doğrulama sonuçlarını kullan, yalnız testi ölç")
    args = ap.parse_args()
    from nltk.translate.meteor_score import meteor_score
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kayit = rm.kayit_bul(args.model)
    model = rm.model_yukle(kayit, device)
    tum = sorted(VAL["goruntu"].glob("*.jpg"))
    val = tum[:: max(1, len(tum) // args.n_val)][: args.n_val]
    onceki = rm.BASE_DIR / "kod_cozme_sonuclari.json"
    if args.dogrulamayi_kullan and onceki.exists():  # doğrulama sonuçları zaten varsa yeniden hesaplanmaz
        sonuc = json.loads(onceki.read_text(encoding="utf-8"))
        assert sonuc["model"] == args.model
    else:
        sonuc = {"model": args.model, "dogrulama": {}}
    for ad, beam, ngram in ([] if sonuc["dogrulama"] else STRATEJILER):
        sonuc["dogrulama"][ad] = r = olc(model, kayit, val, VAL["rapor"], device, beam, ngram, meteor_score)
        sonuc["dogrulama"][ad].update({"beam": beam, "tekrar_ngram": ngram})
        print(f"[doğrulama] {ad:38s} BLEU-4 {r['bleu4']:6.2f} ROUGE-L {r['rougeL']:6.2f} METEOR {r['meteor']:6.2f} "
              f"CE-F1 {r['ce_f1']:6.2f} skor {r['secim_skoru']:6.2f} ({r['ort_sure_ms']:.0f} ms)", flush=True)
    en_iyi = max(sonuc["dogrulama"], key=lambda a: sonuc["dogrulama"][a]["secim_skoru"])
    sonuc["secilen"] = en_iyi
    print("Doğrulamada seçilen strateji:", en_iyi)
    if args.test:
        test = sorted(rm.VERI["ham"]["test"].glob("*.jpg"))
        sonuc["test"] = {}
        for ad in dict.fromkeys(["açgözlü", en_iyi]):
            d = sonuc["dogrulama"][ad]
            sonuc["test"][ad] = r = olc(model, kayit, test, rm.VERI["rapor"]["test"], device, d["beam"], d["tekrar_ngram"], meteor_score)
            print(f"[test] {ad:38s} BLEU-4 {r['bleu4']:6.2f} ROUGE-L {r['rougeL']:6.2f} METEOR {r['meteor']:6.2f} CE-F1 {r['ce_f1']:6.2f}", flush=True)
    (rm.BASE_DIR / "kod_cozme_sonuclari.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
