"""
Açıklanabilirlik (XAI) çıktılarının nicel analizi.

Kullanım:
    python xai_analizi.py [--n 300] [--cikti xai_sonuclari]

Test kümesinden eşit aralıklı N görüntü alınır ve ön bölütlemesiz V2 Transformer modellerinin
kelime bazında çapraz dikkat haritaları (rapor_modelleri.rapor_uret_aciklamali) şu açılardan ölçülür:

 1) Anatomik tutarlılık: kelimenin dikkat kütlesinin YOLO akciğer maskesi içine düşen oranı.
    Eşit (rastgele) dağılmış dikkat, maskenin görüntüdeki alan oranı kadar pay alır; bu değer taban
    çizgisidir. "kaldırma" = maskedeki dikkat payı / maske alan oranı (> 1: kelime akciğere odaklanıyor).
    Kelimeler gruplanır: akciğer bulguları, kalp/mediasten, cihaz/tüp ve diğer (işlev) kelimeleri.
 2) Taraf tutarlılığı: "right" kelimesinde dikkatin hastanın sağına (PA görüntüde görüntünün soluna),
    "left" kelimesinde hastanın soluna düşen payı.
 3) Güven kalibrasyonu: kelime güveni (softmax olasılığı) aralıklarına göre o kelimenin referans
    raporda geçme oranı ve rapor düzeyinde ortalama güven ile ROUGE-L arasındaki Spearman korelasyonu.
 4) Dikkat ile Grad-CAM uyumu (yalnız önerilen model): bulgu kelimeleri için, kelimenin log-olasılığının
    kodlayıcı öznitelik haritasına göre gradyanından Grad-CAM haritası hesaplanır ve dikkat haritasıyla
    Spearman korelasyonu ölçülür.

Eğitim yapmaz; yalnızca çıkarım. Sonuçlar <cikti>/xai_analizi.json dosyasına ve şekillere yazılır.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from rouge_score import rouge_scorer
from scipy.stats import spearmanr

import rapor_modelleri as rm

MODELLER = ["swint_tr", "d121_tr", "d121chex_tr", "r101_tr", "vgg19_tr", "unet34_tr"]
ONERILEN = "swint_tr"
GRUPLAR = {
    "akciğer bulgusu": {"effusion", "effusions", "pneumothorax", "opacity", "opacities", "opacification", "consolidation",
                        "atelectasis", "edema", "pneumonia", "lung", "lungs", "pleural", "nodule", "nodules", "infiltrate",
                        "basilar", "bibasilar", "apical", "apex", "lobe", "base", "bases", "parenchymal", "airspace"},
    "kalp / mediasten": {"heart", "cardiac", "cardiomegaly", "mediastinal", "cardiomediastinal", "silhouette", "aortic",
                         "aorta", "hilar", "mediastinum", "contours", "contour"},
    "cihaz / tüp": {"tube", "catheter", "line", "pacemaker", "picc", "wires", "wire", "clips", "port", "leads", "device",
                    "sternotomy", "enteric", "endotracheal"},
}
ISLEV = {"the", "is", "are", "of", "and", "there", "in", "with", "a", "to", "no", "be", "as", "has", "at", "on", "or", "for"}


def grup_bul(kelime):
    for g, s in GRUPLAR.items():
        if kelime in s:
            return g
    return "işlev kelimesi" if kelime in ISLEV else None


def maske_izgara(maske: np.ndarray, n: int = 7) -> np.ndarray:
    """İkili akciğer maskesini modelin 7x7 ızgarasına (her hücredeki akciğer alan oranı) indirger.
    Model girdisi 224x224'e gerilerek verildiği için görüntü doğrudan 7x7'ye bölünür."""
    return cv2.resize((maske > 0).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA).reshape(-1)


def taraf_paylari(dikkat: np.ndarray, n: int = 7):
    """(hastanın sağı = görüntünün solu, hastanın solu = görüntünün sağı) dikkat payları; orta sütun ikiye bölünür."""
    h = dikkat.reshape(n, n)
    orta = n // 2
    sag_hasta = h[:, :orta].sum() + h[:, orta].sum() / 2
    return sag_hasta / h.sum(), 1 - sag_hasta / h.sum()


def gradcam_haritalari(model, tensor, kelime_idleri, hedefler):
    """Kodlayıcı omurgasının 7x7 öznitelik haritası üzerinde, hedef konumlardaki kelimelerin log-olasılığına göre Grad-CAM.
    kelime_idleri: üretilen kelimelerin sözlük kimlikleri (özel belirteçler hariç, sırayla)."""
    enc = model.encoder
    with torch.enable_grad():
        f = enc.govde(enc._girdiyi_donustur(tensor))
        f = f.flatten(1, 2) if enc.nhwc else f.flatten(2).permute(0, 2, 1)  # (1, 49, C)
        f = f.detach().requires_grad_(True)
        ozn = enc.norm(enc.linear(f))
        ids = torch.tensor([[rm.SOZLUK["<SOS>"]] + kelime_idleri], device=tensor.device)
        out = model.decoder(ozn, ids[:, :-1])  # t. çıktı, (t+1). kelimeyi (yani kelime_idleri[t]) tahmin eder
        logp = torch.log_softmax(out[0].float(), dim=-1)
        haritalar = {}
        for t in hedefler:
            g, = torch.autograd.grad(logp[t, kelime_idleri[t]], f, retain_graph=True)
            agirlik = g[0].mean(dim=0)  # kanal başına ortalama gradyan (Grad-CAM alfa)
            cam = torch.relu((f[0] * agirlik).sum(dim=-1)).detach().float().cpu().numpy()
            haritalar[t] = cam
    return haritalar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cikti", default="xai_sonuclari")
    ap.add_argument("--modeller", nargs="*", default=MODELLER, help="incelenecek model kimlikleri")
    args = ap.parse_args()
    cikti = Path(args.cikti); cikti.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from ultralytics import YOLO
    yolo = YOLO(rm.yolo_agirlik_yolu())
    modeller = {}
    for mid in args.modeller:
        k = rm.kayit_bul(mid)
        m = rm.model_yukle(k, device)
        if m is not None:
            modeller[mid] = (k, m)
    tum = sorted(rm.VERI["ham"]["test"].glob("*.jpg"))
    adim = max(1, len(tum) // args.n)
    dosyalar = tum[::adim][: args.n]
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    kayit = {mid: {"grup": {}, "taraf": {"right": [], "left": []}, "kalibrasyon": [], "rapor": []} for mid in modeller}
    gradcam_kor, gradcam_top5 = [], []
    gc_grup, kenar = {}, {"dikkat": [], "gradcam": []}  # Grad-CAM'in maske içi payı ve iki yöntemin kenar hücrelerdeki payı
    KENAR = np.array([1.0 if r in (0, 6) or c in (0, 6) else 0.0 for r in range(7) for c in range(7)])
    maske_oranlari = []
    ornekler = []
    for i, yol in enumerate(dosyalar, 1):
        img = cv2.imread(str(yol))
        ref_json = rm.VERI["rapor"]["test"] / f"{yol.stem}.json"
        ref = rm.metni_tokenle(json.loads(ref_json.read_text(encoding="utf-8")).get("clinical_report", "")) if ref_json.exists() else []
        ref_kume = set(ref)
        maske, _ = rm.akciger_maskesi(yolo, img)
        m49 = maske_izgara(maske)
        taban = float(m49.mean())
        maske_oranlari.append(taban)
        tensor = rm.goruntu_tensoru(img, device)
        for mid, (k, model) in modeller.items():
            a = rm.rapor_uret_aciklamali(model, k["mimari"], tensor)
            K = kayit[mid]
            for j, (w, g) in enumerate(zip(a["kelimeler"], a["guven"])):
                K["kalibrasyon"].append((g, int(w in ref_kume)))
                d = np.asarray(a["dikkat"][j]) if a["dikkat"] else None
                if d is None:
                    continue
                grp = grup_bul(w)
                if grp and taban > 0.05:
                    ic = float((d * m49).sum() / d.sum())
                    K["grup"].setdefault(grp, []).append((ic, taban))
                if w in ("right", "left"):
                    K["taraf"][w].append(taraf_paylari(d)[0 if w == "right" else 1])
            if ref and a["kelimeler"]:
                rl = scorer.score(" ".join(ref), " ".join(a["kelimeler"]))["rougeL"].fmeasure
                K["rapor"].append((float(np.mean(a["guven"])), rl))
            if mid == ONERILEN and a["dikkat"]:
                ids = [rm.SOZLUK[w] for w in a["kelimeler"]]
                hedef = [j for j, w in enumerate(a["kelimeler"]) if grup_bul(w) in GRUPLAR]
                if hedef:
                    cams = gradcam_haritalari(model, tensor, ids, hedef[:8])
                    for j, cam in cams.items():
                        d = np.asarray(a["dikkat"][j])
                        if cam.max() > 0:
                            gradcam_kor.append(spearmanr(d, cam).correlation)
                            grp = grup_bul(a["kelimeler"][j])
                            if grp and taban > 0.05:
                                gc_grup.setdefault(grp, []).append((float((cam * m49).sum() / cam.sum()), taban))
                            kenar["dikkat"].append(float((d * KENAR).sum() / d.sum()))
                            kenar["gradcam"].append(float((cam * KENAR).sum() / cam.sum()))
                            gradcam_top5.append(len(set(np.argsort(-d)[:5]) & set(np.argsort(-cam)[:5])) / 5)
                    kelimeler = set(a["kelimeler"])
                    if len(ornekler) < 12 and kelimeler & GRUPLAR["akciğer bulgusu"] - {"lung", "lungs"} and kelimeler & GRUPLAR["kalp / mediasten"]:
                        ornekler.append({"id": yol.stem, "kelimeler": a["kelimeler"], "guven": a["guven"], "dikkat": a["dikkat"],
                                         "gradcam": {str(j): cams[j].round(5).tolist() for j in cams}, "referans": " ".join(ref)})
        if i % 50 == 0:
            print(f"  {i}/{len(dosyalar)}", flush=True)

    sonuc = {"goruntu_sayisi": len(dosyalar), "ort_maske_orani_7x7": round(float(np.mean(maske_oranlari)) * 100, 2), "modeller": {}}
    for mid, K in kayit.items():
        r = {"ad": modeller[mid][0]["ad"]}
        r["grup"] = {g: {"maske_ici_dikkat": round(float(np.mean([x for x, _ in v])) * 100, 2),
                         "taban": round(float(np.mean([t for _, t in v])) * 100, 2),
                         "kaldirma": round(float(np.mean([x / t for x, t in v])), 3), "kelime_sayisi": len(v)}
                     for g, v in K["grup"].items()}
        r["taraf"] = {w: {"dogru_taraf_payi": round(float(np.mean(v)) * 100, 2) if v else None, "kelime_sayisi": len(v)}
                      for w, v in K["taraf"].items()}
        kal = np.array(K["kalibrasyon"])
        if len(kal):
            sinir = [0, .2, .4, .6, .8, 1.0001]
            r["kalibrasyon"] = [{"aralik": f"{a:.1f}–{min(b, 1):.1f}", "kelime_sayisi": int(((kal[:, 0] >= a) & (kal[:, 0] < b)).sum()),
                                 "referansta_gecme": round(float(kal[(kal[:, 0] >= a) & (kal[:, 0] < b), 1].mean()) * 100, 2)
                                 if ((kal[:, 0] >= a) & (kal[:, 0] < b)).any() else None}
                                for a, b in zip(sinir, sinir[1:])]
        if K["rapor"]:
            rp = np.array(K["rapor"])
            r["guven_rougeL_spearman"] = round(float(spearmanr(rp[:, 0], rp[:, 1]).correlation), 3)
        sonuc["modeller"][mid] = r
    if gradcam_kor:
        sonuc["gradcam"] = {"model": ONERILEN, "kelime_sayisi": len(gradcam_kor),
                            "spearman_ort": round(float(np.nanmean(gradcam_kor)), 3),
                            "spearman_medyan": round(float(np.nanmedian(gradcam_kor)), 3),
                            "top5_ortusme": round(float(np.mean(gradcam_top5)) * 100, 2),
                            "top5_rastgele_beklenti": round(5 / 49 * 100, 2),
                            "grup": {g: {"maske_ici": round(float(np.mean([x for x, _ in v])) * 100, 2),
                                         "taban": round(float(np.mean([t for _, t in v])) * 100, 2),
                                         "kaldirma": round(float(np.mean([x / t for x, t in v])), 3), "kelime_sayisi": len(v)}
                                     for g, v in gc_grup.items()},
                            "kenar_payi": {"dikkat": round(float(np.mean(kenar["dikkat"])) * 100, 2),
                                           "gradcam": round(float(np.mean(kenar["gradcam"])) * 100, 2),
                                           "esit_dagilim": round(24 / 49 * 100, 2)}}
    (cikti / "xai_analizi.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    (cikti / "xai_ornekler.json").write_text(json.dumps(ornekler, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
