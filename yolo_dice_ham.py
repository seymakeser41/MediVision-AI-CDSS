"""
YOLO11-seg akciğer modellerini HAM röntgen test setinde Dice / IoU ile değerlendirir.

Kullanım:
    python yolo_dice_ham.py                     # eski ve yeni modeli karşılaştırır
    python yolo_dice_ham.py --limit 300         # hızlı deneme (ilk 300 test görüntüsü)

Not: Eski model (yolo_lezyon_seg-2) akciğeri önceden ayrılmış görüntülerle eğitildiği için
burada ham röntgende değerlendirilir; uygulamada karşılaştığı gerçek durum budur.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
TEST_IMG = Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\images\test")
TEST_LBL = Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\labels\test")
MODELLER = {
    "eski (maskeli görüntülerle eğitilmiş)": BASE / "runs/segment/Medikal_Vision/yolo_lezyon_seg-2/weights/best.pt",
}
_yeni = sorted(BASE.glob("runs/segment/Medikal_Vision/yolo_akciger_seg_ham*/weights/best.pt"),
               key=lambda p: p.stat().st_mtime)
if _yeni:
    MODELLER["yeni (ham röntgenle eğitilmiş)"] = _yeni[-1]


def gt_maske(lbl_path: Path, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for satir in lbl_path.read_text().splitlines():
        xy = np.array(satir.split()[1:], float).reshape(-1, 2) * [w, h]
        cv2.fillPoly(m, [np.round(xy).astype(np.int32)], 1)
    return m


def tahmin_maske(model, img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    m = np.zeros((h, w), np.uint8)
    r = model(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), verbose=False)[0]
    if r.masks is not None:
        for poly in r.masks.xy:
            if len(poly) >= 3:
                cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m


def degerlendir(model_yolu: Path, dosyalar):
    model = YOLO(str(model_yolu))
    dice, iou, oran = [], [], []
    for img_path in dosyalar:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = gt_maske(TEST_LBL / f"{img_path.stem}.txt", h, w)
        pr = tahmin_maske(model, img)
        kesisim = np.logical_and(gt, pr).sum()
        toplam = gt.sum() + pr.sum()
        birlesim = np.logical_or(gt, pr).sum()
        dice.append(2 * kesisim / toplam if toplam else 1.0)
        iou.append(kesisim / birlesim if birlesim else 1.0)
        oran.append(pr.mean() * 100)
    return {
        "goruntu_sayisi": len(dosyalar),
        "dice_ort": round(float(np.mean(dice)) * 100, 2),
        "dice_medyan": round(float(np.median(dice)) * 100, 2),
        "iou_ort": round(float(np.mean(iou)) * 100, 2),
        "maske_orani_ort": round(float(np.mean(oran)), 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dosyalar = sorted(TEST_IMG.glob("*.jpg"))
    if args.limit:
        dosyalar = dosyalar[: args.limit]

    sonuc = {}
    for ad, yol in MODELLER.items():
        if not yol.exists():
            print(f"[atlandı] {ad}: {yol} bulunamadı")
            continue
        print(f"Değerlendiriliyor: {ad} ...", flush=True)
        sonuc[ad] = degerlendir(yol, dosyalar)
        print("  ", sonuc[ad], flush=True)

    cikti = BASE / "yolo_dice_ham_sonuclari.json"
    cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Sonuçlar kaydedildi: {cikti.name}")
