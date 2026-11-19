"""
YOLO11-seg akciğer bölütleme veri setini HAM röntgenlerle yeniden oluşturur.

Eski veri setindeki (hazirlik.py) hata:
    Görüntüler 'p10-icerisinde-maskle-var' klasöründen, yani akciğeri ÖNCEDEN ayrılmış,
    arka planı siyaha boyanmış kopyalardan alınmıştı. Model bu yüzden "siyah zemin
    üzerindeki parlak bölgeyi" bulmayı öğrendi; ham röntgende ise neredeyse tüm
    görüntüyü maskeliyordu (%95+).

Bu betik:
    - Etiketleri (akciğer poligonları) ve train/val/test ayrımını AYNEN korur
      (rapor modelleriyle aynı test seti -> adil karşılaştırma).
    - Görüntüleri ham röntgen klasöründen (p10/images) alır ve uzun kenarı
      MAX_SIDE pikselle sınırlar (etiketler normalize olduğu için etkilenmez).
    - Otomatik üretilmiş etiketlerdeki çok küçük gürültü parçalarını
      (görüntü alanının %MIN_AREA_PCT'inden küçük poligonlar) atar.
"""
import os
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ESKI_DATASET = Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET")      # etiketler + ayrım buradan
HAM_RESIMLER = Path(r"C:\Users\Seyma\Desktop\p10\images")          # ham röntgenler
HEDEF = Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM")

MAX_SIDE = 1024
MIN_AREA_PCT = 0.5
JPEG_QUALITY = 95


def poligon_alani(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def isle(args):
    split, stem = args
    hedef_img = HEDEF / "images" / split / f"{stem}.jpg"
    hedef_lbl = HEDEF / "labels" / split / f"{stem}.txt"
    if hedef_img.exists() and hedef_lbl.exists():
        return "atlandi", 0

    # Etiket temizliği (koordinatlar 0-1 aralığında normalize, alan da görüntüye oranlı)
    satirlar, atilan = [], 0
    for satir in (ESKI_DATASET / "labels" / split / f"{stem}.txt").read_text().splitlines():
        parca = satir.split()
        if len(parca) < 7:
            atilan += 1
            continue
        xy = np.array(parca[1:], dtype=float).reshape(-1, 2)
        if poligon_alani(xy) * 100 < MIN_AREA_PCT:
            atilan += 1
            continue
        satirlar.append(satir)
    if not satirlar:
        return "etiketsiz", atilan

    img = cv2.imread(str(HAM_RESIMLER / f"{stem}.jpg"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "resim_yok", atilan
    h, w = img.shape
    olcek = MAX_SIDE / max(h, w)
    if olcek < 1:
        img = cv2.resize(img, (round(w * olcek), round(h * olcek)), interpolation=cv2.INTER_AREA)

    cv2.imwrite(str(hedef_img), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    hedef_lbl.write_text("\n".join(satirlar) + "\n")
    return "ok", atilan


def main():
    isler = []
    for split in ("train", "val", "test"):
        (HEDEF / "images" / split).mkdir(parents=True, exist_ok=True)
        (HEDEF / "labels" / split).mkdir(parents=True, exist_ok=True)
        isler += [(split, p.stem) for p in sorted((ESKI_DATASET / "labels" / split).glob("*.txt"))]

    print(f"Toplam {len(isler)} görüntü işlenecek -> {HEDEF}")
    sayac, toplam_atilan = {}, 0
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 2)) as ex:
        for i, (durum, atilan) in enumerate(ex.map(isle, isler, chunksize=64), 1):
            sayac[durum] = sayac.get(durum, 0) + 1
            toplam_atilan += atilan
            if i % 2000 == 0:
                print(f"  {i}/{len(isler)} ...", flush=True)

    (HEDEF / "data.yaml").write_text(
        f"path: {HEDEF.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n- Akciger\n", encoding="utf-8")
    print("Bitti:", sayac, f"| atılan gürültü poligonu: {toplam_atilan}")


if __name__ == "__main__":
    main()
