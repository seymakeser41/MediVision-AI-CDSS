"""
Rapor modellerinin her epoch ağırlığını DOĞRULAMA (val) setinde ölçer ve en iyi epoch'u
modeller/<id>/best.pth olarak kaydeder. Uygulama ve degerlendir_rapor_modelleri.py
best.pth varsa otomatik olarak onu kullanır.

Neden doğrulama seti?
    En iyi epoch test setine bakılarak seçilirse test verisi model seçiminde kullanılmış olur
    (veri sızıntısı). Seçim val'de yapılır, raporlanan sonuç test'te ölçülür.

Kullanım:
    python en_iyi_epoch_sec.py                          # tüm modeller, tüm epoch'lar (uzun sürer)
    python en_iyi_epoch_sec.py --model densenet_transformer
    python en_iyi_epoch_sec.py --bleu 300               # ek olarak 300 val görüntüsünde BLEU-4 (yavaş)
    python en_iyi_epoch_sec.py --olcut bleu4 --bleu 300 # seçimi BLEU-4'e göre yap

- Ölçüt (varsayılan): doğrulama loss'u (eğitimdeki kayıp fonksiyonunun aynısı, token ortalaması).
- Sonuçlar dogrulama_sonuclari.json'a yazılır; yarıda kesilirse aynı komut ölçülmüş epoch'ları atlar.
- Ardından test sonuçlarını yenileyin:  python degerlendir_rapor_modelleri.py
"""
import argparse
import json
import shutil
import time
from datetime import datetime

import torch
import torch.nn as nn
from nltk.translate.bleu_score import corpus_bleu
from torch.utils.data import DataLoader
from tqdm import tqdm

import rapor_modelleri as rm
from veri_yukleyici import AkcigerRaporDataset

VAL_GORUNTU = {
    "maskeli": rm.VERI["maskeli"]["train"].parent / "val",
    "ham": rm.VERI["ham"]["test"].parent / "val",
}
VAL_RAPOR = rm.VERI["rapor"]["train"].parent / "val"


def epoch_dosyalari(kayit):
    desen = kayit.get("epoch_deseni")
    if not desen:
        return {}
    dosyalar = {}
    for p in rm.BASE_DIR.glob(desen.replace("{n}", "*")):
        son = p.stem.rsplit("_", 1)[-1]
        if son.isdigit():
            dosyalar[int(son)] = p
    return dict(sorted(dosyalar.items()))


@torch.no_grad()
def dogrulama_loss(model, mimari, loader, device):
    """Eğitimdeki kayıpla aynı hesap; PAD hariç token başına ortalama."""
    criterion = nn.CrossEntropyLoss(ignore_index=rm.SOZLUK["<PAD>"], reduction="sum")
    toplam, token = 0.0, 0
    for images, captions in loader:
        images, captions = images.to(device), captions.to(device)
        if rm.cozucu_turu(mimari) == "transformer":
            out = model(images, captions[:, :-1])
            hedef = captions[:, 1:]
        else:
            out = model(images, captions)
            hedef = captions
        toplam += criterion(out.reshape(-1, rm.VOCAB_SIZE), hedef.reshape(-1)).item()
        token += (hedef != rm.SOZLUK["<PAD>"]).sum().item()
    return toplam / max(1, token)


@torch.no_grad()
def dogrulama_bleu4(model, mimari, ornekler, device):
    import cv2
    refs, hyps = [], []
    for img_yolu, ref in ornekler:
        img = cv2.imread(str(img_yolu))
        hyps.append(rm.rapor_uret(model, mimari, rm.goruntu_tensoru(img, device)))
        refs.append([ref])
    return corpus_bleu(refs, hyps, weights=(0.25, 0.25, 0.25, 0.25)) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="yalnızca bu model(ler)")
    ap.add_argument("--olcut", choices=["loss", "bleu4"], default="loss")
    ap.add_argument("--bleu", type=int, default=0, help="BLEU-4 için kullanılacak val görüntü sayısı (0 = hesaplama)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="deneme için val görüntü sayısını sınırla")
    ap.add_argument("--kuru", action="store_true", help="deneme: hiçbir dosya yazma")
    args = ap.parse_args()
    if args.olcut == "bleu4" and not args.bleu:
        raise SystemExit("--olcut bleu4 için --bleu N de verilmeli.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sonuc_yolu = rm.BASE_DIR / "dogrulama_sonuclari.json"
    tum = json.loads(sonuc_yolu.read_text(encoding="utf-8")) if sonuc_yolu.exists() else {}

    kayitlar = [k for k in rm.kayitlari_yukle()
                if k["tur"] == "rapor" and (not args.model or k["id"] in args.model)]
    for kayit in kayitlar:
        dosyalar = epoch_dosyalari(kayit)
        if not dosyalar:
            print(f"[atlandı] {kayit['ad']}: epoch dosyası yok")
            continue
        girdi = kayit["egitim_girdisi"]
        ds = AkcigerRaporDataset(str(VAL_GORUNTU[girdi]), str(VAL_RAPOR), transform=rm.transform)
        if args.limit:
            ds.images = sorted(ds.images)[: args.limit]
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

        ornekler = []
        if args.bleu:
            for ad in sorted(ds.images)[: args.bleu]:
                rapor = json.loads((VAL_RAPOR / ad.replace(".jpg", ".json")).read_text(encoding="utf-8"))
                ornekler.append((VAL_GORUNTU[girdi] / ad, rm.metni_tokenle(rapor.get("clinical_report", ""))))

        kayit_sonuc = tum.setdefault(kayit["id"], {"epochlar": {}})
        print(f"\n=== {kayit['ad']} | {len(dosyalar)} epoch | val: {len(ds)} görüntü ({girdi}) ===")
        for n, yol in tqdm(dosyalar.items(), desc=kayit["kisa_ad"]):
            onceki = kayit_sonuc["epochlar"].get(str(n), {})
            if "val_loss" in onceki and (not args.bleu or "val_bleu4" in onceki) and not args.limit:
                continue
            model = rm.model_olustur(kayit["mimari"], onegitimli=False).to(device)
            model.load_state_dict(torch.load(yol, map_location=device, weights_only=True))
            model.eval()
            t0 = time.time()
            satir = {"val_loss": round(dogrulama_loss(model, kayit["mimari"], loader, device), 4)}
            if args.bleu:
                satir["val_bleu4"] = round(dogrulama_bleu4(model, kayit["mimari"], ornekler, device), 2)
            satir["sure_sn"] = round(time.time() - t0, 1)
            kayit_sonuc["epochlar"][str(n)] = satir
            tqdm.write(f"  epoch {n:>2}: " + ", ".join(f"{k}={v}" for k, v in satir.items()))
            del model
            torch.cuda.empty_cache()
            if not (args.kuru or args.limit):
                sonuc_yolu.write_text(json.dumps(tum, ensure_ascii=False, indent=2), encoding="utf-8")

        # En iyi epoch
        epochlar = {int(e): v for e, v in kayit_sonuc["epochlar"].items() if int(e) in dosyalar}
        if args.olcut == "bleu4":
            adaylar = {e: v for e, v in epochlar.items() if "val_bleu4" in v}
            en_iyi = max(adaylar, key=lambda e: adaylar[e]["val_bleu4"])
        else:
            en_iyi = min(epochlar, key=lambda e: epochlar[e]["val_loss"])
        kayit_sonuc.update({
            "en_iyi_epoch": en_iyi, "toplam_epoch": max(dosyalar), "olcut": args.olcut,
            "en_iyi_deger": epochlar[en_iyi]["val_bleu4" if args.olcut == "bleu4" else "val_loss"],
            "val_goruntu": len(ds), "tarih": datetime.now().isoformat(timespec="seconds"),
        })
        print(f"--> En iyi epoch: {en_iyi} / {max(dosyalar)} ({args.olcut} = {kayit_sonuc['en_iyi_deger']})")

        if not args.kuru and not args.limit:
            hedef = rm.BASE_DIR / "modeller" / kayit["id"] / "best.pth"
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dosyalar[en_iyi], hedef)
            sonuc_yolu.write_text(json.dumps(tum, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    kaydedildi: {hedef.relative_to(rm.BASE_DIR)}")

    if args.kuru or args.limit:
        print("\n(deneme modu: best.pth yazılmadı)")
    else:
        print("\nBitti. Test sonuçlarını best.pth ile yenilemek için: python degerlendir_rapor_modelleri.py")


if __name__ == "__main__":
    main()
