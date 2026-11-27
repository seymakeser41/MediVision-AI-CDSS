"""
Yeni eğitim yöntemi (v2) ile rapor modeli eğitir. EN İYİ EPOCH OTOMATİK OLARAK best.pth'YE KAYDEDİLİR.

Kullanım:
    python train_rapor_modeli_v2.py --model r101_tr              # ham röntgen
    python train_rapor_modeli_v2.py --model yolo_r101_tr         # YOLO maskeli
    python train_rapor_modeli_v2.py --liste                      # eğitilebilir modelleri göster

Her epoch sonunda:
    - Doğrulama (val) setinde kayıp ölçülür (label smoothing'siz, token ortalaması).
    - Doğrulama kaybı iyileştiyse modeller/<id>/best.pth kaydedilir.
    - --sabir epoch boyunca iyileşme olmazsa eğitim kendiliğinden durur (erken durdurma).
    - modeller/<id>/egitim_bilgisi.json güncellenir (eğitim/doğrulama kayıp geçmişi, en iyi epoch).
    - Eğitim yarıda kesilirse aynı komut kaldığı epoch'tan devam eder (durum.pt).

v1'e (train_rapor_modeli.py) göre farklar:
    - Karışık hassasiyet (AMP, fp16): ~1.5-2x hız, daha az bellek -> batch 16
    - AdamW (weight decay 0.01), kodlayıcıya düşük / kod çözücüye yüksek öğrenme oranı
    - 1 epoch ısınma + kosinüs öğrenme oranı azaltımı
    - Label smoothing 0.1
    - Hafif veri çoğaltma: ±5° döndürme, %3 kaydırma, %5 ölçek, parlaklık/kontrast.
      YATAY ÇEVİRME YOK (raporlarda sağ/sol bilgisi var).
"""
import argparse
import json
import math
import time
from datetime import datetime

import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

import rapor_modelleri as rm
from veri_yukleyici import AkcigerRaporDataset

VAL_GORUNTU = {
    "maskeli": rm.VERI["maskeli"]["train"].parent / "val",
    "ham": rm.VERI["ham"]["test"].parent / "val",
}
VAL_RAPOR = rm.VERI["rapor"]["train"].parent / "val"

EGITIM_DONUSUMU = T.Compose([
    T.Resize((224, 224)),
    T.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
    T.ColorJitter(brightness=0.15, contrast=0.15),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def egitilebilir_kayitlar():
    return [k for k in rm.kayitlari_yukle() if k.get("tarif") == "v2"]


def kayip_hesapla(model, images, captions, criterion):
    out = model(images, captions[:, :-1])
    return criterion(out.reshape(-1, rm.VOCAB_SIZE).float(), captions[:, 1:].reshape(-1))


@torch.no_grad()
def dogrulama_kaybi(model, loader, device, amp):
    model.eval()
    criterion = nn.CrossEntropyLoss(ignore_index=rm.SOZLUK["<PAD>"], reduction="sum")
    toplam, token = 0.0, 0
    for images, captions in loader:
        images, captions = images.to(device, non_blocking=True), captions.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            toplam += kayip_hesapla(model, images, captions, criterion).item()
        token += (captions[:, 1:] != rm.SOZLUK["<PAD>"]).sum().item()
    return toplam / max(1, token)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model_kayitlari.json'daki v2 model id'si")
    ap.add_argument("--liste", action="store_true", help="eğitilebilir modelleri listele")
    ap.add_argument("--epochs", type=int, default=50, help="en fazla epoch (erken durdurma genelde daha önce bitirir)")
    ap.add_argument("--sabir", type=int, default=15, help="iyileşmesiz kaç epoch sonra durulsun")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr-kodlayici", type=float, default=5e-5)
    ap.add_argument("--lr-cozucu", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--amp-kapali", action="store_true", help="karışık hassasiyeti kapat")
    args = ap.parse_args()

    if args.liste or not args.model:
        print("Eğitilebilir v2 modelleri:")
        for k in egitilebilir_kayitlar():
            durum = "best.pth VAR" if (rm.BASE_DIR / k["agirlik"]).exists() else "eğitilmedi"
            print(f"  {k['id']:<22} {k['ad']:<48} [{durum}]")
        return

    kayit = rm.kayit_bul(args.model)
    if kayit.get("tarif") != "v2":
        raise SystemExit(f"'{args.model}' bir v2 modeli değil (bkz. --liste).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.amp_kapali
    girdi = kayit["egitim_girdisi"]
    cikti = rm.BASE_DIR / "modeller" / args.model
    cikti.mkdir(parents=True, exist_ok=True)
    durum_yolu, bilgi_yolu = cikti / "durum.pt", cikti / "egitim_bilgisi.json"
    if bilgi_yolu.exists() and json.loads(bilgi_yolu.read_text(encoding="utf-8")).get("bitis"):
        b = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
        print(f"'{args.model}' zaten tamamlanmış (en iyi epoch {b['en_iyi_epoch']}, best.pth mevcut). "
              f"Yeniden eğitmek için {cikti} klasörünü silin.")
        return

    egitim_ds = AkcigerRaporDataset(str(rm.VERI[girdi]["train"]), str(rm.VERI["rapor"]["train"]), transform=EGITIM_DONUSUMU)
    val_ds = AkcigerRaporDataset(str(VAL_GORUNTU[girdi]), str(VAL_RAPOR), transform=rm.transform)
    egitim_dl = DataLoader(egitim_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                           pin_memory=True, persistent_workers=args.workers > 0, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)

    model = rm.model_olustur(kayit["mimari"], onegitimli=True).to(device)
    kod_p = list(model.encoder.parameters())
    kod_id = {id(p) for p in kod_p}
    coz_p = [p for p in model.parameters() if id(p) not in kod_id]
    optimizer = torch.optim.AdamW([
        {"params": kod_p, "lr": args.lr_kodlayici},
        {"params": coz_p, "lr": args.lr_cozucu},
    ], weight_decay=args.weight_decay)
    adim_epoch = len(egitim_dl)
    toplam_adim, isinma = args.epochs * adim_epoch, adim_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / isinma if s < isinma else
                                                  0.5 * (1 + math.cos(math.pi * (s - isinma) / max(1, toplam_adim - isinma))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss(ignore_index=rm.SOZLUK["<PAD>"], label_smoothing=args.label_smoothing)

    bilgi = {"model_id": args.model, "ad": kayit["ad"], "mimari": kayit["mimari"], "tarif": "v2",
             "egitim_girdisi": girdi, "veri_klasoru": str(rm.VERI[girdi]["train"]),
             "ayarlar": {k: v for k, v in vars(args).items() if k not in ("model", "liste")},
             "parametre_sayisi_milyon": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
             "epoch_tamamlanan": 0, "toplam_epoch": args.epochs, "loss_gecmisi": [], "val_loss_gecmisi": [],
             "en_iyi_epoch": None, "en_iyi_val_loss": None, "erken_durdu": False,
             "baslangic": datetime.now().isoformat(timespec="seconds"), "bitis": None}
    baslangic_epoch, en_iyi, iyilesmesiz = 0, float("inf"), 0
    if durum_yolu.exists():
        d = torch.load(durum_yolu, map_location=device, weights_only=False)
        model.load_state_dict(d["model"])
        optimizer.load_state_dict(d["optimizer"])
        scheduler.load_state_dict(d["scheduler"])
        scaler.load_state_dict(d["scaler"])
        baslangic_epoch, en_iyi, iyilesmesiz = d["epoch"], d["en_iyi"], d["iyilesmesiz"]
        if bilgi_yolu.exists():
            bilgi = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
        print(f"--> Kayıtlı eğitim bulundu, {baslangic_epoch + 1}. epoch'tan devam ediliyor.")

    print(f"Model      : {kayit['ad']}  ({kayit['mimari']}, {bilgi['parametre_sayisi_milyon']}M parametre)")
    print(f"Girdi      : {girdi} | eğitim {len(egitim_ds)} / doğrulama {len(val_ds)} görüntü")
    print(f"Cihaz      : {device} | AMP: {amp} | batch {args.batch} | en fazla {args.epochs} epoch, sabır {args.sabir}")

    for epoch in range(baslangic_epoch, args.epochs):
        model.train()
        toplam, t0 = 0.0, time.time()
        loop = tqdm(egitim_dl, desc=f"Epoch [{epoch + 1}/{args.epochs}]")
        for images, captions in loop:
            images, captions = images.to(device, non_blocking=True), captions.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = kayip_hesapla(model, images, captions, criterion)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            toplam += loss.item()
            loop.set_postfix(loss=f"{loss.item():.3f}")

        egitim_kaybi = toplam / adim_epoch
        val = dogrulama_kaybi(model, val_dl, device, amp)
        iyilesti = val < en_iyi
        if iyilesti:
            en_iyi, iyilesmesiz = val, 0
            torch.save(model.state_dict(), cikti / "best.pth")
            bilgi["en_iyi_epoch"], bilgi["en_iyi_val_loss"] = epoch + 1, round(val, 4)
        else:
            iyilesmesiz += 1
        torch.save(model.state_dict(), cikti / "son.pth")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch + 1, "en_iyi": en_iyi, "iyilesmesiz": iyilesmesiz},
                   durum_yolu)

        bilgi["epoch_tamamlanan"] = epoch + 1
        bilgi["loss_gecmisi"].append(round(egitim_kaybi, 4))
        bilgi["val_loss_gecmisi"].append(round(val, 4))
        bitti = iyilesmesiz >= args.sabir or epoch + 1 == args.epochs
        if bitti:
            bilgi["erken_durdu"] = iyilesmesiz >= args.sabir
            bilgi["bitis"] = datetime.now().isoformat(timespec="seconds")
        bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")

        isaret = "  <-- en iyi, best.pth kaydedildi" if iyilesti else f"  (iyileşme yok {iyilesmesiz}/{args.sabir})"
        print(f"--> Epoch {epoch + 1}: eğitim kaybı {egitim_kaybi:.4f} | doğrulama kaybı {val:.4f} | "
              f"{(time.time() - t0) / 60:.1f} dk{isaret}", flush=True)
        if bitti:
            break

    if bilgi["erken_durdu"]:
        print(f"\nErken durdurma: {args.sabir} epoch boyunca doğrulama kaybı iyileşmedi.")
    print(f"Eğitim tamamlandı. En iyi epoch: {bilgi['en_iyi_epoch']} (doğrulama kaybı {bilgi['en_iyi_val_loss']})")
    print(f"Ağırlık: {cikti / 'best.pth'}")
    print(f"Test setinde ölçmek için: python degerlendir_rapor_modelleri.py --model {args.model}")
    if durum_yolu.exists() and bilgi.get("bitis"):
        durum_yolu.unlink()  # devam dosyası artık gerekmiyor (optimizer durumu büyük yer kaplar)


if __name__ == "__main__":
    main()
