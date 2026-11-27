"""
model_kayitlari.json'daki bir rapor modelini eğitir.

Kullanım:
    python train_rapor_modeli.py --model yolo_resnet_lstm
    python train_rapor_modeli.py --model densenet_transformer

- Girdi türü kayıttan gelir: "maskeli" -> akciğeri ayrılmış görüntüler, "ham" -> ham röntgenler.
- Hiperparametreler eski eğitimlerle aynıdır (train_vlm.py / train_vlm_v2.py):
    ResNet+LSTM: lr 3e-4 | DenseNet+Transformer: lr 1e-4 + gradyan kırpma | batch 4 | 20 epoch
- Her epoch sonunda modeller/<id>/epoch_N.pth ve son.pth kaydedilir.
- Eğitim yarıda kalırsa aynı komutla kaldığı epoch'tan devam eder.
"""
import argparse
import json
import shutil
import time
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import rapor_modelleri as rm
from veri_yukleyici import AkcigerRaporDataset

AYARLAR = {
    "resnet_lstm": {"lr": 3e-4, "clip": None},
    "densenet_transformer": {"lr": 1e-4, "clip": 1.0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model_kayitlari.json'daki id")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    kayit = rm.kayit_bul(args.model)
    if kayit.get("tur") != "rapor":
        raise SystemExit(f"'{args.model}' bir rapor modeli değil.")
    if not str(kayit.get("agirlik", "")).startswith("modeller/"):
        raise SystemExit(f"'{args.model}' mevcut (önceden eğitilmiş) bir model; bu betik yalnızca "
                         "modeller/ altına kaydedilen yeni modelleri eğitir.")

    mimari = kayit["mimari"]
    ayar = AYARLAR[mimari]
    goruntu_dir = rm.VERI[kayit["egitim_girdisi"]]["train"]
    rapor_dir = rm.VERI["rapor"]["train"]
    cikti = rm.BASE_DIR / "modeller" / args.model
    cikti.mkdir(parents=True, exist_ok=True)
    durum_yolu = cikti / "durum.pt"
    bilgi_yolu = cikti / "egitim_bilgisi.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Model      : {kayit['ad']} ({mimari})")
    print(f"Girdi      : {kayit['egitim_girdisi']} -> {goruntu_dir}")
    print(f"Cihaz      : {device}")

    dataset = AkcigerRaporDataset(str(goruntu_dir), str(rapor_dir), transform=rm.transform)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    print(f"Eğitim seti: {len(dataset)} görüntü")

    model = rm.model_olustur(mimari).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=rm.SOZLUK["<PAD>"])
    optimizer = torch.optim.Adam(model.parameters(), lr=ayar["lr"])

    bilgi = {"model_id": args.model, "mimari": mimari, "egitim_girdisi": kayit["egitim_girdisi"],
             "veri_klasoru": str(goruntu_dir), "toplam_epoch": args.epochs, "batch": args.batch,
             "lr": ayar["lr"], "epoch_tamamlanan": 0, "loss_gecmisi": [],
             "baslangic": datetime.now().isoformat(timespec="seconds"), "bitis": None}
    baslangic_epoch = 0  # kayıtlı durum (durum.pt) varsa aşağıda oradan okunur
    if durum_yolu.exists():
        durum = torch.load(durum_yolu, map_location=device, weights_only=False)
        model.load_state_dict(durum["model"])
        optimizer.load_state_dict(durum["optimizer"])
        baslangic_epoch = durum["epoch"]
        if bilgi_yolu.exists():
            bilgi = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
            bilgi["toplam_epoch"] = args.epochs
        print(f"--> Kayıtlı eğitim bulundu, {baslangic_epoch + 1}. epoch'tan devam ediliyor.")

    for epoch in range(baslangic_epoch, args.epochs):
        model.train()
        toplam, t0 = 0.0, time.time()
        loop = tqdm(loader, total=len(loader), desc=f"Epoch [{epoch + 1}/{args.epochs}]")
        for images, captions in loop:
            images, captions = images.to(device), captions.to(device)
            optimizer.zero_grad()
            if mimari == "densenet_transformer":
                outputs = model(images, captions[:, :-1])
                loss = criterion(outputs.contiguous().view(-1, rm.VOCAB_SIZE),
                                 captions[:, 1:].contiguous().view(-1))
            else:  # resnet_lstm: çıkış t, captions[t]'yi tahmin eder (train_vlm.py ile aynı)
                outputs = model(images, captions)
                loss = criterion(outputs.view(-1, rm.VOCAB_SIZE), captions.view(-1))
            loss.backward()
            if ayar["clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=ayar["clip"])
            optimizer.step()
            toplam += loss.item()
            loop.set_postfix(loss=loss.item())

        ort = toplam / len(loader)
        print(f"--> Epoch {epoch + 1} tamamlandı. Ortalama loss: {ort:.4f} ({(time.time() - t0) / 60:.1f} dk)")

        epoch_yolu = cikti / f"epoch_{epoch + 1}.pth"
        torch.save(model.state_dict(), epoch_yolu)
        shutil.copyfile(epoch_yolu, cikti / "son.pth")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch + 1}, durum_yolu)
        bilgi["epoch_tamamlanan"] = epoch + 1
        bilgi["loss_gecmisi"].append(round(ort, 4))
        if epoch + 1 == args.epochs:
            bilgi["bitis"] = datetime.now().isoformat(timespec="seconds")
        bilgi_yolu.write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nEğitim tamamlandı. Ağırlık: {cikti / 'son.pth'}")
    print(f"Şimdi ölçmek için: python degerlendir_rapor_modelleri.py --model {args.model}")


if __name__ == "__main__":
    main()
