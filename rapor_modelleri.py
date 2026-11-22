"""
Rapor modelleri için ortak altyapı (web uygulaması, eğitim ve değerlendirme aynı kodu kullanır).

- model_kayitlari.json'daki kayıtları okur
- Mimariye göre modeli kurar / ağırlığını yükler
- Açgözlü (greedy) çözümleme ile rapor üretir
- YOLO ile akciğer maskesi çıkarır
"""
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
KAYIT_DOSYASI = BASE_DIR / "model_kayitlari.json"
SONUC_DOSYASI = BASE_DIR / "model_sonuclari.json"
SOZLUK_DOSYASI = BASE_DIR / "medikal_sozluk.json"

# Veri yolları (eğitim ve değerlendirme)
VERI = {
    "maskeli": {"train": Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET\images\train")},
    "ham": {
        "train": Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\images\train"),
        "test": Path(r"C:\Users\Seyma\Desktop\YOLO_DATASET_HAM\images\test"),
    },
    "rapor": {
        "train": Path(r"C:\Users\Seyma\Desktop\doktor_raporlari\train"),
        "test": Path(r"C:\Users\Seyma\Desktop\doktor_raporlari\test"),
    },
}

EMBED_SIZE = 256
HIDDEN_SIZE = 512
MAKS_LSTM_ADIM = 100
MAKS_TRANSFORMER_ADIM = 120

with open(SOZLUK_DOSYASI, "r", encoding="utf-8") as _f:
    SOZLUK: Dict[str, int] = json.load(_f)
SOZLUK_TERS = {int(v): k for k, v in SOZLUK.items()}
VOCAB_SIZE = len(SOZLUK)
_OZEL = {"<SOS>", "<EOS>", "<PAD>", "<UNK>"}

# Eğitimdekiyle aynı ön işleme
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ------------------------------------------------------------------ kayıtlar
def kayitlari_yukle() -> List[Dict[str, Any]]:
    with open(KAYIT_DOSYASI, "r", encoding="utf-8") as f:
        return sorted(json.load(f)["modeller"], key=lambda k: k.get("sira", 99))


def kayit_bul(model_id: str) -> Dict[str, Any]:
    for k in kayitlari_yukle():
        if k["id"] == model_id:
            return k
    raise KeyError(f"Model kaydı bulunamadı: {model_id}")


def agirlik_yolu(kayit: Dict[str, Any], epoch: Optional[int] = None) -> Optional[Path]:
    """Öncelik: doğrulamada seçilmiş modeller/<id>/best.pth (en_iyi_epoch_sec.py), yoksa kayıttaki ağırlık.
    epoch verilirse kayıttaki epoch_deseni ile o epoch'un dosyası."""
    if epoch is None:
        best = BASE_DIR / "modeller" / kayit["id"] / "best.pth"
        if best.exists():
            return best
    # Yeni eğitim (modeller/...) henüz yoksa önceki eğitimin dosyası yedek olarak kullanılır
    if epoch is None:
        adaylar = [kayit.get("agirlik"), kayit.get("yedek_agirlik")]
    else:
        adaylar = [d.replace("{n}", str(epoch)) for d in (kayit.get("epoch_deseni"), kayit.get("yedek_epoch_deseni")) if d]
    for yol in adaylar:
        if yol and (BASE_DIR / yol).exists():
            return BASE_DIR / yol
    return None


def sonuclari_yukle() -> Dict[str, Any]:
    if SONUC_DOSYASI.exists():
        with open(SONUC_DOSYASI, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def dogrulama_bilgisi(kayit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """en_iyi_epoch_sec.py'nin seçtiği en iyi epoch bilgisi (best.pth mevcutsa)."""
    p = BASE_DIR / "dogrulama_sonuclari.json"
    if not p.exists() or not (BASE_DIR / "modeller" / kayit["id"] / "best.pth").exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        bilgi = json.load(f).get(kayit["id"])
    return bilgi if bilgi and "en_iyi_epoch" in bilgi else None


def egitim_bilgisi(kayit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """train_rapor_modeli.py'nin yazdığı egitim_bilgisi.json (varsa)."""
    if not kayit.get("agirlik"):
        return None
    p = (BASE_DIR / kayit["agirlik"]).parent / "egitim_bilgisi.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ------------------------------------------------------------------ modeller
def model_olustur(mimari: str) -> torch.nn.Module:
    if mimari == "resnet_lstm":
        from model_mimarisi_vlm import AkcigerRaporModeli
        return AkcigerRaporModeli(EMBED_SIZE, HIDDEN_SIZE, VOCAB_SIZE)
    if mimari == "densenet_transformer":
        from model_mimarisi_v2 import YeniNesilAkcigerModeli
        return YeniNesilAkcigerModeli(embed_size=EMBED_SIZE, vocab_size=VOCAB_SIZE)
    raise ValueError(f"Bilinmeyen mimari: {mimari}")


def model_yukle(kayit: Dict[str, Any], device: torch.device, epoch: Optional[int] = None) -> Optional[torch.nn.Module]:
    yol = agirlik_yolu(kayit, epoch)
    if yol is None:
        return None
    model = model_olustur(kayit["mimari"]).to(device)
    state = torch.load(yol, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def goruntu_tensoru(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return transform(pil).unsqueeze(0).to(device)


@torch.no_grad()
def rapor_uret(model: torch.nn.Module, mimari: str, tensor: torch.Tensor) -> List[str]:
    """Açgözlü çözümleme; özel tokenler atılmış kelime listesi döndürür."""
    device = tensor.device
    kelimeler: List[str] = []
    if mimari == "densenet_transformer":
        features = model.encoder(tensor)
        ids = [SOZLUK["<SOS>"]]
        for _ in range(MAKS_TRANSFORMER_ADIM):
            out = model.decoder(features, torch.tensor([ids], device=device))
            sonraki = out[0, -1, :].argmax().item()
            if sonraki == SOZLUK.get("<EOS>"):
                break
            ids.append(sonraki)
        for t in ids[1:]:
            w = SOZLUK_TERS.get(t, "")
            if w and w not in _OZEL:
                kelimeler.append(w)
    elif mimari == "resnet_lstm":
        inputs = model.encoder(tensor).unsqueeze(1)
        states = None
        for _ in range(MAKS_LSTM_ADIM):
            lstm_out, states = model.decoder.lstm(inputs, states)
            pred = model.decoder.linear(lstm_out.squeeze(1)).argmax(1).item()
            if pred == SOZLUK.get("<EOS>"):
                break
            w = SOZLUK_TERS.get(pred, "")
            if w and w not in _OZEL:
                kelimeler.append(w)
            inputs = model.decoder.embed(torch.tensor([pred], device=device)).unsqueeze(1)
    else:
        raise ValueError(f"Bilinmeyen mimari: {mimari}")
    return kelimeler


def metni_tokenle(metin: str) -> List[str]:
    """Eğitimdeki (veri_yukleyici.py) metin temizliğinin aynısı."""
    metin = re.sub(r"[^a-z0-9\s]", " ", (metin or "").lower())
    return re.sub(r"\s+", " ", metin).strip().split()


# ------------------------------------------------------------------ YOLO
def yolo_agirlik_yolu() -> str:
    """Ham röntgenle eğitilmiş en yeni akciğer modeli; yoksa ana dizindeki best.pt (Drive'dan indirilen).
    Eski 'yolo_lezyon_seg' modeli hatalı veriyle eğitildiği için kullanılmaz."""
    ham = glob.glob(str(BASE_DIR / "runs" / "segment" / "Medikal_Vision" / "yolo_akciger_seg_ham*" / "weights" / "best.pt"))
    adaylar = ([max(ham, key=os.path.getmtime)] if ham else []) + [str(BASE_DIR / "best.pt")]
    return next((p for p in adaylar if os.path.exists(p)), adaylar[-1])


def akciger_maskesi(yolo_model, img_bgr: np.ndarray) -> Tuple[np.ndarray, Any]:
    """0/255 maske ve ham YOLO sonucunu döndürür (masks.xy orijinal koordinatlara hizalıdır)."""
    h, w = img_bgr.shape[:2]
    maske = np.zeros((h, w), dtype=np.uint8)
    sonuc = yolo_model(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), verbose=False)[0]
    if sonuc.masks is not None:
        for poly in sonuc.masks.xy:
            if len(poly) >= 3:
                cv2.fillPoly(maske, [np.round(poly).astype(np.int32)], 255)
    return maske, sonuc
