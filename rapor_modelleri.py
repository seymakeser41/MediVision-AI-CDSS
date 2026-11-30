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
    if not (BASE_DIR / "modeller" / kayit["id"] / "best.pth").exists():
        return None
    eb = egitim_bilgisi(kayit)
    if eb and eb.get("en_iyi_epoch"):  # v2: en iyi epoch eğitim sırasında doğrulama setinde seçildi
        return {"en_iyi_epoch": eb["en_iyi_epoch"], "olcut": "doğrulama kaybı, eğitim sırasında",
                "toplam_epoch": eb.get("epoch_tamamlanan")}
    p = BASE_DIR / "dogrulama_sonuclari.json"
    if not p.exists():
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
def cozucu_turu(mimari: str) -> str:
    """Rapor üretim yöntemini belirler: 'transformer' | 'lstm'."""
    if mimari == "densenet_transformer" or mimari.endswith("+transformer"):
        return "transformer"
    if mimari == "resnet_lstm":
        return "lstm"
    raise ValueError(f"Bilinmeyen mimari: {mimari}")


def model_olustur(mimari: str, onegitimli: bool = True) -> torch.nn.Module:
    """onegitimli=False: eğitilmiş ağırlık yüklenecekse ImageNet/CheXpert ağırlıkları indirilmez."""
    if mimari == "resnet_lstm":
        from model_mimarisi_vlm import AkcigerRaporModeli
        return AkcigerRaporModeli(EMBED_SIZE, HIDDEN_SIZE, VOCAB_SIZE)
    if mimari == "densenet_transformer":
        from model_mimarisi_v2 import YeniNesilAkcigerModeli
        return YeniNesilAkcigerModeli(embed_size=EMBED_SIZE, vocab_size=VOCAB_SIZE)
    if "+" in mimari:
        import mimariler
        return mimariler.model_olustur(mimari, VOCAB_SIZE, onegitimli=onegitimli)
    raise ValueError(f"Bilinmeyen mimari: {mimari}")


def model_yukle(kayit: Dict[str, Any], device: torch.device, epoch: Optional[int] = None) -> Optional[torch.nn.Module]:
    yol = agirlik_yolu(kayit, epoch)
    if yol is None:
        return None
    model = model_olustur(kayit["mimari"], onegitimli=False).to(device)
    state = torch.load(yol, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def goruntu_tensoru(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    return transform(pil).unsqueeze(0).to(device)


def _yasakli_tokenler(dizi: List[int], n: int) -> set:
    """no-repeat-ngram: dizinin sonuna eklenince daha önce geçmiş bir n-gram oluşturacak tokenler."""
    if n <= 0 or len(dizi) < n - 1:
        return set()
    onek = tuple(dizi[len(dizi) - (n - 1):]) if n > 1 else ()
    return {dizi[i + n - 1] for i in range(len(dizi) - n + 1) if tuple(dizi[i:i + n - 1]) == onek}


@torch.no_grad()
def _beam_transformer(model, tensor, k: int, tekrar_ngram: int, uzunluk_cezasi: float = 0.6) -> List[int]:
    device = tensor.device
    features = model.encoder(tensor)
    sos, eos = SOZLUK["<SOS>"], SOZLUK["<EOS>"]
    isinlar = [([sos], 0.0)]
    biten = []
    for _ in range(MAKS_TRANSFORMER_ADIM):
        tgt = torch.tensor([d for d, _ in isinlar], device=device)
        logp = torch.log_softmax(model.decoder(features.expand(len(isinlar), -1, -1), tgt)[:, -1, :], dim=-1)
        adaylar = []
        for i, (dizi, skor) in enumerate(isinlar):
            lp = logp[i]
            yasak = _yasakli_tokenler(dizi[1:], tekrar_ngram)
            if yasak:
                lp = lp.clone()
                lp[list(yasak)] = float("-inf")
            deger, indis = torch.topk(lp, k)
            adaylar += [(dizi + [t], skor + v) for v, t in zip(deger.tolist(), indis.tolist()) if v > float("-inf")]
        adaylar.sort(key=lambda x: x[1], reverse=True)
        isinlar = []
        for dizi, skor in adaylar:
            if dizi[-1] == eos:
                biten.append((dizi[1:-1], skor / max(1, len(dizi) - 2) ** uzunluk_cezasi))
            else:
                isinlar.append((dizi, skor))
            if len(isinlar) == k:
                break
        if len(biten) >= k or not isinlar:
            break
    if not biten:
        biten = [(d[1:], s / max(1, len(d) - 1) ** uzunluk_cezasi) for d, s in isinlar]
    return max(biten, key=lambda x: x[1])[0]


@torch.no_grad()
def rapor_uret(model: torch.nn.Module, mimari: str, tensor: torch.Tensor,
               beam: int = 1, tekrar_ngram: int = 0) -> List[str]:
    """Rapor üretir; özel tokenler atılmış kelime listesi döndürür.
    beam=1 açgözlü çözümleme; beam>1 ışın araması (yalnızca Transformer).
    tekrar_ngram=n: aynı n kelimelik dizinin tekrarını engeller (0 = kapalı)."""
    device = tensor.device
    kelimeler: List[str] = []
    tur = cozucu_turu(mimari)
    if tur == "transformer" and (beam > 1 or tekrar_ngram):
        ids = _beam_transformer(model, tensor, max(1, beam), tekrar_ngram)
        return [w for w in (SOZLUK_TERS.get(t, "") for t in ids) if w and w not in _OZEL]
    if tur == "transformer":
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
    elif tur == "lstm":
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


@torch.no_grad()
def rapor_uret_aciklamali(model: torch.nn.Module, mimari: str, tensor: torch.Tensor, tekrar_ngram: int = 0) -> Dict[str, Any]:
    """Açgözlü çözümleme + açıklanabilirlik verisi.

    Döndürür: {"kelimeler": [...], "guven": [...]  (seçilen kelimenin softmax olasılığı),
               "dikkat": [[49 değer], ...] (yalnız Transformer: kelime başına 7x7 bölgeye çapraz dikkat,
                                            tüm katman ve başlıkların ortalaması), "izgara": 7}
    Kelimeler rapor_uret(beam=1, tekrar_ngram) ile aynıdır. tekrar_ngram=n (yalnız Transformer): aynı n kelimelik
    dizinin ikinci kez üretilmesi engellenir; kelime güveni engelleme öncesi olasılıktır."""
    device = tensor.device
    tur = cozucu_turu(mimari)
    kelimeler, guven, dikkat = [], [], []
    if tur == "transformer":
        katmanlar = list(model.decoder.transformer.layers)
        yakalanan = []

        def kanca(modul, args, kwargs, cikti):
            # Katman need_weights=False ile çağırır; aynı girdilerle ağırlıkları ayrıca hesaplarız
            q, k, v = args[0], args[1], args[2]
            _, w = modul.forward(q, k, v, need_weights=True, average_attn_weights=True)
            yakalanan.append(w[0, -1].float())  # son konumun (yeni kelimenin) 49 bölgeye dikkati

        kancalar = [k.multihead_attn.register_forward_hook(kanca, with_kwargs=True) for k in katmanlar]
        try:
            features = model.encoder(tensor)
            ids = [SOZLUK["<SOS>"]]
            for _ in range(MAKS_TRANSFORMER_ADIM):
                yakalanan.clear()
                out = model.decoder(features, torch.tensor([ids], device=device))
                olas = torch.softmax(out[0, -1, :].float(), dim=-1)
                yasak = _yasakli_tokenler(ids[1:], tekrar_ngram)
                if yasak:
                    secim = olas.clone()
                    secim[list(yasak)] = -1.0
                    sonraki = int(secim.argmax())
                else:
                    sonraki = int(olas.argmax())
                if sonraki == SOZLUK.get("<EOS>"):
                    break
                ids.append(sonraki)
                w = SOZLUK_TERS.get(sonraki, "")
                if w and w not in _OZEL:
                    kelimeler.append(w)
                    guven.append(round(float(olas[sonraki]), 3))
                    dikkat.append([round(float(x), 4) for x in torch.stack(yakalanan).mean(0).tolist()])
        finally:
            for k in kancalar:
                k.remove()
    elif tur == "lstm":
        inputs = model.encoder(tensor).unsqueeze(1)
        states = None
        for _ in range(MAKS_LSTM_ADIM):
            lstm_out, states = model.decoder.lstm(inputs, states)
            olas = torch.softmax(model.decoder.linear(lstm_out.squeeze(1)).float(), dim=-1)[0]
            pred = int(olas.argmax())
            if pred == SOZLUK.get("<EOS>"):
                break
            w = SOZLUK_TERS.get(pred, "")
            if w and w not in _OZEL:
                kelimeler.append(w)
                guven.append(round(float(olas[pred]), 3))
            inputs = model.decoder.embed(torch.tensor([pred], device=device)).unsqueeze(1)
    return {"kelimeler": kelimeler, "guven": guven, "dikkat": dikkat or None, "izgara": 7}


# Grad-CAM'in hesaplandığı bulgu/anatomi kelimeleri (her kelime için bir geri yayılım gerektiği için sınırlı tutulur)
GRADCAM_KELIMELERI = {
    "effusion", "effusions", "pneumothorax", "opacity", "opacities", "opacification", "consolidation", "atelectasis",
    "edema", "pneumonia", "nodule", "nodules", "infiltrate", "lung", "lungs", "pleural", "basilar", "bibasilar", "apical",
    "heart", "cardiac", "cardiomegaly", "mediastinal", "cardiomediastinal", "silhouette", "aortic", "hilar",
    "tube", "catheter", "line", "pacemaker", "picc", "wires", "clips", "port", "sternotomy", "right", "left", "bilateral",
}


def gradcam_haritalari(model: torch.nn.Module, mimari: str, tensor: torch.Tensor, kelimeler: List[str],
                       hedefler: Optional[List[int]] = None, en_fazla: int = 10) -> Dict[int, List[float]]:
    """Kelime bazında Grad-CAM (Selvaraju ve ark., 2017), yalnız Transformer kod çözücülü modeller için.

    Üretilen rapor öğretmen zorlamasıyla kod çözücüden bir kez geçirilir; hedef kelimenin log-olasılığının
    kodlayıcının 7x7 öznitelik haritasına (V2 modellerinde omurga çıktısı, V1'de kod çözücü belleği) göre
    gradyanı alınır. Kanal ağırlığı = gradyanın 49 bölge üzerinden ortalaması; harita = ReLU(Σ ağırlık·öznitelik).
    Dikkat ağırlıklarından farklı olarak bu harita, bölgenin kelime olasılığını ne yönde değiştirdiğini ölçer.
    Döndürür: {kelime_sırası: [49 değer]}"""
    if cozucu_turu(mimari) != "transformer" or not kelimeler:
        return {}
    if hedefler is None:
        hedefler = [i for i, w in enumerate(kelimeler) if w in GRADCAM_KELIMELERI][:en_fazla]
    if not hedefler:
        return {}
    enc = model.encoder
    ids = [SOZLUK.get(w, SOZLUK.get("<UNK>")) for w in kelimeler]
    with torch.enable_grad():
        if all(hasattr(enc, a) for a in ("govde", "_girdiyi_donustur", "linear", "norm")):
            f = enc.govde(enc._girdiyi_donustur(tensor))
            f = f.flatten(1, 2) if enc.nhwc else f.flatten(2).permute(0, 2, 1)  # (1, 49, C)
            f = f.detach().requires_grad_(True)
            bellek = enc.norm(enc.linear(f))
        else:
            f = enc(tensor).detach().requires_grad_(True)
            bellek = f
        girdi = torch.tensor([[SOZLUK["<SOS>"]] + ids[:-1]], device=tensor.device)
        logp = torch.log_softmax(model.decoder(bellek, girdi)[0].float(), dim=-1)  # t. çıktı -> kelimeler[t]
        haritalar = {}
        for t in hedefler:
            g, = torch.autograd.grad(logp[t, ids[t]], f, retain_graph=True)
            cam = torch.relu((f[0] * g[0].mean(dim=0)).sum(dim=-1)).detach().float()
            haritalar[t] = [round(float(x), 5) for x in cam.tolist()]
    return haritalar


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
