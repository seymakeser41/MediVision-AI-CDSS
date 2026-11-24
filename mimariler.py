"""
Kodlayıcı (görüntüden özellik çıkaran omurga) + Transformer kod çözücü mimarileri.

Mimari adı "<kodlayici>+transformer" biçimindedir, ör. "resnet101+transformer".
Tüm kodlayıcılar görüntüyü 7x7 = 49 bölgelik bir özellik dizisine (B, 49, d_model) çevirir;
kod çözücü mevcut modelle (model_mimarisi_v2.TransformerDecoderYazar) birebir aynıdır.
Böylece deneyler arasındaki fark yalnızca kodlayıcıdan kaynaklanır.

Kodlayıcılar:
    densenet121       DenseNet-121, ImageNet ön eğitimli (mevcut modelin kodlayıcısı)
    densenet121_chex  DenseNet-121, CheXpert göğüs röntgenleriyle ön eğitimli (torchxrayvision)
                      Not: MIMIC görüntülerini içeren "all" ağırlıkları test sızıntısı yaratacağı için kullanılmaz.
    resnet101         ResNet-101, ImageNet (R2Gen ailesindeki kodlayıcı)
    swin_t            Swin Transformer Tiny, ImageNet (görüntü Transformer'ı)
    vgg19             VGG19, ImageNet (literatürdeki klasik referans)
    unet_r34          Akciğer bölütlemesi için eğitilmiş U-Net'in (best_unet_akciger.pth) ResNet-34 kodlayıcısı
"""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from model_mimarisi_v2 import TransformerDecoderYazar

BASE_DIR = Path(__file__).resolve().parent
UNET_AGIRLIK = BASE_DIR / "best_unet_akciger.pth"
D_MODEL = 256

KODLAYICILAR = {
    "densenet121": "DenseNet-121 (ImageNet)",
    "densenet121_chex": "DenseNet-121 (CheXpert)",
    "resnet101": "ResNet-101",
    "swin_t": "Swin-T",
    "vgg19": "VGG19",
    "unet_r34": "U-Net kodlayıcısı (ResNet-34)",
}

_IMAGENET_ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class OmurgaKodlayici(nn.Module):
    """Girdi: ImageNet normalizasyonlu (B, 3, 224, 224). Çıktı: (B, 49, d_model)."""

    def __init__(self, ad: str, d_model: int = D_MODEL, onegitimli: bool = True):
        super().__init__()
        if ad not in KODLAYICILAR:
            raise ValueError(f"Bilinmeyen kodlayıcı: {ad}")
        self.ad = ad
        self.nhwc = False      # Swin çıktısı (B, H, W, C)
        self.girdi = "imagenet"  # imagenet | 01 (U-Net: /255) | xrv (torchxrayvision: [-1024, 1024], tek kanal)
        w = "DEFAULT" if onegitimli else None

        if ad == "densenet121":
            self.govde, kanal = models.densenet121(weights=w).features, 1024
        elif ad == "resnet101":
            m = models.resnet101(weights=w)
            self.govde, kanal = nn.Sequential(*list(m.children())[:-2]), 2048
        elif ad == "vgg19":
            self.govde, kanal = models.vgg19(weights=w).features, 512
        elif ad == "swin_t":
            m = models.swin_t(weights=w)
            self.govde, kanal, self.nhwc = nn.Sequential(m.features, m.norm), 768, True
        elif ad == "unet_r34":
            m = models.resnet34(weights=None)
            if onegitimli:
                sd = torch.load(UNET_AGIRLIK, map_location="cpu", weights_only=True)
                kod = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
                eksik, _ = m.load_state_dict(kod, strict=False)
                if [k for k in eksik if not k.startswith("fc.")]:
                    raise RuntimeError(f"U-Net kodlayıcı ağırlıkları eksik: {eksik}")
            self.govde, kanal, self.girdi = nn.Sequential(*list(m.children())[:-2]), 512, "01"
        elif ad == "densenet121_chex":
            import torchxrayvision as xrv
            m = xrv.models.DenseNet(weights="densenet121-res224-chex" if onegitimli else None)
            self.govde, kanal, self.girdi = m.features, 1024, "xrv"

        self.linear = nn.Linear(kanal, d_model)
        self.norm = nn.LayerNorm(d_model)

    def _girdiyi_donustur(self, x):
        if self.girdi == "imagenet":
            return x
        x01 = x * _IMAGENET_STD.to(x.device, x.dtype) + _IMAGENET_ORT.to(x.device, x.dtype)
        if self.girdi == "01":
            return x01
        return x01.mean(dim=1, keepdim=True) * 2048.0 - 1024.0  # xrv

    def forward(self, x):
        f = self.govde(self._girdiyi_donustur(x))
        f = f.flatten(1, 2) if self.nhwc else f.flatten(2).permute(0, 2, 1)  # (B, 49, C)
        return self.norm(self.linear(f))


class RaporModeli(nn.Module):
    """rapor_modelleri.rapor_uret ile uyumlu: .encoder ve .decoder(features, captions)."""

    def __init__(self, kodlayici: nn.Module, vocab_size: int, d_model: int = D_MODEL):
        super().__init__()
        self.encoder = kodlayici
        self.decoder = TransformerDecoderYazar(vocab_size, d_model, num_heads=8, num_layers=3)

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)


def mimariyi_coz(mimari: str):
    """"resnet101+transformer" -> ("resnet101", "transformer")."""
    kodlayici, _, cozucu = mimari.partition("+")
    return kodlayici, cozucu


def model_olustur(mimari: str, vocab_size: int, onegitimli: bool = True) -> nn.Module:
    kodlayici, cozucu = mimariyi_coz(mimari)
    if cozucu != "transformer":
        raise ValueError(f"Desteklenmeyen kod çözücü: {cozucu}")
    return RaporModeli(OmurgaKodlayici(kodlayici, onegitimli=onegitimli), vocab_size)
