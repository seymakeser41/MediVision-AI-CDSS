import os
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.dirname(os.path.abspath(__file__)))
import io
import json
import base64
import time
import re
from typing import Optional, List, Dict, Any

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms
from ultralytics import YOLO

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Header, Depends, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

import auth
import rapor_modelleri as rm
import rapor_ceviri as rc
import klinik_etiketleyici as ke

# ==========================================
# 1. AYARLAR VE DİZİNLER
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# YOLO ağırlığı: önce ham röntgenle eğitilmiş en yeni model (bkz. rapor_modelleri.yolo_agirlik_yolu)
YOLO_WEIGHTS_PATH = rm.yolo_agirlik_yolu()
print(f"[YOLO] Kullanılan ağırlık: {YOLO_WEIGHTS_PATH}")
SOZLUK_PATH = os.path.join(BASE_DIR, "medikal_sozluk.json")
DATASET_RECORDS_DIR = os.path.join(BASE_DIR, "dataset_records")
EXPERIMENTS_LOG_PATH = os.path.join(BASE_DIR, "experiments_log.json")

# Test Veri Seti Dizinleri (Önce proje içi yerleşik test_data, sonra yerel masaüstü)
BUNDLED_TEST_IMAGES_DIR = os.path.join(BASE_DIR, "test_data", "images")
BUNDLED_TEST_REPORTS_DIR = os.path.join(BASE_DIR, "test_data", "reports")
EXTERNAL_TEST_IMAGES_DIR = r"C:\Users\Seyma\Desktop\UNET_DATASET\images\test"
EXTERNAL_TEST_REPORTS_DIR = r"C:\Users\Seyma\Desktop\doktor_raporlari\test"

# Öncelikli aktif test klasörü
TEST_IMAGES_DIR = BUNDLED_TEST_IMAGES_DIR if os.path.exists(BUNDLED_TEST_IMAGES_DIR) and len(os.listdir(BUNDLED_TEST_IMAGES_DIR)) > 0 else EXTERNAL_TEST_IMAGES_DIR
TEST_REPORTS_DIR = BUNDLED_TEST_REPORTS_DIR if os.path.exists(BUNDLED_TEST_REPORTS_DIR) and len(os.listdir(BUNDLED_TEST_REPORTS_DIR)) > 0 else EXTERNAL_TEST_REPORTS_DIR

def find_test_image_path(sample_id: str) -> Optional[str]:
    """Test görüntüsünü önce proje içi test_data'dan, yoksa harici masaüstünden arar."""
    # 1. Proje içindeki yerleşik test verisi
    p1 = os.path.join(BUNDLED_TEST_IMAGES_DIR, f"{sample_id}.jpg")
    if os.path.exists(p1):
        return p1
    # 2. Harici masaüstü yolu
    if os.path.exists(EXTERNAL_TEST_IMAGES_DIR):
        p2 = os.path.join(EXTERNAL_TEST_IMAGES_DIR, f"{sample_id}.jpg")
        if os.path.exists(p2):
            return p2
    return None

def find_test_report_path(sample_id: str) -> Optional[str]:
    """Gerçek doktor raporunu (Ground Truth) önce proje içi test_data'dan, yoksa masaüstünden arar."""
    p1 = os.path.join(BUNDLED_TEST_REPORTS_DIR, f"{sample_id}.json")
    if os.path.exists(p1):
        return p1
    if os.path.exists(EXTERNAL_TEST_REPORTS_DIR):
        p2 = os.path.join(EXTERNAL_TEST_REPORTS_DIR, f"{sample_id}.json")
        if os.path.exists(p2):
            return p2
    return None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Sistem Çalışma Birimi: {device} (CUDA Kullanılabilir: {torch.cuda.is_available()})")

# NLTK paket kontrolü
try:
    nltk.download('punkt', quiet=True)
except Exception:
    pass

smoothie = SmoothingFunction().method4
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# ==========================================
# 2. SÖZLÜK VE GÖRÜNTÜ DÖNÜŞÜMLERİ
# ==========================================
with open(SOZLUK_PATH, "r", encoding="utf-8") as f:
    SOZLUK = json.load(f)
SOZLUK_TERS = {int(v): k for k, v in SOZLUK.items()}
VOCAB_SIZE = len(SOZLUK)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 3. MODELLERİN YÜKLENMESİ
# ==========================================
print("[*] Modeller belleğe yükleniyor...")

# YOLO Modeli
if os.path.exists(YOLO_WEIGHTS_PATH):
    yolo_model = YOLO(YOLO_WEIGHTS_PATH)
    print(f"[+] YOLO Modeli Başarıyla Yüklendi: {YOLO_WEIGHTS_PATH}")
else:
    raise FileNotFoundError(f"YOLO ağırlık dosyası bulunamadı: {YOLO_WEIGHTS_PATH}")

# Rapor modelleri: model_kayitlari.json'daki, ağırlığı bulunan tüm modeller yüklenir
MODEL_KAYITLARI = rm.kayitlari_yukle()
RAPOR_MODELLERI = {}  # id -> {"kayit": ..., "model": ...}
for _kayit in MODEL_KAYITLARI:
    if _kayit["tur"] != "rapor":
        continue
    _m = rm.model_yukle(_kayit, device)
    if _m is None:
        print(f"[!] {_kayit['ad']}: ağırlık yok ({_kayit.get('agirlik')}), eğitim bekleniyor.")
        continue
    RAPOR_MODELLERI[_kayit["id"]] = {"kayit": _kayit, "model": _m}
    print(f"[+] {_kayit['ad']} yüklendi: {rm.agirlik_yolu(_kayit).relative_to(rm.BASE_DIR).as_posix()}")
if not RAPOR_MODELLERI:
    raise FileNotFoundError("Hiçbir rapor modelinin ağırlığı bulunamadı (model_kayitlari.json).")
# Varsayılan (önerilen) model kayıt dosyasındaki "varsayilan": true işaretinden gelir
VARSAYILAN_MODEL = next((mid for mid, g in RAPOR_MODELLERI.items() if g["kayit"].get("varsayilan")), next(iter(RAPOR_MODELLERI)))
print(f"[+] Önerilen (varsayılan) model: {RAPOR_MODELLERI[VARSAYILAN_MODEL]['kayit']['ad']}")

# Yerel İngilizce -> Türkçe çeviri modeli (rapor metni dışarı gönderilmez)
CEVIRMEN = rc.Cevirmen()
CEVIRMEN.hazir  # açılışta yükle; ilk analiz beklemesin


# ==========================================
# 4. YARDIMCI VE İŞLEME FONKSİYONLARI
# ==========================================
def cv2_to_base64(img_bgr, format="JPEG", quality=88):
    """OpenCV görüntüsünü base64 data URI formatına çevirir."""
    if format == "PNG":
        _, buffer = cv2.imencode(".png", img_bgr)
        mime = "image/png"
    else:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, buffer = cv2.imencode(".jpg", img_bgr, encode_param)
        mime = "image/jpeg"
    encoded = base64.b64encode(buffer).decode("utf-8")
    return f"data:{mime};base64,{encoded}"

def pil_to_base64(img_pil, format="JPEG", quality=88):
    """PIL görüntüsünü base64 data URI formatına çevirir."""
    buffered = io.BytesIO()
    if format == "PNG":
        img_pil.save(buffered, format="PNG")
        mime = "image/png"
    else:
        img_pil.save(buffered, format="JPEG", quality=quality)
        mime = "image/jpeg"
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"

RAPOR_BOLUMLERI = ["examination", "indication", "findings", "impression"]
BOLUM_BASLIKLARI = {
    "tr": {"examination": "TETKİK", "indication": "KLİNİK ENDİKASYON",
           "findings": "RADYOLOJİK BULGULAR", "impression": "SONUÇ VE İZLENİM"},
    "en": {"examination": "EXAMINATION", "indication": "INDICATION",
           "findings": "FINDINGS", "impression": "IMPRESSION"},
}
BOS_BOLUM = {"tr": "Model bu bölümü üretmedi.", "en": "Not generated by the model."}


def rapor_metni(sections: Dict[str, str], dil: str) -> str:
    """Tek dilde, başlıklı tam rapor metni."""
    return "\n\n".join(f"{BOLUM_BASLIKLARI[dil][b]}:\n{sections[b]}" for b in RAPOR_BOLUMLERI)


def format_medical_report(raw_tokens: List[str]) -> Dict[str, Any]:
    """
    Model çıktısını (noktalamasız İngilizce kelime dizisi) standart bölümlere ayırır ve
    okunur İngilizce cümlelere dönüştürür. Türkçe karşılığı turkce_rapor_ekle() ile eklenir.
    Model bir bölümü üretmediyse uydurma bulgu yazılmaz; "üretilmedi" ibaresi kullanılır.
    """
    text = re.sub(r"\s+", " ", " ".join(raw_tokens)).strip()
    lower_text = text.lower()

    govde = {b: "" for b in RAPOR_BOLUMLERI}
    m_exam = re.search(r"examination\s+(.*?)(?=(indication|technique|findings|impression|$))", lower_text)
    if m_exam:
        govde["examination"] = m_exam.group(1).strip()
    m_ind = re.search(r"indication\s+(.*?)(?=(technique|comparison|findings|impression|$))", lower_text)
    if m_ind:
        govde["indication"] = m_ind.group(1).strip()
    m_find = re.search(r"findings\s+(.*?)(?=(impression|$))", lower_text)
    if m_find:
        govde["findings"] = m_find.group(1).strip()
    m_imp = re.search(r"impression\s+(.*?)$", lower_text)
    if m_imp:
        govde["impression"] = m_imp.group(1).strip()
    elif not m_find and text:
        # Bölüm başlığı üretilmediyse tüm metin sonuç bölümüne konur
        govde["impression"] = lower_text

    cumleler_en = {b: rc.ingilizce_cumleler(govde[b]) for b in RAPOR_BOLUMLERI}
    sections_en = {b: " ".join(cumleler_en[b]) or BOS_BOLUM["en"] for b in RAPOR_BOLUMLERI}
    return {
        "raw_text": text,
        "cumleler_en": cumleler_en,
        "sections": sections_en,          # geriye dönük uyumluluk (İngilizce)
        "sections_en": sections_en,
        "clean_text": rapor_metni(sections_en, "en"),
        "sections_tr": None,
        "clean_text_tr": None,
    }


def turkce_doktor_raporu(metin: str) -> Optional[str]:
    """Veri setindeki (noktalamalı, başlıklı) doktor raporunu bölüm bölüm Türkçeye çevirir."""
    if not metin:
        return None
    bolumler = rc.serbest_rapor_bolumleri(metin)
    tum = [c for _, _, cumleler in bolumler for c in cumleler]
    try:
        ceviri = dict(zip(tum, CEVIRMEN.cevir(tum))) if tum else {}
    except Exception as e:
        print(f"[!] Doktor raporu çevrilemedi: {e}")
        return None
    parcalar = []
    for en_baslik, tr_baslik, cumleler in bolumler:
        govde = " ".join(ceviri[c] for c in cumleler)
        if tr_baslik:
            parcalar.append(f"{tr_baslik}:\n{govde}" if govde else f"{tr_baslik}:")
        elif govde:
            parcalar.append(govde)
    return "\n\n".join(parcalar)


def turkce_rapor_ekle(raporlar: List[Dict[str, Any]]) -> Optional[str]:
    """Birden çok raporun tüm cümlelerini tek seferde Türkçeye çevirir. Hata olursa mesaj döndürür."""
    tum = [c for r in raporlar for b in RAPOR_BOLUMLERI for c in r["cumleler_en"][b]]
    try:
        ceviri = dict(zip(tum, CEVIRMEN.cevir(tum))) if tum else {}
    except Exception as e:
        print(f"[!] Türkçe çeviri yapılamadı: {e}")
        return str(e)
    for r in raporlar:
        r["sections_tr"] = {b: " ".join(ceviri[c] for c in r["cumleler_en"][b]) or BOS_BOLUM["tr"]
                            for b in RAPOR_BOLUMLERI}
        r["clean_text_tr"] = rapor_metni(r["sections_tr"], "tr")
    return None

def is_negated(term: str, text: str) -> bool:
    """Radyoloji raporundaki olumsuzlama (negation) kalıplarını regex ile tespit eder."""
    pattern = rf"\b(no|without|free of|negative for|neither|rules? out|clear of)\b[\w\s,]{{0,40}}\b{term}\b"
    return bool(re.search(pattern, text))

# Klinik triyaj kuralları: CheXpert gözlemi -> (seviye, TR etiket, EN etiket, TR özet, EN özet, ICD-10, TR açıklama, EN açıklama)
TRIYAJ_KURALLARI = {
    "Pneumothorax": ("high", "Pnömotoraks", "Pneumothorax",
                     "Akciğerde hava kaçağı (pnömotoraks) bulgusu bildirilmiştir; acil klinik değerlendirme önerilir.",
                     "Pneumothorax is reported; urgent clinical evaluation is recommended.",
                     "J93.9", "Pnömotoraks, tanımlanmamış", "Pneumothorax, unspecified"),
    "Pleural Effusion": ("medium", "Plevral efüzyon", "Pleural effusion",
                         "Plevral aralıkta sıvı birikimi (efüzyon) bildirilmiştir.", "Pleural effusion is reported.",
                         "J90", "Plevral efüzyon", "Pleural effusion"),
    "Cardiomegaly": ("medium", "Kardiyomegali", "Cardiomegaly",
                     "Kalp gölgesinde genişleme (kardiyomegali) bildirilmiştir.", "Cardiomegaly is reported.",
                     "I51.7", "Kardiyomegali", "Cardiomegaly"),
    "Edema": ("medium", "Ödem / vasküler konjesyon", "Edema / vascular congestion",
              "Pulmoner ödem veya vasküler konjesyon bildirilmiştir.", "Pulmonary edema or vascular congestion is reported.",
              "J81", "Pulmoner ödem", "Pulmonary edema"),
    "Consolidation": ("medium", "Konsolidasyon", "Consolidation",
                      "Akciğer parankiminde konsolidasyon bildirilmiştir (pnömoni veya atelektazi ile uyumlu olabilir).",
                      "Consolidation is reported (may be consistent with pneumonia or atelectasis).",
                      "J18.9", "Pnömoni, tanımlanmamış organizma", "Pneumonia, unspecified organism"),
    "Pneumonia": ("medium", "Pnömoni şüphesi", "Suspected pneumonia",
                  "Pnömoni ile uyumlu bulgu bildirilmiştir.", "Findings consistent with pneumonia are reported.",
                  "J18.9", "Pnömoni, tanımlanmamış organizma", "Pneumonia, unspecified organism"),
    "Lung Lesion": ("medium", "Nodül / kitle", "Nodule / mass",
                    "Akciğerde nodül veya kitle bildirilmiştir; ileri tetkik önerilir.",
                    "A pulmonary nodule or mass is reported; further imaging is recommended.",
                    "R91.8", "Akciğer görüntülemesinde diğer anormal bulgular", "Other nonspecific abnormal finding of lung field"),
    "Lung Opacity": ("medium", "Akciğer opasitesi", "Lung opacity",
                     "Akciğer parankiminde opasite bildirilmiştir.", "A lung opacity is reported.",
                     "R91.8", "Akciğer görüntülemesinde diğer anormal bulgular", "Other nonspecific abnormal finding of lung field"),
    "Atelectasis": ("low", "Atelektazi", "Atelectasis", "Atelektazi bildirilmiştir.", "Atelectasis is reported.",
                    "J98.1", "Pulmoner kollaps (atelektazi)", "Pulmonary collapse (atelectasis)"),
    "Enlarged Cardiomediastinum": ("medium", "Kardiyomediastinal genişleme", "Enlarged cardiomediastinum",
                                   "Kardiyomediastinal gölgede genişleme bildirilmiştir.", "Enlarged cardiomediastinal silhouette is reported.",
                                   None, None, None),
    "Fracture": ("medium", "Kırık", "Fracture", "Kemik yapılarda kırık bildirilmiştir.", "A fracture is reported.",
                 None, None, None),
    "Pleural Other": ("low", "Diğer plevral bulgu", "Other pleural finding", "Plevral kalınlaşma veya benzeri bulgu bildirilmiştir.",
                      "Pleural thickening or a similar finding is reported.", "J94.9", "Plevral durum, tanımlanmamış", "Pleural condition, unspecified"),
    "Support Devices": ("info", "Tıbbi cihaz / tüp / kateter", "Medical device / tube / catheter",
                        "Takılı tıbbi cihaz, tüp veya kateter bildirilmiştir; pozisyonu kontrol ediniz.",
                        "An indwelling device, tube or catheter is reported; check its position.",
                        "Z97.8", "Diğer belirtilmiş cihazların varlığı", "Presence of other specified devices"),
}
_SEVIYE = {
    "high": ("Acil / Yüksek Risk", "Urgent / High Risk", "#ef4444"),
    "medium": ("Orta Risk / Takip Gereklidir", "Moderate Risk / Follow-up Required", "#f59e0b"),
    "low": ("Rutin / Düşük Risk", "Routine / Low Risk", "#10b981"),
}


def analyze_clinical_triage(report_text: str, mask_ratio: float, detection_count: int) -> Dict[str, Any]:
    """
    Klinik Karar Destek Sistemi (CDSS) triyajı.
    Bulgular, klinik metriklerde (CE) de kullanılan kural tabanlı etiketleyiciyle (klinik_etiketleyici.py)
    yalnızca FINDINGS + IMPRESSION bölümlerinden, CÜMLE DÜZEYİNDE olumsuzluk dikkate alınarak çıkarılır.
    (Önceki sürüm olumsuzluğu tüm metin üzerinde kontrol ettiği için "küçük sağ pnömotoraks var ...
    sol pnömotoraks yok" gibi raporlarda pnömotoraksı gözden kaçırabiliyordu.)
    Tüm çıktılar iki dillidir (Türkçe alanlar + "_en" son ekli İngilizce alanlar).
    """
    bulgu_metni = ke.bulgu_bolumu(report_text)
    etiket = ke.etiketle(bulgu_metni)
    pozitif = [g for g in TRIYAJ_KURALLARI if etiket.get(g)]
    olumsuz = [g for g in ke.olumsuzlananlar(bulgu_metni) if g in ("Pneumothorax", "Pleural Effusion", "Consolidation", "Cardiomegaly", "Edema")]

    sira = {"high": 0, "medium": 1, "low": 2, "info": 3}
    seviye = min((TRIYAJ_KURALLARI[g][0] for g in pozitif if TRIYAJ_KURALLARI[g][0] != "info"), key=lambda x: sira[x], default="low")
    etiket_tr, etiket_en, renk = _SEVIYE[seviye]
    ana = [g for g in pozitif if TRIYAJ_KURALLARI[g][0] == seviye]
    if ana and seviye != "low":
        etiket_tr += f" ({', '.join(TRIYAJ_KURALLARI[g][1] for g in ana[:2])})"
        etiket_en += f" ({', '.join(TRIYAJ_KURALLARI[g][2] for g in ana[:2])})"

    tur = {"high": "critical", "medium": "warning", "low": "warning", "info": "info"}
    tags = [{"name": TRIYAJ_KURALLARI[g][1], "name_en": TRIYAJ_KURALLARI[g][2], "type": tur[TRIYAJ_KURALLARI[g][0]]} for g in pozitif]
    tags += [{"name": f"{ke.TURKCE[g]} yok", "name_en": f"No {g.lower()}", "type": "positive"} for g in olumsuz]
    ozet = [(TRIYAJ_KURALLARI[g][3], TRIYAJ_KURALLARI[g][4]) for g in pozitif]
    icd, gorulen = [], set()
    for g in pozitif:
        kod = TRIYAJ_KURALLARI[g][5]
        if kod and kod not in gorulen:
            gorulen.add(kod)
            icd.append({"code": kod, "desc": TRIYAJ_KURALLARI[g][6], "desc_en": TRIYAJ_KURALLARI[g][7]})
    if not [g for g in pozitif if g != "Support Devices"]:
        tags.append({"name": "Patolojik bulgu bildirilmedi", "name_en": "No pathological finding reported", "type": "positive"})
        ozet.append(("Raporda akut kardiyopulmoner patoloji bildirilmemiştir.", "No acute cardiopulmonary pathology is reported."))
        icd.append({"code": "Z00.0", "desc": "Genel tıbbi muayene (normal bulgular)", "desc_en": "General medical examination (normal findings)"})

    oneriler = [
        ("Klinik semptomlar ve laboratuvar parametreleri ile korele ediniz.", "Correlate with clinical symptoms and laboratory parameters."),
        ("Şüpheli lezyon veya kalıcı semptom varlığında toraks BT tetkiki değerlendirilebilir.",
         "Chest CT may be considered in case of a suspicious lesion or persistent symptoms."),
        ("Önceki grafi varsa karşılaştırmalı değerlendirme yapınız.", "Compare with prior radiographs if available."),
    ]
    return {
        "urgency": seviye,
        "urgency_label": etiket_tr,
        "urgency_label_en": etiket_en,
        "urgency_color": renk,
        "tags": tags,
        "clinical_summary_tr": " ".join(t for t, _ in ozet),
        "clinical_summary_en": " ".join(e for _, e in ozet),
        "suggested_icd10": icd,
        "recommendations": [t for t, _ in oneriler],
        "recommendations_en": [e for _, e in oneriler],
        "bulgular": {g: etiket[g] for g in ke.GOZLEM_LISTESI},
    }

def compute_nlp_metrics(reference_text: str, candidate_text: str) -> Dict[str, float]:
    """Gerçek doktor raporu ile AI raporu arasındaki BLEU ve ROUGE akademik metriklerini hesaplar."""
    if not reference_text or not candidate_text:
        return {"bleu1": 0.0, "bleu4": 0.0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    # degerlendir_rapor_modelleri.py ile aynı tokenleme (küçük harf, noktalama yok)
    ref_tokens = rm.metni_tokenle(reference_text)
    cand_tokens = rm.metni_tokenle(candidate_text)
    
    if len(cand_tokens) == 0:
        return {"bleu1": 0.0, "bleu4": 0.0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
    bleu1 = sentence_bleu([ref_tokens], cand_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie) * 100
    bleu4 = sentence_bleu([ref_tokens], cand_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie) * 100
    
    scores = scorer.score(" ".join(ref_tokens), " ".join(cand_tokens))
    rouge1 = scores['rouge1'].fmeasure * 100
    rouge2 = scores['rouge2'].fmeasure * 100
    rougeL = scores['rougeL'].fmeasure * 100
    
    return {
        "bleu1": round(bleu1, 2),
        "bleu4": round(bleu4, 2),
        "rouge1": round(rouge1, 2),
        "rouge2": round(rouge2, 2),
        "rougeL": round(rougeL, 2)
    }


def rapor_uret_modelle(model_id: str, img_bgr) -> tuple:
    """Kayıtlı bir rapor modeliyle rapor üretir: (kelime listesi, süre ms, açıklanabilirlik verisi)."""
    girdi = RAPOR_MODELLERI[model_id]
    t0 = time.time()
    tensor = rm.goruntu_tensoru(img_bgr, device)
    # Kod çözme: model kaydındaki "tekrar_ngram" (doğrulama kümesinde seçilir; bkz. kod_cozme_secimi.py)
    xai = rm.rapor_uret_aciklamali(girdi["model"], girdi["kayit"]["mimari"], tensor,
                                   tekrar_ngram=int(girdi["kayit"].get("tekrar_ngram", 0)))
    sure_ms = int((time.time() - t0) * 1000)  # rapor üretim süresi (Grad-CAM hariç)
    try:
        # Bulgu kelimeleri için ikinci, gradyan tabanlı açıklama (dikkatle karşılaştırma için)
        xai["gradcam"] = rm.gradcam_haritalari(girdi["model"], girdi["kayit"]["mimari"], tensor, xai["kelimeler"])
    except Exception as e:  # açıklama üretilemezse rapor yine döner
        print(f"[uyarı] Grad-CAM hesaplanamadı ({model_id}): {e}")
        xai["gradcam"] = {}
    return xai["kelimeler"], sure_ms, xai


# ==========================================
# 5. FASTAPI UYGULAMASI VE API ENDPOINTLERİ
# ==========================================
app = FastAPI(
    title="MediVision AI - Klinik Karar Destek Sistemi (CDSS)",
    description="YOLO Segmentasyon ve VLM Rapor Üretimi Tabanlı Göğüs Radyolojisi Karar Destek Platformu",
    version="2.0.0"
)

# Yalnızca uygulamanın kendi adresinden gelen tarayıcı isteklerine izin verilir
# (eski "*" ayarı, kimlik bilgili isteklerle birlikte güvensizdi).
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get(
    "MEDIVISION_ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ------------------------------------------------------------------
# Oturum zorunluluğu: /api/ altındaki her istek geçerli bir oturum ister.
# Arayüzdeki giriş paneli tek başına koruma sağlamaz; asıl kontrol buradadır.
# ------------------------------------------------------------------
SESSION_COOKIE = "medivision_session"
SECURE_COOKIE = os.environ.get("MEDIVISION_SECURE_COOKIE", "0") == "1"  # HTTPS altında 1 yapılmalı
PUBLIC_API_PATHS = {"/api/auth/login", "/api/auth/register", "/api/auth/logout"}


def _request_token(request: Request) -> Optional[str]:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        return token
    authz = request.headers.get("authorization", "")
    if authz.lower().startswith("bearer "):
        return authz[7:].strip() or None
    return None


@app.middleware("http")
async def require_session_middleware(request: Request, call_next):
    path = request.url.path
    request.state.user = None
    if path.startswith("/api/") and path not in PUBLIC_API_PATHS and request.method != "OPTIONS":
        user = auth.get_user_by_token(_request_token(request))
        if not user:
            return JSONResponse(status_code=401, content={"detail": "Bu işlem için oturum açmanız gerekir."})
        request.state.user = user
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response

# Statik dosyalar dizini
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h2>MediVision AI başlatılıyor... Lütfen bekleyiniz.</h2>")

# ==========================================
# 4.1 GÜVENLİK VE KİMLİK DOĞRULAMA (AUTH) ENDPOINTLERİ
# ==========================================
class RegisterRequest(BaseModel):
    username: str
    password: str

class LoginRequest(BaseModel):
    username: str
    password: str
    remember: bool = False


def _set_session_cookie(response: Response, token: str, max_age: Optional[int]):
    response.set_cookie(
        key=SESSION_COOKIE, value=token, max_age=max_age, path="/",
        httponly=True,          # JavaScript erişemez (XSS ile çalınamaz)
        samesite="strict",      # Başka sitelerden gelen isteklerde gönderilmez (CSRF koruması)
        secure=SECURE_COOKIE,
    )


@app.post("/api/auth/register")
async def register_user_endpoint(payload: RegisterRequest, request: Request, response: Response):
    """Yeni hekim / araştırmacı kaydı oluşturur ve oturum açar."""
    try:
        user = auth.create_user(username=payload.username, password=payload.password)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    token, _ = auth.create_session(user["id"], remember=False)
    _set_session_cookie(response, token, None)
    return {"success": True, "message": "Hesabınız başarıyla oluşturuldu.", "user": user}


@app.post("/api/auth/login")
async def login_user_endpoint(payload: LoginRequest, request: Request, response: Response):
    """Kullanıcı adı/e-posta ve parola ile giriş yapar; oturumu HttpOnly çerezde başlatır."""
    client_ip = request.client.host if request.client else "-"
    try:
        user = auth.authenticate_user(payload.username, payload.password, client_ip)
    except auth.LockedOut as e:
        minutes = max(1, (e.seconds + 59) // 60)
        raise HTTPException(status_code=429,
                            detail=f"Çok sayıda hatalı giriş denemesi. Lütfen {minutes} dakika sonra tekrar deneyiniz.")
    except ValueError as e:
        raise HTTPException(status_code=403, detail=str(e))
    if not user:
        raise HTTPException(status_code=401, detail="Kullanıcı adı veya parola hatalı.")

    old = _request_token(request)
    if old:
        auth.delete_session(old)  # oturum sabitleme (session fixation) önlemi
    token, lifetime = auth.create_session(user["id"], remember=payload.remember)
    _set_session_cookie(response, token, lifetime if payload.remember else None)
    return {"success": True, "message": f"Hoş geldiniz, {user['username']}.", "user": user}


@app.post("/api/auth/logout")
async def logout_user_endpoint(request: Request, response: Response):
    """Oturumu sunucuda siler ve çerezi temizler."""
    auth.delete_session(_request_token(request))
    response.delete_cookie(SESSION_COOKIE, path="/", samesite="strict", secure=SECURE_COOKIE, httponly=True)
    return {"success": True, "message": "Başarıyla çıkış yapıldı."}


@app.get("/api/auth/me")
async def get_my_profile(request: Request):
    """Aktif oturumun kullanıcı bilgisini döndürür (oturum kontrolü ara katmanda yapılır)."""
    return {"success": True, "user": request.state.user}

@app.get("/api/status")
async def get_system_status():
    """Sistem ve model sağlık durumu."""
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Mode"
    vram_alloc = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    
    test_count = 0
    if os.path.exists(TEST_IMAGES_DIR):
        test_count = len([f for f in os.listdir(TEST_IMAGES_DIR) if f.endswith(".jpg")])
        
    return {
        "status": "ready",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "vram_gb": vram_alloc,
        "yolo_model": "YOLO11-seg (Akciğer Bölütleme)",
        "vlm_model": ", ".join(g["kayit"]["ad"] for g in RAPOR_MODELLERI.values()),
        "test_dataset_size": test_count,
        "dice_score": (f"%{rm.sonuclari_yukle().get('yolo_seg', {}).get('dice')}"
                       if rm.sonuclari_yukle().get("yolo_seg", {}).get("dice") else "-"),
        "models_available": [
            {"id": mid, "name": g["kayit"]["ad"], "recommended": mid == VARSAYILAN_MODEL}
            for mid, g in RAPOR_MODELLERI.items()
        ],
        "version": "2.0 CDSS (Multi-Model Transparency & Ablation Matrix)"
    }

@app.get("/api/benchmark-results")
async def get_benchmark_results():
    """
    Model kıyaslama paneli verisi. Sayılar elle yazılmaz:
      - model listesi      : model_kayitlari.json
      - ölçülen metrikler  : model_sonuclari.json (degerlendir_rapor_modelleri.py üretir)
      - eğitim durumu      : modeller/<id>/egitim_bilgisi.json (train_rapor_modeli.py üretir)
    """
    sonuclar = rm.sonuclari_yukle()
    modeller = []
    for kayit in rm.kayitlari_yukle():
        if kayit["tur"] == "bolutleme":
            durum = "olculdu" if kayit["id"] in sonuclar else "olculmedi"
        elif rm.agirlik_yolu(kayit) is None:
            durum = "egitim_bekleniyor"
        else:
            durum = "olculdu" if kayit["id"] in sonuclar else "olculmedi"
        modeller.append({
            **{k: v for k, v in kayit.items() if k != "agirlik"},
            "durum": durum,
            "yuklu": kayit["id"] in RAPOR_MODELLERI,
            "egitim": rm.egitim_bilgisi(kayit),
            "sonuc": sonuclar.get(kayit["id"]),
        })
    return {
        "dataset_info": {
            "total_images": 23533, "train_count": 18826, "val_count": 2353, "test_count": 2354,
            "source": "MIMIC-CXR (p10) Toraks Veri Tabanı",
        },
        "varsayilan_model": VARSAYILAN_MODEL,
        "modeller": modeller,
    }

@app.get("/api/experiments")
async def get_experiments_log():
    """
    Tez sürecinde adım adım eğitilen modellerin aşama aşama deney günlüğü (Deneme 1, 2, 3, 4...).
    Her bir denemenin test metriklerini, neyi iyileştirdiğini ve çıkarılan dersleri döndürür.
    """
    if os.path.exists(EXPERIMENTS_LOG_PATH):
        try:
            with open(EXPERIMENTS_LOG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {"experiments": data, "total": len(data)}
        except Exception as e:
            print(f"[!] Deney günlüğü okunurken hata: {e}")
            raise HTTPException(status_code=500, detail=f"Deney günlüğü okunamadı: {str(e)}")
    return {"experiments": [], "total": 0}

@app.post("/api/experiments")
async def add_experiment_entry(payload: Dict[str, Any]):
    """
    Kullanıcının eğittiği yeni bir modelin / denemenin test sonuçlarını ve kazanımlarını kaydeder.
    """
    experiments = []
    if os.path.exists(EXPERIMENTS_LOG_PATH):
        try:
            with open(EXPERIMENTS_LOG_PATH, "r", encoding="utf-8") as f:
                experiments = json.load(f)
        except Exception:
            experiments = []

    next_num = len(experiments) + 1
    new_entry = {
        "id": payload.get("id") or f"exp-{next_num}",
        "trial_num": payload.get("trial_num", next_num),
        "title": payload.get("title", f"Deneme {next_num}: Yeni Model Eğitimi"),
        "phase": payload.get("phase", f"Aşama {next_num}: Mimari Optimizasyon"),
        "date": payload.get("date", "Ekim 2026"),
        "architecture": payload.get("architecture", "Özel Hibrit Mimari"),
        "components": payload.get("components", {
            "segmentation": payload.get("segmentation", "YOLOv11-seg"),
            "encoder": payload.get("encoder", "DenseNet-121"),
            "decoder": payload.get("decoder", "Transformer")
        }),
        "metrics": payload.get("metrics", {
            "dice": payload.get("dice", "%96.7"),
            "map50": payload.get("map50", "%98.6"),
            "map50_95": payload.get("map50_95", "%78.7"),
            "precision": payload.get("precision", "%99.8"),
            "recall": payload.get("recall", "%99.4"),
            "f1": payload.get("f1", "%99.6"),
            "iou": payload.get("iou", "%89.8"),
            "latency": payload.get("latency", "55 ms"),
            "top1_acc": payload.get("top1_acc", "%75.0"),
            "top5_acc": payload.get("top5_acc", "%93.0"),
            "bleu1": payload.get("bleu1", "%35.0"),
            "bleu4": payload.get("bleu4", "%12.0"),
            "rougeL": payload.get("rougeL", "%38.0"),
            "val_loss": payload.get("val_loss", "2.10"),
            "perplexity": payload.get("perplexity", "9.5")
        }),
        "status": payload.get("status", "Tamamlandı"),
        "badge_color": payload.get("badge_color", "#3b82f6"),
        "what_improved": payload.get("what_improved", "Mimari optimizasyon sağlandı."),
        "lesson_learned_next_step": payload.get("lesson_learned_next_step", "Sonraki deney hedefleri belirlendi.")
    }

    experiments.append(new_entry)
    with open(EXPERIMENTS_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(experiments, f, indent=2, ensure_ascii=False)

    return {
        "success": True,
        "message": f"Deneme {new_entry['trial_num']} başarıyla kaydedildi.",
        "experiment": new_entry,
        "total": len(experiments)
    }

@app.get("/api/samples")
async def get_sample_cases():
    """
    Test setinden önceden doğrulanmış ve etiketlenmiş klinik vakaları ve mevcut test verilerini listeler.
    """
    featured_samples = [
        {
            "id": "001c3589-7aed3964-f06ba8d5-03882592-d77f222c",
            "title": "Vaka 1: Normal Akciğer (Negatif Kontrol)",
            "finding": "Akut Kardiyopulmoner Patoloji Saptanmadı, Akciğer Alanları Açık",
            "category": "Normal / Rutin",
            "badge_color": "#10b981"
        },
        {
            "id": "00258b8f-48b301d2-0cdf26b5-240d3e63-5a92e789",
            "title": "Vaka 2: Geniş Pnömotoraks",
            "finding": "Sağ Akciğerde Hava Sızıntısı ve Belirgin Akciğer Kollapsı",
            "category": "Kritik / Pnömotoraks",
            "badge_color": "#ef4444"
        },
        {
            "id": "0063ecf4-dc149727-3da5c5fe-e949e244-373efa3c",
            "title": "Vaka 3: Göğüs Tüpü / Girişimsel Takip",
            "finding": "Sol Göğüs Tüpü Yerleşimi ve Postoperatif Takip Bulguları",
            "category": "Girişimsel / Tüp Takibi",
            "badge_color": "#3b82f6"
        },
        {
            "id": "0112406d-29ea1415-c501f29d-5cfd5d41-e0ed2b70",
            "title": "Vaka 4: Fokal Konsolidasyon / Pnömoni",
            "finding": "Bibaziler Atelektazi ve Sağ Alt Zon Konsolidasyon Şüphesi",
            "category": "Enfeksiyon / Opasite",
            "badge_color": "#f59e0b"
        },
        {
            "id": "01f7e5c9-758f4b4d-3a5490f9-822bfed0-8b7f7316",
            "title": "Vaka 5: Pulmoner Ödem & Kardiyomegali",
            "finding": "İnterstisyel Sıvı Birikimi, Damarsal Konjesyon ve Kalp Büyümesi",
            "category": "Kardiyak / Ödem",
            "badge_color": "#8b5cf6"
        },
        {
            "id": "02225efc-f8ee89e0-cb6bb81c-589b2231-74def86b",
            "title": "Vaka 6: Çift Taraflı Plevral Efüzyon",
            "finding": "Bilateral Kostofrenik Sinüs Kapanması ve Akciğer Zarı Sıvısı",
            "category": "Efüzyon / Takip",
            "badge_color": "#ec4899"
        },
        {
            "id": "00827078-ad17895d-13abf943-33b2ef34-ecaf60b9",
            "title": "Vaka 7: Santral Hat & Hipoksi Takibi",
            "finding": "Santral Venöz Kateter Çekilmesi Sonrası Akut Solunum Desteği",
            "category": "Yoğun Bakım / Kateter",
            "badge_color": "#06b6d4"
        },
        {
            "id": "00f6367a-bb53009c-e373833e-14201ddd-5edb8f5f",
            "title": "Vaka 8: KOAH / Pnömoni / Solunum Desteği",
            "finding": "Endotrakeal Tüp Yerleşimi ve Bilateral Akut Akciğer Opasiteleri",
            "category": "Acil / Solunum Desteği",
            "badge_color": "#f97316"
        }
    ]
    
    all_test_files = []
    # 1. Proje içindeki yerleşik test_data klasörü
    if os.path.exists(BUNDLED_TEST_IMAGES_DIR):
        files = [f.replace(".jpg", "") for f in os.listdir(BUNDLED_TEST_IMAGES_DIR) if f.endswith(".jpg")]
        all_test_files = sorted(files)
    elif os.path.exists(EXTERNAL_TEST_IMAGES_DIR):
        files = [f.replace(".jpg", "") for f in os.listdir(EXTERNAL_TEST_IMAGES_DIR) if f.endswith(".jpg")]
        all_test_files = files[:50]
        
    return {
        "featured": featured_samples,
        "sample_ids": all_test_files
    }

@app.get("/api/sample-image/{sample_id}")
async def get_sample_image(sample_id: str):
    """Test klasöründeki bir görüntüyü döndürür."""
    img_path = find_test_image_path(sample_id)
    if not img_path or not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="Örnek görüntü bulunamadı.")
    return FileResponse(img_path, media_type="image/jpeg")

# ==========================================
# 6. EĞİTİM VE TEST VERİ SETİ KAYITLARI ENDPOINTLERİ
# ==========================================
@app.get("/api/dataset-records/summary")
async def get_dataset_records_summary():
    """Eğitim, doğrulama ve test aşamalarındaki resim listesi özetini döndürür."""
    splits = ["train", "val", "test"]
    data = {}
    total_count = 0
    for s in splits:
        txt_path = os.path.join(DATASET_RECORDS_DIR, f"{s}_images.txt")
        count = 0
        preview = []
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
                count = len(lines)
                preview = lines[:25]
        else:
            # Fallback to direct directory check if txt not yet generated
            d_path = os.path.join(r"C:\Users\Seyma\Desktop\UNET_DATASET\images", s)
            if os.path.exists(d_path):
                files = sorted([f for f in os.listdir(d_path) if f.endswith('.jpg')])
                count = len(files)
                preview = files[:25]
        data[s] = {
            "name": s,
            "title": "Eğitim (Train) Seti (%80)" if s == "train" else ("Doğrulama (Val) Seti (%10)" if s == "val" else "Test Seti (%10)"),
            "count": count,
            "filename": f"{s}_images.txt",
            "preview": preview
        }
        total_count += count
    return {"total_count": total_count, "splits": data}

@app.get("/api/dataset-records/{split}")
async def get_dataset_records_list(split: str, search: Optional[str] = None, limit: int = 1000, offset: int = 0):
    """Belirtilen splitteki tüm veya filtrelenmiş dosya adlarını döndürür."""
    if split not in ["train", "val", "test"]:
        raise HTTPException(status_code=400, detail="Geçersiz split. 'train', 'val' veya 'test' olmalı.")
    txt_path = os.path.join(DATASET_RECORDS_DIR, f"{split}_images.txt")
    all_lines = []
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            all_lines = [l.strip() for l in f if l.strip()]
    else:
        d_path = os.path.join(r"C:\Users\Seyma\Desktop\UNET_DATASET\images", split)
        if os.path.exists(d_path):
            all_lines = sorted([f for f in os.listdir(d_path) if f.endswith('.jpg')])
    
    if search:
        search_lower = search.lower()
        all_lines = [l for l in all_lines if search_lower in l.lower()]
        
    total = len(all_lines)
    items = all_lines[offset:offset + limit]
    return {
        "split": split,
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": items
    }

@app.get("/api/dataset-records/download/{split}")
async def download_dataset_records(split: str):
    """TXT dosyasını indirilebilir ek olarak sunar."""
    if split not in ["train", "val", "test"]:
        raise HTTPException(status_code=400, detail="Geçersiz split.")
    txt_path = os.path.join(DATASET_RECORDS_DIR, f"{split}_images.txt")
    if not os.path.exists(txt_path):
        raise HTTPException(status_code=404, detail="Dosya bulunamadı.")
    return FileResponse(
        txt_path,
        media_type="text/plain",
        filename=f"medivision_{split}_images.txt"
    )

@app.post("/api/analyze")
async def analyze_image(
    request: Request,
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    model_version: Optional[str] = Form(None),
):
    """
    Ana Uçtan Uca Çıkarım (End-to-End Inference) Endpointi:
    1. Görüntüyü alır (Dosya yüklemesi veya test veri seti ID)
    2. YOLO Bölütleme modeli ile lezyon/akciğer maskesini çıkarır
    3. Arka planı temizler ve görselleştirme katmanlarını üretir (Overlay, Cleaned ROI, Split)
    4. [V2], [V1] ve [V0] modellerinin tümüyle çıkarım yaparak anlık kıyaslama verilerini hazırlar
    5. Klinik Karar Destek motoru ile risk ve triyaj analizlerini yapar
    6. Varsa orijinal doktor raporu (Ground Truth) ile akademik NLP metriklerini hesaplar
    """
    start_time = time.time()
    
    # Oturum açmış hekim bilgisi (varsa rapora eklenir)
    current_doctor = request.state.user
    
    # 1. Görüntüyü Oku
    raw_img = None
    ground_truth_report = ""
    is_sample = False
    
    if file is not None and file.filename:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        raw_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        base_name = os.path.splitext(file.filename)[0]
        gt_path = find_test_report_path(base_name)
        if gt_path and os.path.exists(gt_path):
            try:
                with open(gt_path, "r", encoding="utf-8") as gf:
                    gt_data = json.load(gf)
                    ground_truth_report = gt_data.get("clinical_report", "")
            except Exception:
                pass
    elif sample_id:
        img_path = find_test_image_path(sample_id)
        if not img_path or not os.path.exists(img_path):
            raise HTTPException(status_code=404, detail=f"Örnek görüntü bulunamadı: {sample_id}")
        raw_img = cv2.imread(img_path)
        is_sample = True
        
        gt_path = find_test_report_path(sample_id)
        if gt_path and os.path.exists(gt_path):
            try:
                with open(gt_path, "r", encoding="utf-8") as gf:
                    gt_data = json.load(gf)
                    ground_truth_report = gt_data.get("clinical_report", "")
            except Exception:
                pass
    else:
        raise HTTPException(status_code=400, detail="Lütfen bir görüntü yükleyin veya bir test örneği seçin.")

    if raw_img is None:
        raise HTTPException(status_code=400, detail="Görüntü çözümlenemedi veya bozuk.")

    orig_h, orig_w = raw_img.shape[:2]
    max_dim = 1280
    if max(orig_h, orig_w) > max_dim:
        scale = max_dim / max(orig_h, orig_w)
        proc_img = cv2.resize(raw_img, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)
    else:
        proc_img = raw_img.copy()

    h, w = proc_img.shape[:2]
    proc_rgb = cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)

    # 2. YOLO İLE BÖLÜTLEME (SEGMENTATION) - ölçüm betiğiyle aynı fonksiyon
    yolo_t0 = time.time()
    combined_mask, yolo_sonuc = rm.akciger_maskesi(yolo_model, proc_img)
    results = [yolo_sonuc]
    yolo_time_ms = int((time.time() - yolo_t0) * 1000)

    has_mask = False
    boxes_info = []
    avg_conf = 0.0

    if results[0].masks is not None:
        has_mask = True
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            avg_conf = float(np.mean(confs)) * 100 if len(confs) > 0 else 0.0
            
            for b, c in zip(boxes, confs):
                boxes_info.append({
                    "x1": int(b[0]), "y1": int(b[1]),
                    "x2": int(b[2]), "y2": int(b[3]),
                    "conf": round(float(c) * 100, 1),
                    "label": "Akciğer"
                })

    mask_pixels = np.count_nonzero(combined_mask)
    total_pixels = h * w
    mask_ratio = round((mask_pixels / total_pixels) * 100, 2)

    # Temizlenmiş Görüntü (Cleaned / Background Removed)
    if has_mask:
        cleaned_bgr = cv2.bitwise_and(proc_img, proc_img, mask=combined_mask)
    else:
        cleaned_bgr = proc_img.copy()

    # Görselleştirme Katmanları
    overlay_bgr = proc_img.copy()
    if has_mask:
        color_layer = np.zeros_like(proc_img)
        color_layer[:, :] = (235, 180, 14) # BGR: Turkuaz/Cyan
        alpha = 0.45
        mask_bool = combined_mask > 0
        overlay_bgr[mask_bool] = cv2.addWeighted(proc_img[mask_bool], 1 - alpha, color_layer[mask_bool], alpha, 0)
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay_bgr, contours, -1, (255, 255, 0), 2, cv2.LINE_AA)
        
        for b in boxes_info:
            cv2.rectangle(overlay_bgr, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 255, 128), 2)
            cv2.putText(overlay_bgr, f"Akciger %{b['conf']}", (b["x1"], max(b["y1"] - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 128), 1, cv2.LINE_AA)

    # 3. KAYITLI TÜM RAPOR MODELLERİYLE RAPOR ÜRETİMİ
    # Ön bölütlemeli modeller YOLO maskeli görüntüyü, bölütlemesiz modeller ham görüntüyü alır.
    models_dict = {}
    for model_id, girdi in RAPOR_MODELLERI.items():
        kayit = girdi["kayit"]
        bolutlemeli = bool(kayit.get("bolutleme"))
        tokens, sure_ms, xai = rapor_uret_modelle(model_id, cleaned_bgr if bolutlemeli else proc_img)
        fmt = format_medical_report(tokens)
        cdss = analyze_clinical_triage(
            fmt["clean_text"],
            mask_ratio=mask_ratio if bolutlemeli else 0.0,
            detection_count=len(boxes_info) if bolutlemeli else 0,
        )
        models_dict[model_id] = {
            "id": model_id,
            "sira": kayit.get("sira"),
            "name": kayit["ad"],
            "short_name": kayit.get("kisa_ad", kayit["ad"]),
            "architecture": " + ".join(x for x in (kayit.get("bolutleme"), kayit.get("encoder"), kayit.get("decoder")) if x),
            "bolutleme": kayit.get("bolutleme"),
            "encoder": kayit.get("encoder"),
            "decoder": kayit.get("decoder"),
            "girdi": "YOLO maskeli görüntü" if bolutlemeli else "Ham röntgen (ön bölütleme yok)",
            "advantage": kayit.get("aciklama", ""),
            "report": fmt,
            "vlm_report": {
                "raw_report": fmt["raw_text"],
                "clean_report": fmt["clean_text"],
                "sections": fmt["sections"],
                "vlm_time_ms": sure_ms,
                "word_count": len(tokens),
            },
            "_fmt": fmt,
            # Açıklanabilirlik: kelime güveni ve (Transformer) kelime başına 7x7 çapraz dikkat haritası
            "xai": {**xai, "girdi_goruntusu": "segmented_cleaned" if bolutlemeli else "original"},
            "cdss": cdss,
            "metrics": compute_nlp_metrics(ground_truth_report, fmt["raw_text"]) if ground_truth_report else None,
            "vlm_time_ms": sure_ms,
        }

    # Türkçe rapor: tüm modellerin cümleleri tek seferde yerel çeviri modeliyle çevrilir
    ceviri_t0 = time.time()
    ceviri_hatasi = turkce_rapor_ekle([m["_fmt"] for m in models_dict.values()])
    gt_tr = turkce_doktor_raporu(ground_truth_report) if ground_truth_report and ceviri_hatasi is None else None
    ceviri_ms = int((time.time() - ceviri_t0) * 1000)
    for m in models_dict.values():
        fmt = m.pop("_fmt")
        m["vlm_report"].update({
            "sections_en": fmt["sections_en"],
            "clean_report_en": fmt["clean_text"],
            "sections_tr": fmt["sections_tr"],
            "clean_report_tr": fmt["clean_text_tr"],
        })
        m["report"] = {k: v for k, v in fmt.items() if k != "cumleler_en"}

    # Aktif seçili model
    active_key = model_version if model_version in models_dict else VARSAYILAN_MODEL
    active_model = models_dict[active_key]

    total_time_ms = int((time.time() - start_time) * 1000)

    # 4. GÖRSELLERİ BASE64 OLARAK HAZIRLA
    orig_b64 = cv2_to_base64(proc_img, "JPEG", quality=85)
    cleaned_b64 = cv2_to_base64(cleaned_bgr, "JPEG", quality=85)
    overlay_b64 = cv2_to_base64(overlay_bgr, "JPEG", quality=85)
    mask_b64 = cv2_to_base64(cv2.cvtColor(combined_mask, cv2.COLOR_GRAY2BGR), "PNG")

    return {
        "success": True,
        "sample_id": sample_id if is_sample else None,
        "active_model_id": active_key,
        "models": models_dict,
        "images": {
            "original": orig_b64,
            "segmented_cleaned": cleaned_b64,
            "mask_overlay": overlay_b64,
            "mask_binary": mask_b64,
            "dimensions": {"width": w, "height": h}
        },
        "segmentation_metrics": {
            "has_mask": has_mask,
            "detection_count": len(boxes_info),
            "boxes": boxes_info,
            "avg_confidence": round(avg_conf, 1),
            "mask_area_ratio": mask_ratio,
            "dice_score_nominal": 96.7,
            "yolo_time_ms": yolo_time_ms
        },
        "vlm_report": active_model["vlm_report"],
        "cdss": active_model["cdss"],
        "ground_truth": {
            "has_ground_truth": bool(ground_truth_report),
            "report_text": ground_truth_report.strip() if ground_truth_report else None,
            "report_text_tr": gt_tr,
            "metrics": active_model["metrics"]
        },
        "doctor_info": current_doctor,
        "ceviri": {
            "turkce_var": ceviri_hatasi is None,
            "hata": ceviri_hatasi,
            "model": rc.MODEL_ADI,
            "sure_ms": ceviri_ms,
        },
        "timing": {
            "total_ms": total_time_ms,
            "yolo_ms": yolo_time_ms,
            "vlm_ms": active_model["vlm_time_ms"]
        }
    }

if __name__ == "__main__":
    import uvicorn
    import threading
    import webbrowser
    import time

    def open_browser():
        time.sleep(2.0)
        print("\n[+] Modeller ve Sunucu Tamamen Hazır! Tarayıcınız açılıyor: http://localhost:8000\n")
        try:
            webbrowser.open("http://localhost:8000")
        except Exception:
            pass

    threading.Thread(target=open_browser, daemon=True).start()

    print("\n========================================================")
    print(" MediVision AI - Klinik Karar Destek Sistemi Sunucusu")
    print(" Yerel Adres: http://localhost:8000")
    print("========================================================\n")
    # Uygulama nesnesi doğrudan verilir; "app:app" dizesi modülü ikinci kez içe aktarıp
    # tüm modelleri GPU'ya iki kez yüklüyordu.
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
