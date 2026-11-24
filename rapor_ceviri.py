"""
Rapor metni için yerel (çevrimdışı) İngilizce -> Türkçe çeviri.

- Model: Helsinki-NLP/opus-mt-tc-big-en-tr (MarianMT). İlk kullanımda bir kez indirilir,
  sonra internet gerektirmez; rapor metni hiçbir dış servise gönderilmez.
- Rapor modelleri noktalama üretmediği için (sözlükte noktalama yok) metin önce kural
  tabanlı olarak cümlelere bölünür, kısaltmalar açılır; çeviriden sonra tıbbi terim
  düzeltmeleri uygulanır. Cümleler tek tek çevrildiği için anlam kayması azalır.
- Aynı cümle tekrar çevrilmez (bellek içi önbellek).
"""
import re
import threading
from typing import Dict, List

MODEL_ADI = "Helsinki-NLP/opus-mt-tc-big-en-tr"

# --------------------------------------------------------------- cümle bölme
# Rapor cümlelerinin tipik başlangıçları (MIMIC-CXR üslubu)
_CUMLE_BASI = [
    "there is", "there are", "there has been", "there may be", "heart size", "the heart", "the lungs",
    "lungs are", "lung volumes", "the cardiac", "cardiac silhouette", "the cardiomediastinal",
    "cardiomediastinal", "the mediastinal", "mediastinal", "the hilar", "hilar", "the pulmonary",
    "pulmonary vascularity", "pulmonary vasculature", "no acute", "no focal", "no pleural", "no pneumothorax",
    "no evidence", "no definite", "no large", "no significant", "no new", "no displaced", "no free",
    "the patient", "patient is", "compared to", "compared with", "in comparison", "as compared",
    "since the prior", "since prior", "unchanged", "again seen", "again noted", "the left", "the right",
    "left sided", "right sided", "left pleural", "right pleural", "bilateral", "mild", "moderate",
    "small", "large", "a left", "a right", "an et", "et tube", "endotracheal tube", "ng tube",
    "enteric tube", "nasogastric tube", "a nasogastric", "a picc", "right picc", "left picc",
    "picc line", "the picc", "a pacemaker", "pacemaker", "left sided pacer", "median sternotomy",
    "sternotomy wires", "the osseous", "osseous structures", "bony structures", "the bony", "there are no", "visualized osseous",
    "the visualized", "the trachea", "the aorta", "atherosclerotic", "the stomach", "the tip",
    "tip of", "low lung volumes", "lungs are clear", "the right lung", "the left lung",
    "the remainder", "otherwise", "overall", "findings are", "these findings", "this may",
    "this could", "this is", "findings may", "findings could", "recommend", "clinical correlation",
    "consider", "followup", "follow up", "the size of", "size of the",
]
_CUMLE_BASI = sorted({c for c in _CUMLE_BASI}, key=len, reverse=True)
# Bu kelimelerden sonra gelen ifade cümle başı sayılmaz (ör. "of the heart", "with no")
_BAGLAC_ONCESI = {
    "of", "in", "at", "to", "with", "from", "on", "by", "and", "or", "for", "within", "into", "over",
    "through", "is", "are", "was", "were", "be", "been", "than", "along", "about", "since", "between",
    "beyond", "a", "an", "the", "without", "as", "which", "that", "but", "both", "its", "their",
    "not", "very", "more", "less", "slightly", "mildly", "now", "also", "projects", "overlying",
    "near", "involving", "including", "likely", "may", "could", "probably", "possibly",
    "sided", "right", "left", "bilateral", "has", "have", "had", "evaluate", "assess",
}

# Bölüm anahtar kelimeleri (format_medical_report ile aynı)
BOLUMLER = ["examination", "indication", "technique", "comparison", "findings", "impression"]

# --------------------------------------------------------------- kısaltmalar (çeviri öncesi, İngilizce)
_KISALTMA = [
    (r"\bfinal report\b", ""),
    (r"\bis s p\b", "has undergone"),
    (r"\bis status post\b", "has undergone"),
    (r"\bs p\b", "after"),
    (r"\bstatus post\b", "after"),
    (r"\bptx\b", "pneumothorax"),
    (r"\bpna\b", "pneumonia"),
    (r"\bchf\b", "congestive heart failure"),
    (r"\bsob\b", "shortness of breath"),
    (r"\bdoe\b", "dyspnea on exertion"),
    (r"\bcp\b", "chest pain"),
    (r"\beval\b", "evaluation"),
    (r"\bet tube\b", "endotracheal tube"),
    (r"\bng tube\b", "nasogastric tube"),
    (r"\bog tube\b", "orogastric tube"),
    (r"\bpicc\b", "PICC"),
    (r"\bij\b", "internal jugular"),
    (r"\bsvc\b", "superior vena cava"),
    (r"\bcabg\b", "coronary artery bypass grafting"),
    (r"\bavr\b", "aortic valve replacement"),
    (r"\bmvr\b", "mitral valve replacement"),
    (r"\btvr\b", "tricuspid valve replacement"),
    (r"\bvats\b", "video-assisted thoracoscopic surgery"),
    (r"\bcopd\b", "COPD"),
    (r"\bicd\b", "ICD"),
    (r"\bpa and lat\b", "PA and lateral"),
    (r"\bpa and lateral\b", "PA and lateral"),
    (r"\bportable ap\b", "portable AP"),
    (r"\bpa\b", "PA"),
    (r"\bap\b", "AP"),
    (r"\blat\b", "lateral"),
    (r"\bhistory f\b", "history: female patient"),
    (r"\bhistory m\b", "history: male patient"),
    (r"^f with\b", "female patient with"),
    (r"^m with\b", "male patient with"),
    (r"\b(\d+ ?)?f with\b", "female patient with"),
    (r"\b(\d+ ?)?m with\b", "male patient with"),
    (r"\byear old\b", "year-old"),
    (r"\bleads\b", "pacing wires"),
    (r"\bpacer\b", "pacemaker"),
    (r"\bosseous\b", "bony"),
    (r"\bcomparison none\b", "comparison: none"),
]

# --------------------------------------------------------------- çeviri sonrası düzeltmeler (Türkçe)
_DUZELTME = [
    (r"\bfıçılar\b", "VATS"),
    (r"\bkurşun(lar|ları|larla)?\b", "pil elektrot\\1"),
    (r"\bvaskülatür\b", "damarlanma"),
    (r"\bvasküleritesi\b", "damarlanması"),
    (r"\bplevral aralık\b", "plevral efüzyon"),
    (r"\bkardiyomediastinal siluet\b", "kardiyomediastinal gölge"),
    (r"\bkalp silüeti\b", "kalp gölgesi"),
    (r"\bkardiyak siluet\b", "kalp gölgesi"),
    (r"\bakciğerler açıktır\b", "akciğerler temizdir"),
    (r"\bakciğerler açık\b", "akciğerler temiz"),
    (r"\bakciğer net\b", "akciğer temiz"),
    (r"\bmuayene\b", "tetkik"),
    (r"\bPA ve yanal\b", "PA ve lateral"),
    (r"\bosseous yapı", "kemik yapı"),
    (r"\bosseous\b", "kemik"),
    (r"\bkayda değer değildir\b", "olağandır"),
    (r"\bkayda değer değil\b", "olağan"),
    (r"\byanal grafi\b", "lateral grafi"),
    (r"\bkardiyo-?medi?y?astinal sil[uü]eti\b", "kardiyomediastinal gölgesi"),
    (r"\bkardiyo-?medi?y?astinal sil[uü]et\b", "kardiyomediastinal gölge"),
    (r"\b(kardiyak|kalp) sil[uü]etinin\b", "kalp gölgesinin"),
    (r"\b(kardiyak|kalp) sil[uü]etin\b", "kalp gölgesinin"),
    (r"\b(kardiyak|kalp) sil[uü]eti\b", "kalp gölgesi"),
    (r"\b(kardiyak|kalp) sil[uü]et\b", "kalp gölgesi"),
    (r"\bmediastinal sil[uü]etler\b", "mediastinal gölgeler"),
    (r"\bsil[uü]etler\b", "gölgeler"),
    (r"\bönemli bir aralık değişimi\b", "ara dönemde önemli bir değişiklik"),
    (r"\baralık değişimi\b", "ara dönem değişikliği"),
    (r"\b(kardiyopulmoner|intratorasik|intrathorasik) (işlem|süreç)\b", r"\1 patoloji"),
    (r"\bbony\b", "kemik"),
    (r"\byanal görünümleri\b", "lateral grafileri"),
    (r"\byanal görüntüleri\b", "lateral grafileri"),
    (r"\byanal görünüm\b", "lateral grafi"),
    (r"\bönceki çalışma\b", "önceki tetkik"),
    (r"\bçalışma ile karşılaştırıldığında\b", "önceki tetkik ile karşılaştırıldığında"),
    (r"\bçalışmasıyla karşılaştırıldığında\b", "önceki tetkik ile karşılaştırıldığında"),
    (r"\bpacing tel(ler)?i\b", "pil elektrotları"),
    (r"\baçık pulmoner ödem\b", "belirgin pulmoner ödem"),
    (r"\bPICC hattının\b", "PICC kateterinin"),
    (r"\bPICC hattı\b", "PICC kateteri"),
    # "right" -> "doğru" hatası: anatomik terimden önce "sağ" olmalı
    (r"\bdoğru (?=(pnömotoraks|akciğer|plevral|hemitoraks|üst|alt|orta|taraf|atriyum|ventrikül|kalp|hiler|"
     r"diyafram|hemidiyafram|kostofrenik|apikal|apeks|bazal|lob|efüzyon|PICC|iç|subklavyen|juguler|omuz|kaburga|"
     r"perihiler|paratrakeal|retrokardiyak|meme|toraks|yan|kalça|bronş|ana|internal))", "sağ "),
    (r"\bpnömotoraks çözüldü\b", "pnömotoraks gerilemiştir"),
    (r"\bçözüldü\b", "geriledi"),
    (r"\bkararlıdır\b", "stabildir"),
    (r"\bkararlı\b", "stabil"),
    (r"\bdüşük superior vena kava'?da\b", "superior vena kavanın alt kesiminde"),
    (r"\borta superior vena kava(sı)?nda\b", "superior vena kavanın orta kesiminde"),
]


def _cumlelere_bol(metin: str) -> List[str]:
    kelimeler = metin.split()
    if not kelimeler:
        return []
    cumleler, mevcut = [], []
    i = 0
    while i < len(kelimeler):
        kalan = " ".join(kelimeler[i:i + 4])
        bas = next((c for c in _CUMLE_BASI if kalan == c or kalan.startswith(c + " ")), None)
        onceki = mevcut[-1] if mevcut else None
        if bas and mevcut and onceki not in _BAGLAC_ONCESI and len(mevcut) >= 3:
            cumleler.append(" ".join(mevcut))
            mevcut = []
        mevcut.append(kelimeler[i])
        i += 1
    if mevcut:
        cumleler.append(" ".join(mevcut))
    return cumleler


def _kisaltmalari_ac(cumle: str) -> str:
    for desen, yerine in _KISALTMA:
        cumle = re.sub(desen, yerine, cumle)
    return re.sub(r"\s+", " ", cumle).strip()


def _duzelt(metin: str) -> str:
    for desen, yerine in _DUZELTME:
        metin = re.sub(desen, yerine, metin, flags=re.IGNORECASE)
    metin = re.sub(r"\s+", " ", metin).strip()
    return metin[:1].upper() + metin[1:] if metin else metin


def ingilizce_cumleler(bolum_metni: str) -> List[str]:
    """Noktalamasız model çıktısını okunur İngilizce cümlelere çevirir (büyük harf + nokta)."""
    sonuc = []
    for c in _cumlelere_bol(bolum_metni):
        c = _kisaltmalari_ac(c)
        if c:
            sonuc.append(c[0].upper() + c[1:] + ("" if c.endswith((".", ":")) else "."))
    return sonuc


# --------------------------------------------------------------- serbest metin (veri setindeki doktor raporu)
_GT_BASLIKLAR = {
    "FINAL REPORT": None,  # başlık olarak gösterilmez
    "EXAMINATION": "TETKİK", "INDICATION": "KLİNİK ENDİKASYON", "HISTORY": "ÖYKÜ",
    "CLINICAL HISTORY": "KLİNİK ÖYKÜ", "REASON FOR EXAMINATION": "TETKİK NEDENİ", "REASON FOR EXAM": "TETKİK NEDENİ",
    "TECHNIQUE": "TEKNİK", "COMPARISON": "KARŞILAŞTIRMA", "FINDINGS": "RADYOLOJİK BULGULAR",
    "IMPRESSION": "SONUÇ VE İZLENİM", "RECOMMENDATION(S)": "ÖNERİLER", "RECOMMENDATIONS": "ÖNERİLER",
    "RECOMMENDATION": "ÖNERİ", "NOTIFICATION": "BİLDİRİM", "WET READ": "ÖN DEĞERLENDİRME",
}
_GT_BASLIK_RE = re.compile(r"\b(" + "|".join(re.escape(b) for b in sorted(_GT_BASLIKLAR, key=len, reverse=True)) + r")\b\s*:?")
_GT_KISALTMA = [
    (r"\bs/p\b", "status post"), (r"\bh/o\b", "history of"), (r"\bc/o\b", "complaining of"),
    (r"\bw/\s*", "with "), (r"\bPTX\b", "pneumothorax"), (r"\bPNA\b", "pneumonia"), (r"\bCHF\b", "congestive heart failure"),
    (r"\bSOB\b", "shortness of breath"), (r"\bRUL\b", "right upper lobe"), (r"\bRML\b", "right middle lobe"),
    (r"\bRLL\b", "right lower lobe"), (r"\bLUL\b", "left upper lobe"), (r"\bLLL\b", "left lower lobe"),
    (r"\bVATS\b", "video-assisted thoracoscopic surgery"), (r"\bETT\b", "endotracheal tube"),
    (r"\bNGT?\b", "nasogastric tube"), (r"\bIJ\b", "internal jugular"), (r"\bSVC\b", "superior vena cava"),
    (r"\bR\b", "right"), (r"\bL\b", "left"), (r"//", ":"),
]


def serbest_rapor_bolumleri(metin: str):
    """Noktalamalı doktor raporunu [(ingilizce_baslik, türkçe_baslik, [cümleler]), ...] olarak böler."""
    metin = re.sub(r"\s+", " ", metin or "").strip()
    parcalar, son, baslik = [], 0, None
    for m in _GT_BASLIK_RE.finditer(metin):
        if m.start() > son or baslik is not None:
            parcalar.append((baslik, metin[son:m.start()]))
        baslik, son = m.group(1), m.end()
    parcalar.append((baslik, metin[son:]))
    sonuc = []
    for b, govde in parcalar:
        govde = govde.strip()
        if not govde and (b is None or _GT_BASLIKLAR.get(b) is None):
            continue
        for desen, yerine in _GT_KISALTMA:
            govde = re.sub(desen, yerine, govde)
        cumleler = []
        for c in re.split(r"(?<=[.!?])\s+", govde):
            c = c.strip()
            if not c:
                continue
            if c.isupper():  # "CHEST (PA AND LAT)" gibi tamamı büyük harf satırlar çevrilmiyordu
                c = re.sub(r"\blat\b", "lateral", c.lower())
                c = re.sub(r"\b(pa|ap)\b", lambda m: m.group(1).upper(), c)
                c = c[:1].upper() + c[1:]
            cumleler.append(c)
        sonuc.append((b, _GT_BASLIKLAR.get(b) if b else None, cumleler))
    return sonuc


class Cevirmen:
    """Tembel yüklenen, iş parçacığı güvenli MarianMT çevirmeni."""

    def __init__(self, cihaz=None):
        self._cihaz = cihaz
        self._model = None
        self._tok = None
        self._kilit = threading.Lock()
        self._onbellek: Dict[str, str] = {}
        self.hata = None

    def _yukle(self):
        if self._model is not None or self.hata:
            return
        try:
            import torch
            from transformers import MarianMTModel, MarianTokenizer
            cihaz = self._cihaz or ("cuda" if torch.cuda.is_available() else "cpu")
            try:  # önce yerel kopya (internete bağlanmadan)
                self._tok = MarianTokenizer.from_pretrained(MODEL_ADI, local_files_only=True)
                self._model = MarianMTModel.from_pretrained(MODEL_ADI, local_files_only=True)
            except OSError:  # ilk kullanım: bir kez indir
                print(f"[*] Çeviri modeli indiriliyor (bir kez, ~1 GB): {MODEL_ADI}")
                self._tok = MarianTokenizer.from_pretrained(MODEL_ADI)
                self._model = MarianMTModel.from_pretrained(MODEL_ADI)
            self._model = self._model.to(cihaz).eval()
            self._cihaz = cihaz
            print(f"[+] Çeviri modeli yüklendi: {MODEL_ADI} ({cihaz})")
        except Exception as e:  # kütüphane/model yoksa uygulama çalışmaya devam eder
            self.hata = f"{type(e).__name__}: {e}"
            print(f"[!] Çeviri modeli yüklenemedi, Türkçe rapor devre dışı: {self.hata}")

    @property
    def hazir(self) -> bool:
        with self._kilit:
            self._yukle()
        return self._model is not None

    def cevir(self, cumleler: List[str]) -> List[str]:
        """İngilizce cümle listesini Türkçeye çevirir (önbellekli, tek toplu çağrı)."""
        if not cumleler:
            return []
        with self._kilit:
            self._yukle()
            if self._model is None:
                raise RuntimeError(self.hata or "Çeviri modeli yok")
            import torch
            eksik = list(dict.fromkeys(c for c in cumleler if c not in self._onbellek))
            for i in range(0, len(eksik), 32):
                parca = eksik[i:i + 32]
                girdi = self._tok(parca, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self._cihaz)
                with torch.no_grad():
                    cikti = self._model.generate(**girdi, num_beams=4, max_length=256)
                for en, tr in zip(parca, self._tok.batch_decode(cikti, skip_special_tokens=True)):
                    self._onbellek[en] = _duzelt(tr.strip())
            return [self._onbellek[c] for c in cumleler]
