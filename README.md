# MediVision AI - Göğüs Radyolojisi & Klinik Karar Destek Sistemi (CDSS)

MediVision AI; derin öğrenme tabanlı bölütleme (YOLOv11-seg) ile görme-dil modelini (DenseNet-121 Encoder + 8-Başlıklı Transformer Decoder) bir araya getiren, toraks röntgenlerinden hekim onayına hazır yapılandırılmış radyoloji raporları üreten ve klinik karar destek (CDSS) triyaj analizi sunan akademik bir yapay zeka platformudur.

---

## 🔐 1. Güvenli Giriş Modülü (Authentication)

Klinik karar destek sistemlerinde hasta mahremiyeti ve tıbbi veri güvenliği esastır. Bu doğrultuda sisteme parola doğrulamalı, oturum yönetimli güvenli giriş ve kayıt paneli entegre edilmiştir.

### Güvenlik Mimarisi:
* **Sunucu tarafı yetkilendirme:** `/api/` altındaki tüm uç noktalar (analiz, örnek görüntüler, veri seti kayıtları, deney günlüğü) geçerli bir oturum olmadan **401** döndürür. Giriş paneli yalnızca arayüz değildir; kontrol sunucuda yapılır.
* **Parola saklama:** **PBKDF2-HMAC-SHA256**, 600.000 iterasyon ve kullanıcıya özel 128-bit tuz. Eski (100.000 iterasyonlu) kayıtlar ilk başarılı girişte otomatik olarak güçlendirilir. Parolalar asla düz metin saklanmaz.
* **Parola politikası:** En az 8 karakter, en az bir harf ve bir rakam; kullanıcı adını içeremez.
* **Oturum yönetimi:** Rastgele 256-bit token, tarayıcıda **HttpOnly + SameSite=Strict** çerezde tutulur (JavaScript erişemez, başka sitelerden gönderilemez). Veritabanında yalnızca token'ın SHA-256 özeti saklanır. Oturum süresi 12 saat, "Beni hatırla" ile 7 gündür.
* **Kaba kuvvet koruması:** Aynı hesap için 5 hatalı denemeden sonra 15 dakika kilitleme (IP başına ayrıca sınır).
* **Varsayılan hesap yoktur:** Kodda sabit kullanıcı/parola bulunmaz; herkes **"Kayıt Ol"** sekmesinden yalnızca kullanıcı adı ve parola belirleyerek hesap oluşturur. Eski sürümlerde herkese açık yazılmış demo parolalarını kullanan hesaplar başlangıçta otomatik olarak devre dışı bırakılır.
* **Veritabanı:** Yerel **SQLite** (`medivision_users.db`, `.gitignore` ile depo dışında).

### Yayına alırken
* HTTPS arkasında çalıştırırken `MEDIVISION_SECURE_COOKIE=1` ortam değişkenini ayarlayın (çerez yalnızca HTTPS üzerinden gönderilir).
* Farklı bir adresten erişilecekse izin verilen kaynakları `MEDIVISION_ALLOWED_ORIGINS` ile belirtin (ör. `https://medivision.ornek.edu.tr`).

---

## 🧠 2. Sistem Mimarisi & Bileşenler

```
+-----------------------------------------------------------------------------------------+
|                                    MEDIVISION AI PIPELINE                               |
+-----------------------------------------------------------------------------------------+
|                                                                                         |
|  [PA Grafi] ---> [YOLOv11-seg] ---> Akciğer İzolasyonu (%96.7 Dice)                    |
|                        |                                                                |
|                        v                                                                |
|             [Arka Plan Gürültüsü Filtrelendi: Kemik & Yumuşak Doku Elendi]              |
|                        |                                                                |
|                        v                                                                |
|            [DenseNet-121 Encoder] ---> 49 Uzamsal Bölge Öznitelik Haritası (7x7x1024)   |
|                        |                                                                |
|                        v                                                                |
|       [8-Head Transformer Decoder] <--- Çapraz Dikkat (Cross-Attention Mekanizması)     |
|                        |                                                                |
|                        +---> [Yapılandırılmış Rapor: Tetkik, Endikasyon, Bulgular, Sonuç]|
|                        +---> [CDSS Triyaj: Aciliyet Seviyesi, Etiketler, ICD-10]        |
|                                                                                         |
+-----------------------------------------------------------------------------------------+
```

---

## 📊 3. Modeller ve Ölçülmüş Kıyaslama

Kıyaslanan 16 rapor modeli `model_kayitlari.json` dosyasında tanımlıdır; web arayüzündeki model seçici ve **"Tüm Metrikleri Kıyasla"** paneli bu listeden beslenir. Tüm sayılar `degerlendir_rapor_modelleri.py` ile ölçülüp `model_sonuclari.json` dosyasına yazılır; elle girilmiş değer yoktur. En iyi epok, test kümesine bakılmadan **doğrulama kaybına** göre seçilmiştir (`best.pth`).

**Ön bölütleme (YOLO11n-seg, ham röntgen):** Dice %96.68 · IoU %93.92 · mAP50 %98.61

**Rapor modelleri — 2.354 test röntgeni** (BLEU corpus düzeyinde, ROUGE F1 ortalaması; BLEU-4'e göre sıralı):

| Model | YOLO | Eğitim | BLEU-1 | BLEU-4 | ROUGE-1 | ROUGE-L | Benzersiz rapor (%) | En iyi epok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin-T + Transformer [v2]** (önerilen) | ❌ | V2 | 31.43 | 11.62 | 41.41 | 31.38 | 83.9 | 45/50 |
| VGG19 + Transformer [v2] | ❌ | V2 | 30.30 | 11.20 | 40.53 | 30.91 | 86.4 | 23/31 |
| DenseNet-121 + Transformer | ❌ | V1 | 30.76 | 11.08 | 39.76 | 30.07 | 88.5 | 14/50 |
| DenseNet-121 (ImageNet) + Transformer [v2] | ❌ | V2 | 31.04 | 11.05 | 40.71 | 30.70 | 91.0 | 23/27 |
| U-Net kodlayıcısı (ResNet-34) + Transformer [v2] | ❌ | V2 | 29.96 | 11.02 | 40.40 | 30.73 | 85.3 | 19/34 |
| ResNet-101 + Transformer [v2] | ❌ | V2 | 29.67 | 10.62 | 40.37 | 30.60 | 93.5 | 20/28 |
| DenseNet-121 (CheXpert) + Transformer [v2] | ❌ | V2 | 28.50 | 10.28 | 39.10 | 29.70 | 78.5 | 50/50 |
| YOLO + ResNet-101 + Transformer [v2] | ✅ | V2 | 30.56 | 9.98 | 39.05 | 28.98 | 94.0 | 20/28 |
| YOLO + DenseNet-121 + Transformer | ✅ | V1 | 29.44 | 9.88 | 37.23 | 27.85 | 94.3 | 16/50 |
| YOLO + Swin-T + Transformer [v2] | ✅ | V2 | 27.99 | 9.61 | 37.53 | 28.05 | 85.5 | 50/50 |
| YOLO + DenseNet-121 (ImageNet) + Transformer [v2] | ✅ | V2 | 27.29 | 9.54 | 37.75 | 28.70 | 88.6 | 23/31 |
| YOLO + U-Net kodlayıcısı (ResNet-34) + Transformer [v2] | ✅ | V2 | 27.92 | 9.44 | 37.09 | 27.76 | 90.9 | 23/38 |
| ResNet-50 + LSTM | ❌ | V1 | 26.19 | 9.40 | 38.16 | 29.36 | 8.5 | 19/50 |
| YOLO + DenseNet-121 (CheXpert) + Transformer [v2] | ✅ | V2 | 26.83 | 9.40 | 38.28 | 28.89 | 64.7 | 49/50 |
| YOLO + VGG19 + Transformer [v2] | ✅ | V2 | 22.27 | 7.82 | 34.49 | 26.13 | 78.7 | 20/28 |
| YOLO + ResNet-50 + LSTM | ✅ | V1 | 27.10 | 7.71 | 33.47 | 23.27 | 0.2 | 9/50 |

**Bulgular**
* En iyi model **Swin-T + Transformer** (V2 eğitim); arayüzde varsayılan olarak seçilidir.
* YOLO maskesiyle görüntünün kırpılması altı kodlayıcının **tamamında** başarımı düşürmüştür: raporlar kalp, mediasten ve tüp/kateter gibi akciğer dışı bulguları da içerir. YOLO, sistemde hekime görsel açıklama sunmak için kullanılır.
* CheXpert ön eğitimi bu ayarlarda ImageNet'e göre iyileşme sağlamamıştır.
* LSTM modelleri kalıp rapor üretir (benzersiz rapor oranı düşük); BLEU tek başına yanıltıcı olabilir.

### Yeni model eğitme ve ölçme
```bash
python train_rapor_modeli_v2.py --liste            # eğitilebilir modeller
python train_rapor_modeli_v2.py --model swint_tr   # en iyi epok otomatik best.pth
python degerlendir_rapor_modelleri.py              # tüm modeller -> model_sonuclari.json
```
Yeni bir mimari eklemek için `mimariler.py`'ye kodlayıcı, `model_kayitlari.json`'a kayıt eklemek yeterlidir.

### YOLO11-seg Akciğer Bölütleme: Veri Hatası ve Düzeltme

İlk YOLO eğitiminde (`hazirlik.py`) görüntüler, akciğeri **önceden ayrılmış** ve arka planı siyaha boyanmış kopyalardan alınmıştı. Model bu yüzden "siyah zemin üzerindeki parlak bölgeyi" bulmayı öğrendi; ham röntgende ise görüntünün neredeyse tamamını maskeliyordu. Etiketler (akciğer poligonları) doğruydu.

Düzeltme (`hazirlik_yolo_ham.py` → `train_yolo_ham.py`): aynı etiketler ve aynı train/val/test ayrımı korunarak görüntüler **ham röntgenlerle** değiştirildi, model aynı hiperparametrelerle yeniden eğitildi. Değerlendirme (`yolo_dice_ham.py`) 2.354 ham test röntgeninde yapılmıştır:

| Model | Dice | IoU | Ort. Maske Alanı |
| :--- | :---: | :---: | :---: |
| Eski (maskeli görüntülerle eğitilmiş) | %48.8 | %32.7 | %91.9 |
| **Yeni (ham röntgenle eğitilmiş)** | **%96.7** | **%93.9** | %30.4 |

Doğrulama setinde maske mAP50: %98.6, mAP50-95: %92.9 (58 epoch).

---

## 🚀 4. Kurulum ve Çalıştırma

### 1. Gereksinimler
* Python 3.10 – 3.13 (3.14 henüz desteklenmiyor)
* Git
* NVIDIA ekran kartı önerilir; yoksa sistem işlemci (CPU) ile de çalışır, yalnızca analiz daha yavaş olur

### 2. Projeyi Klonlayın
```bash
git clone https://github.com/seymakeser41/MediVision-AI-CDSS.git
cd MediVision-AI-CDSS
```

### 3. Sanal Ortam Oluşturun ve Kütüphaneleri Kurun
Paketlerin bilgisayardaki diğer Python projeleriyle karışmaması için proje klasöründe bir sanal ortam (`.venv`) oluşturun:
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install --upgrade pip
```

**NVIDIA ekran kartı varsa** önce PyTorch'un CUDA sürümünü, ardından diğer paketleri kurun:
```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
> RTX 50xx serisi kartlarda `cu126` yerine `cu128` yazın. Kurulumdan sonra `python -c "import torch; print(torch.cuda.is_available())"` komutu `True` yazmalıdır.

**Ekran kartı yoksa** yalnızca:
```bash
pip install -r requirements.txt
```

> ⚠️ `requirements.txt` dosyasında `+cu118` gibi CUDA etiketli sürümler bulunmaz; bu sürümler normal pip deposunda olmadığı için `No matching distribution found for torchaudio==2.7.1+cu118` gibi hatalara yol açar. Bu hatayı alırsanız depoyu güncelleyin (`git pull`).

### 4. Model Ağırlıklarını İndirin (.pth ve .pt)
GitHub'ın 100 MB dosya sınırı nedeniyle eğitilmiş model dosyaları bu repoda bulunmaz. Ağırlıkları aşağıdaki bağlantıdan indirin (toplam ~1,6 GB):

🔗 **[Model Ağırlıkları (Google Drive)](https://drive.google.com/drive/folders/1tV8YrNpXFPdYoWOnFJzCwPnh625aMW6O?usp=drive_link)**

Drive klasöründeki yapıyı **olduğu gibi** projenin ana dizinine (`app.py` ile aynı yere) kopyalayın:

```
MediVision-AI-CDSS/
├── app.py
├── best.pt                         ← YOLO11n-seg akciğer bölütleme (ham röntgenle eğitilmiş)
└── modeller/
    ├── swint_tr/best.pth           ← önerilen model (Swin-T + Transformer)
    ├── d121_tr/best.pth
    ├── ...                         ← diğer 14 karşılaştırma modeli
    └── yolo_vgg19_tr/best.pth
```

* **En az gerekenler:** `best.pt` ve `modeller/swint_tr/best.pth`. Ağırlığı bulunmayan modeller açılışta atlanır ve kıyaslama panelinde "eğitim bekleniyor" olarak görünür; sistem yine çalışır.
* Model klasör adları `model_kayitlari.json` dosyasındaki `id` değerleriyle aynı olmalıdır.
* Türkçe rapor için kullanılan çeviri modeli (`Helsinki-NLP/opus-mt-tc-big-en-tr`, ~1 GB) ilk çalıştırmada internetten **bir kez** otomatik indirilir; sonrasında çevrimdışı çalışır.

### 5. Sistemi Başlatın
Windows'ta `baslat_web.bat` dosyasına çift tıklayın (proje klasöründeki `.venv` sanal ortamını kendisi bulur) veya sanal ortam etkinken komut satırından:
```bash
python app.py
```

### 6. Giriş Yapın
Tarayıcıda `http://localhost:8000` adresine gidin. Sistem açılışta **giriş panelini** gösterir; ilk kullanımda **"Kayıt Ol"** sekmesinden kullanıcı adı ve parola belirleyin, sonraki girişlerde bu kullanıcı adı ve parolayla giriş yapın. Oturum açılmadan hiçbir analiz veya veri uç noktasına erişilemez.

---

## 📁 5. Proje Dizin Yapısı

```
├── app.py                      # FastAPI web sunucusu ve REST API endpointleri
├── auth.py                     # PBKDF2 şifreleme, SQLite veritabanı ve oturum yönetimi
├── baslat_web.bat              # Tek tıkla otomatik sunucu başlatıcı
├── model_mimarisi_v2.py        # DenseNet-121 + 8-Head Transformer model tanımı
├── model_mimarisi_vlm.py       # ResNet-50 + LSTM model tanımı
├── experiments_log.json        # Deney günlüğü ve aşama aşama model eğitim kayıtları
├── medikal_sozluk.json         # 4.865 kelimelik medikal token sözlüğü
├── static/
│   ├── index.html              # Arayüz iskeleti, giriş/kayıt modalı, CDSS paneli
│   ├── style.css               # Medikal cam tasarımı, koyu/açık tema ve stiller
│   └── app.js                  # Frontend state yönetimi, kimlik doğrulama ve API çağrıları
├── test_data/                  # Proje içi yerleşik gerçek klinik test verileri
│   ├── images/                 # Gerçek toraks PA grafi röntgenleri (.jpg)
│   └── reports/                # Gerçek uzman doktor raporları (Ground Truth .json)
├── dataset_records/            # 23.533 görüntülük Train/Val/Test ayrım dosyaları
└── medivision_users.db         # Otomatik oluşturulan güvenli kullanıcı veritabanı (SQLite)
```

---

## 👩‍⚕️ Geliştirici & Lisans
* **Geliştirici:** Şeyma Keser
* **Proje:** Bilgisayar Mühendisliği Lisans Bitirme Tezi
* **Telif:** Açık kaynak akademik araştırma projesidir.

