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

## 📊 3. Modeller ve Ablasyon Matrisi (2x2 Kıyaslama)

Sistemde şeffaf klinik karar destek amacıyla 4 farklı model eş zamanlı olarak çalıştırılabilir ve kıyaslanabilir:

| Model Kodu | Model Adı & Mimarisi | YOLO Bölütleme | BLEU-4 | ROUGE-L | Perplexity | Açıklama |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **[V3]** | **DenseNet-121 + Transformer + YOLO** | ✅ Aktif | **%14.6** | **%41.2** | **6.6** | **Tam Sistem (Önerilen Mimari)** |
| **[V2]** | DenseNet-121 + Transformer | ❌ Ham Görüntü | %9.7 | %33.6 | 14.5 | Ablasyon: YOLO'nun +%50.5 net katkısı |
| **[V1]** | ResNet-50 + LSTM + YOLO | ✅ Aktif | %6.8 | %29.9 | 22.6 | Ablasyon: Transformer'ın +%114 net katkısı |
| **[V0]** | ResNet-50 + LSTM (Baseline) | ❌ Ham Görüntü | %2.9 | %22.4 | 46.5 | Temel Model / Başlangıç Referansı |

---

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
* Python 3.10 veya üzeri
* Git
* CUDA destekli NVIDIA GPU (önerilen; sistem CPU ile de çalışır)

### 2. Projeyi Klonlayın
```bash
git clone https://github.com/seymakeser41/MediVision-AI-CDSS.git
cd MediVision-AI-CDSS
```

### 3. Kütüphaneleri Kurun
```bash
pip install -r requirements.txt
```

### 4. Model Ağırlıklarını İndirin (.pth ve .pt)
GitHub'ın 100 MB dosya sınırı nedeniyle eğitilmiş model dosyaları bu repoda bulunmaz. Ağırlıkları aşağıdaki bağlantıdan indirin:

🔗 [Model Ağırlıkları (Google Drive)](https://drive.google.com/drive/folders/1tV8YrNpXFPdYoWOnFJzCwPnh625aMW6O?usp=drive_link)

İndirdiğiniz dosyaları (örn. `best.pt`, `vlm_transformer_epoch_20.pth`) projenin ana dizinine (`app.py` ile aynı yere) kopyalayın.

### 5. Sistemi Başlatın
Windows'ta `baslat_web.bat` dosyasına çift tıklayın veya komut satırından:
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

