# MediVision AI - Göğüs Radyolojisi & Klinik Karar Destek Sistemi (CDSS)

MediVision AI; derin öğrenme tabanlı bölütleme (YOLOv11-seg) ile görme-dil modelini (DenseNet-121 Encoder + 8-Başlıklı Transformer Decoder) bir araya getiren, toraks röntgenlerinden hekim onayına hazır yapılandırılmış radyoloji raporları üreten ve klinik karar destek (CDSS) triyaj analizi sunan akademik bir yapay zeka platformudur.

---

## 🔐 1. Güvenli Giriş & Hekim Yetkilendirme Modülü (Authentication)

Klinik karar destek sistemlerinde hasta mahremiyeti ve tıbbi veri güvenliği esastır. Bu doğrultuda sisteme parola doğrulamalı, oturum yönetimli güvenli giriş ve kayıt paneli entegre edilmiştir.

### Güvenlik Mimarisi:
* **Parola Şifreleme:** NIST standartlarına uygun **PBKDF2-HMAC-SHA256** (100.000 iterasyon) ve 128-bit rastgele kriptografik tuz (salt). Parolalar veritabanında asla düz metin (plain text) saklanmaz.
* **Oturum Yönetimi:** 256-bit kriptografik rastgele session token'ları ile güvenli kimlik doğrulama.
* **Veritabanı:** Yerel ve taşınabilir **SQLite** (`medivision_users.db`). Sistem ilk kez çalıştırıldığında tabloları ve varsayılan hesapları otomatik olarak oluşturur, harici veritabanı kurulumu gerektirmez.

### 📋 Hazır Değerlendirme & Jüri Giriş Hesapları
Tez danışmanı hocamız ve jüri üyelerinin sistemi anında test edebilmesi için arayüzde tek tıkla otomatik giriş butonları ve hazır hesaplar tanımlanmıştır:

| Hesap Türü | Kullanıcı Adı | Parola | Unvan / Görev |
| :--- | :--- | :--- | :--- |
| **Hekim Hesabı** | `hekim` | `medivision123` | Dr. Şeyma Keser (Radyoloji Uzmanı) |
| **Tez Danışmanı / Jüri** | `hoca` | `hoca123` | Prof. Dr. Tez Danışmanı (Akademik Değerlendirme) |

> 💡 **Yeni Hekim Kaydı:** Dileyen kullanıcılar arayüzdeki **"Yeni Hekim Kaydı"** sekmesinden kendi ad ve unvanlarıyla yeni hesap açabilir; kayıt oldukları şifre ile güvenli şekilde sisteme giriş yapabilirler.

---

## 🧠 2. Sistem Mimarisi & Bileşenler

```
+-----------------------------------------------------------------------------------------+
|                                    MEDIVISION AI PIPELINE                               |
+-----------------------------------------------------------------------------------------+
|                                                                                         |
|  [PA Grafi] ---> [YOLOv11-seg] ---> Akciğer İzolasyonu (%94.6 Dice)                    |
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

## 🚀 4. Kurulum ve Çalıştırma

### 1. Gereksinimler
* Python 3.10 veya üzeri
* CUDA destekli NVIDIA GPU (Önerilen) veya CPU modu

### 2. Tek Tıkla Başlatma (Windows)
Proje kök dizininde bulunan başlatıcıya çift tıklayınız:
```bash
baslat_web.bat
```

### 3. Komut Satırından Başlatma
```bash
# Sanal ortamı aktif et
.\medikal_env\Scripts\activate

# Sunucuyu başlat
python app.py
```
Sunucu başladığında tarayıcınızdan `http://localhost:8000` adresine giderek hekim giriş paneline erişebilirsiniz.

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

