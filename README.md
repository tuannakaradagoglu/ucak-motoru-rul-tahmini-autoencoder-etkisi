# ✈️ Uçak Motoru Kalan Faydalı Ömür (RUL) Tahmini | Aircraft Engine Remaining Useful Life (RUL) Prediction

**Derin Öğrenme Mimarilerinde Autoencoder Tabanlı Özellik Çıkarımı, Ablation Study, Dikkat Mekanizması (Attention), PCA ve Lion Optimizasyonu Üzerine Karşılaştırmalı Bir Çalışma**

**A Comparative Study on the Effect of Autoencoder-Based Feature Extraction, Ablation Study, Attention Mechanism, PCA, and Lion Optimization in Deep Learning Architectures**

---

* **Proje Alanı / Project Domain:** Deep Learning · Predictive Maintenance · Aircraft Engine Prognostics
* **Veri Seti / Dataset:** NASA C-MAPSS (FD001, FD002, FD003, FD004)
* **Modeller / Models:** CNN · LSTM · GRU · AE-LSTM · AE-GRU · AE-CNN-BiGRU-Attention
* **Gelişmiş Deneyler / Advanced Experiments:** Attention Ablation Study · PCA Dimensionality Reduction · Lion Optimizer

---

## 🇹🇷 TÜRKÇE

### 1. Proje Hakkında
Kalan Faydalı Ömür (Remaining Useful Life - RUL) tahmini, özellikle beklenmedik motor arızalarının ciddi güvenlik risklerine ve operasyonel maliyetlere neden olabildiği havacılık sektöründe kritik bir kestirimci bakım araştırma alanıdır.

Bu proje, uçak motorlarının kalan faydalı ömür tahmininde **Autoencoder tabanlı özellik çıkarımının** derin öğrenme mimarilerinin performansına etkisini incelemektedir. İlk aşamada 4 veri seti ve 6 temel mimari karşılaştırılmış; ikinci aşamada ise **Dikkat Mekanizmasının (Attention Mechanism) mimari içindeki yeri üzerine Ablation Study**, **PCA (Temel Bileşenler Analizi) ile boyut indirgeme** ve **Lion optimizasyon algoritması** gibi ileri düzey iyileştirme çalışmaları eklenerek model performansı derinlemesine analiz edilmiştir.

#### Araştırma Soruları
1. Autoencoder tabanlı özellik çıkarımı, farklı çalışma koşulları ve arıza türleri altında derin öğrenme mimarilerinin RUL tahmin performansını nasıl etkilemektedir?
2. `AE-CNN-BiGRU-Attention` hibrit mimarisinde Dikkat Mekanizmasının (AM) konumu veya varlığı (Ablation Study) tahmin başarısını nasıl değiştirir?
3. Autoencoder yerine doğrusal bir boyut indirgeme yöntemi olan PCA ve `Adam` yerine `Lion` optimizer kullanımı performansa ve eğitim süresine nasıl katkı sağlar?

### 2. Projenin Amaçları
* Uçak motorlarının RUL tahmininde derin öğrenme yöntemlerini araştırmak ve temel (CNN, LSTM, GRU) mimarileri geliştirmek.
* Autoencoder mimarisini sıralı ve hibrit derin öğrenme modellerine (AE-LSTM, AE-GRU, AE-CNN-BiGRU-Attention) entegre etmek.
* **Ablation Study** ile `AE-CNN-BiGRU-Attention` modelindeki Dikkat Mekanizmasının (Attention) gerçek katkısını ölçmek.
* **PCA** boyut indirgeme ve **Lion** optimizer alternatiflerini test ederek klasik yaklaşımlarla (AE / Adam) karşılaştırmak.
* Farklı çalışma koşulları ve arıza türlerinde (FD001–FD004) MAE, RMSE ve R² metrikleriyle kapsamlı bir değerlendirme sunmak.

### 3. Veri Seti: NASA C-MAPSS
Projede NASA Prognostics Center of Excellence (PCoE) tarafından sağlanan C-MAPSS turbofan motoru bozulma veri seti kullanılmaktadır.

#### 3.1 Veri Seti İstatistikleri
| Özellik | FD001 | FD002 | FD003 | FD004 |
| :--- | :---: | :---: | :---: | :---: |
| Eğitim Motoru | 100 | 260 | 100 | 249 |
| Test Motoru | 100 | 259 | 100 | 248 |
| Çalışma Koşulu | 1 | 6 | 1 | 6 |
| Arıza Türü | 1 | 1 | 2 | 2 |
| Sensör Sayısı | 21 | 21 | 21 | 21 |
| Operasyonel Değişken | 3 | 3 | 3 | 3 |

* **Veri Seti Kaynağı:** [NASA PCoE Prognostic Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

### 4. Yöntem ve Veri Ön İşleme
| İşlem | Kullanılan Yöntem / Değer |
| :--- | :--- |
| Özellik Ölçeklendirme | `StandardScaler` |
| Zaman Serisi Oluşturma | Sliding Window (Kayan Pencere) |
| Pencere Uzunluğu | 64 ardışık döngü |
| Maksimum RUL | 125 döngü (`RUL = min(Arıza - Mevcut, 125)`) |
| RUL Normalizasyonu | `[0, 1]` aralığına ölçekleme (`RUL / 125`) |
| Eğitim / Doğrulama Bölme | Motor bazında %80 Eğitim / %20 Doğrulama |

### 5. Derin Öğrenme Mimarileri
#### 5.1 Geleneksel Mimariler (Autoencoder Olmadan)
1. **CNN (Evrişimsel Sinir Ağı):** Sensör verilerindeki yerel örüntüleri ve bozulma sinyallerini çıkarır.
2. **LSTM (Uzun Kısa Süreli Bellek):** Uzun dönemli zamansal bağımlılıkları kapı mekanizmalarıyla öğrenir.
3. **GRU (Kapılı Tekrarlayan Birim):** Güncelleme ve sıfırlama kapılarıyla LSTM'ye daha hafif bir alternatif sunar.

#### 5.2 Autoencoder Destekli Mimariler
Autoencoder, 21 sensör verisini **Encoder** (`21 → 12 → 8`) aracılığıyla 8 boyutlu gizil uzaya (%61.9 boyut indirgeme) sıkıştırır ve **Decoder** (`8 → 12 → 21`) ile yeniden oluşturur.
4. **AE-LSTM:** Autoencoder tabanlı gizil özellik çıkarımını LSTM ile birleştirir.
5. **AE-GRU:** Autoencoder tabanlı boyut indirgeme ile GRU zamansal modellemesini bir araya getirir.
6. **AE-CNN-BiGRU-Attention (M5):**
   * **Encoder:** Önceden eğitilmiş ve *fine-tuning* uygulanan 21 → 12 → 8 katmanı.
   * **CNN:** `Conv1D(64)` ve `Conv1D(128)` ile yerel özellik çıkarımı.
   * **BiGRU:** Çift yönlü `GRU(64)` ile ileri ve geri yönlü zamansal modelleme.
   * **Attention:** Öğrenilen zamansal temsillere `Softmax` ağırlıkları atayarak kritik döngülere odaklanır.

### 6. İleri Düzey Deneyler ve İyileştirmeler
Temel 24 deneyin (4 veri seti × 6 mimari) ötesine geçmek için aşağıdaki ek çalışmalar yürütülmüş ve depoya yüklenmiştir:

* **Dikkat Mekanizmasının (AM) Yeri ve Ablation Study:** `AE-CNN-BiGRU-Attention` (M5) mimarisinde Attention katmanının farklı konumlarının ve çıkarılmasının (ablation) RUL tahmin başarısına (MAE, RMSE, R²) etkisi sistematik olarak test edilmiştir.
* **PCA (Temel Bileşenler Analizi):** Doğrusal olmayan Autoencoder boyut indirgemesine kıyasla, doğrusal bir boyut indirgeme yöntemi olan PCA'nın sensör verilerindeki bilgiyi koruma ve model performansına etkisi incelenmiştir.
* **Lion Optimizer Entegrasyonu:** Varsayılan `Adam` optimizasyon algoritmasına alternatif olarak, daha yüksek bellek verimliliği ve hızlı yakınsama hedefleyen **Lion** optimizer ile eğitim deneyleri gerçekleştirilmiştir.

### 7. Eğitim Konfigürasyonu ve Değerlendirme Metrikleri
| Parametre | Değer |
| :--- | :--- |
| Epoch (Ana Model & AE Ön Eğitim) | 25 |
| Batch Size | 64 |
| Learning Rate | 0.001 |
| Optimizer | Adam (Temel) / Lion (Deneysel) |
| Loss Function | Mean Squared Error (MSE) |
| Determinizm / Seed | `SEED = 42` |

#### Örnek Deney Çıktısı (FD001 - AE & M5)
* **Autoencoder Ön Eğitimi:** 25 epoch sonunda Eğitim MSE: `0.0578`, Doğrulama MSE: `0.0572` (Boyut indirgeme: `21 → 8`, **%61.9**).
* **AE-CNN-BiGRU-Attention (M5):** En iyi doğrulama performansı **8. Epoch**'ta elde edilmiştir (`Train RMSE: 12.5623`, `Validation RMSE: 10.3642`). Toplam eğitilebilir parametre: `105,457`.

#### Değerlendirme Metrikleri
* **MAE (Ortalama Mutlak Hata):** Düşük olması tercih edilir.
* **RMSE (Kök Ortalama Kare Hata):** Büyük hataları daha fazla cezalandırır; düşük olması tercih edilir.
* **R² (Belirleme Katsayısı):** Varyans açıklama gücünü ölçer; yüksek olması tercih edilir.

### 8. Proje Dosya Yapısı
```text
ucak-motoru-rul-tahmini-autoencoder-etkisi/
│
├── dataset/
│   └── CMAPSSData.zip                    # NASA C-MAPSS veri seti arşivi
│
├── docs/
│   ├── NASA CMAPSS RUL Prediction (...)  # Proje sunumu / kapsamlı rapor
│   ├── autoencoder_destekli.pdf          # Autoencoder destekli modellerin raporu
│   ├── autoencoder_desteksiz.pdf         # Temel (AE'siz) modellerin raporu
│   ├── on_calisma_raporu.pdf             # Ön çalışma raporu
│   └── pca_lionVSadam.pdf                # PCA ve Lion vs Adam karşılaştırma raporu
│
├── notebooks/
│   ├── autoencoder_destekli.ipynb        # AE-LSTM, AE-GRU, AE-CNN-BiGRU-Attention
│   ├── autoencoder_desteksiz.ipynb       # CNN, LSTM, GRU
│   ├── cmapss_all_results.ipynb          # Tüm sonuçların birleştirilmesi ve analizi
│   ├── fd001vefd003icin_bilesen_analiz... # FD001 & FD003 bileşen (ablation) analizi
│   └── pca_lionVSadam.ipynb              # PCA ve Lion vs Adam deneyleri
│
└── README.md
