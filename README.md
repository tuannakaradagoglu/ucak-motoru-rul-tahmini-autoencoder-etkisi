# ✈️ Aircraft Engine Remaining Useful Life (RUL) Prediction
### A Comparative Study on the Effect of Autoencoder-Based Feature Extraction in Deep Learning Architectures

**Project Domain:** Deep Learning · Predictive Maintenance · Aircraft Engine Prognostics

**Dataset:** NASA C-MAPSS

**Models:** CNN · LSTM · GRU · AE-LSTM · AE-GRU · AE-CNN-BiGRU-Attention

**Experimental Scope:** 4 Datasets · 6 Architectures · 24 Model-Dataset Experiments

---

# 🌍 ENGLISH

## 1. Project Overview

Remaining Useful Life (RUL) prediction is an important research area in predictive maintenance, particularly in the aviation industry, where unexpected engine failures can lead to significant safety risks and operational costs.

This project investigates the effect of Autoencoder-based feature extraction on deep learning architectures for aircraft engine Remaining Useful Life prediction.

The study utilizes the NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) dataset, which contains multivariate time-series sensor measurements collected from simulated turbofan engines operating under different conditions until failure.

Six deep learning architectures are evaluated across four different dataset subsets: FD001, FD002, FD003, and FD004.

The main objective is to compare conventional deep learning models with Autoencoder-integrated architectures and investigate whether dimensionality reduction and latent feature extraction improve RUL prediction performance.

### Research Question

How does Autoencoder-based feature extraction affect the RUL prediction performance of different deep learning architectures under varying operating conditions and fault modes?

## 2. Project Objectives

The primary objectives of this research are:

- To investigate deep learning approaches for aircraft engine RUL prediction.
- To develop CNN, LSTM, and GRU baseline architectures.
- To integrate Autoencoders into sequential and hybrid deep learning architectures.
- To investigate the contribution of latent feature extraction and dimensionality reduction.
- To compare conventional and Autoencoder-based architectures under consistent experimental conditions.
- To evaluate model performance across different operating conditions and fault modes.
- To identify the strengths and limitations of different architectures for predictive maintenance.

## 3. Dataset: NASA C-MAPSS

The project uses the NASA C-MAPSS turbofan engine degradation dataset, provided by NASA's Prognostics Center of Excellence (PCoE).

The dataset contains simulated engine degradation trajectories, operational settings, and sensor measurements recorded over successive operational cycles.

### 3.1 Dataset Subsets

Four subsets are included in the experimental study:

| Dataset | Operating Conditions | Fault Modes |
|---|---:|---:|
| FD001 | 1 | 1 |
| FD002 | 6 | 1 |
| FD003 | 1 | 2 |
| FD004 | 6 | 2 |

These subsets provide different levels of complexity in terms of operating conditions and engine degradation patterns.

### 3.2 Dataset Statistics

| Characteristic | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| Training Engines | 100 | 260 | 100 | 249 |
| Test Engines | 100 | 259 | 100 | 248 |
| Operating Conditions | 1 | 6 | 1 | 6 |
| Fault Modes | 1 | 1 | 2 | 2 |
| Sensor Measurements | 21 | 21 | 21 | 21 |
| Operational Settings | 3 | 3 | 3 | 3 |

**Overall Dataset Scope:**
- 4 dataset subsets.
- 21 sensor measurements.
- 3 operational settings.
- 709 training engines.
- 707 test engines.

### Dataset Source

NASA Prognostics Center of Excellence:

https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

## 4. Methodology and Data Preprocessing

The research follows a structured experimental workflow consisting of data preparation, preprocessing, model development, training, and comparative evaluation.

### 4.1 Data Preprocessing

The following preprocessing configuration is defined:

| Procedure | Configuration |
|---|---|
| Feature Scaling | StandardScaler |
| Sequence Generation | Sliding Window |
| Window Length | 64 operational cycles |
| Maximum RUL | 125 cycles |
| Training/Validation Split | 80% / 20% |
| Data Partitioning | Engine-based |

**StandardScaler**

Sensor measurements are standardized to improve numerical consistency and facilitate model training.

**Sliding Window**

A fixed-length sliding window of 64 consecutive operational cycles is used to construct time-series input sequences.

Each input sequence represents the sensor measurements of an engine over 64 consecutive cycles.

**RUL Target Generation**

The Remaining Useful Life is calculated as:

RUL = Failure Cycle - Current Cycle

The maximum RUL value is capped at 125 cycles:

RUL = min(Failure Cycle - Current Cycle, 125)

**Training and Validation**

The provided training datasets are divided at the engine level:

- 80% Training
- 20% Validation

The official NASA test datasets are retained for independent model evaluation.

## 5. Deep Learning Architectures

Six different deep learning architectures are investigated.

The architectures are divided into two main groups.

### 5.1 Conventional Architectures (Without Autoencoder)

**1. CNN - Convolutional Neural Network**

CNN is used to extract local patterns and features from multivariate sensor measurements.

Its convolutional layers learn characteristic changes in sensor signals associated with engine degradation.

**2. LSTM - Long Short-Term Memory**

LSTM is a recurrent neural network designed to capture long-term temporal dependencies in sequential data.

It uses input, forget, and output gates to regulate information flow and retain relevant historical information.

**3. GRU - Gated Recurrent Unit**

GRU is a recurrent architecture that models temporal dependencies using update and reset gates.

Its relatively simpler gating mechanism provides an alternative to LSTM for sequential modeling.

### 5.2 Autoencoder-Based Architectures

Autoencoders are neural networks designed to learn compact representations of input data.

An Autoencoder consists of two main components:

- **Encoder:** Compresses the input data into a lower-dimensional latent representation.
- **Decoder:** Reconstructs the original input from the latent representation.

The general architecture is:

Input → Encoder → Latent Representation → Decoder → Reconstruction

The reconstruction objective is based on Mean Squared Error (MSE).

**4. AE-LSTM**

Combines Autoencoder-based feature extraction with LSTM temporal modeling.

The architecture investigates whether compressed sensor representations improve the learning of degradation patterns and RUL prediction.

**5. AE-GRU**

Integrates Autoencoder-based dimensionality reduction with GRU-based temporal modeling.

The objective is to evaluate the contribution of latent feature representations to GRU prediction performance.

**6. AE-CNN-BiGRU-Attention**

A hybrid architecture combining four main components:

- **Autoencoder:** Latent feature extraction and dimensionality reduction.
- **CNN:** Local feature extraction from sensor measurements.
- **BiGRU:** Forward and backward temporal dependency modeling.
- **Attention Mechanism:** Assigns different importance weights to learned temporal representations.

This architecture aims to capture complementary local and temporal degradation patterns.

## 6. Experimental Design

The experimental framework consists of six architectures evaluated across four NASA C-MAPSS subsets.

| Model Group | Architecture | Dataset Coverage |
|---|---|---|
| Conventional | CNN | FD001-FD004 |
| Conventional | LSTM | FD001-FD004 |
| Conventional | GRU | FD001-FD004 |
| Autoencoder-Based | AE-LSTM | FD001-FD004 |
| Autoencoder-Based | AE-GRU | FD001-FD004 |
| Autoencoder-Based | AE-CNN-BiGRU-Attention | FD001-FD004 |

### Experimental Scope

| Experimental Component | Quantity |
|---|---:|
| Dataset Subsets | 4 |
| Model Architectures | 6 |
| Conventional Model-Dataset Combinations | 12 |
| Autoencoder Model-Dataset Combinations | 12 |
| Total Model-Dataset Combinations | **24** |

### 6.1 Training Configuration

The conventional CNN, LSTM, and GRU models use the following training configuration:

| Parameter | Value |
|---|---|
| Epochs | 25 |
| Batch Size | 64 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |

For Autoencoder-based architectures, a pretraining stage is applied for feature extraction before the prediction stage.

The independent NASA test datasets are used for final performance evaluation.

## 7. Evaluation Metrics

Three regression metrics are used to evaluate model performance.

### 7.1 Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted RUL values.

Lower MAE indicates better prediction accuracy.

### 7.2 Root Mean Squared Error (RMSE)

Measures the square root of the average squared prediction error.

RMSE penalizes larger prediction errors more heavily. Lower RMSE indicates better performance.

### 7.3 Coefficient of Determination (R²)

Measures how well the model explains the variance in actual RUL values.

A higher R² generally indicates a better fit between predicted and actual values.

| Metric | Desired Direction |
|---|---|
| MAE | Lower |
| RMSE | Lower |
| R² | Higher |

## 8. Comparative Analysis

The central focus of this research is the comparison of Autoencoder-based and conventional deep learning architectures.

The analysis investigates:

- Whether Autoencoder-based feature extraction improves prediction accuracy.
- Whether the contribution of Autoencoders differs between CNN, LSTM, and GRU-based architectures.
- How different operating conditions influence model performance.
- How different fault modes affect prediction accuracy.
- Whether additional architectural complexity provides measurable benefits.

The experimental findings will be presented through comparative performance tables, error distribution visualizations, and actual-versus-predicted RUL plots.

## 9. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow / Keras | Deep learning development |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Scikit-learn | Data preprocessing and evaluation |
| Matplotlib | Data visualization |
| Google Colab | Development environment |
| NASA C-MAPSS | Benchmark dataset |
| Git / GitHub | Version control |

## 10. Project Structure

```text
ucak-motoru-rul-tahmini-autoencoder-etkisi/
│
├── dataset/
│   ├── FD001/
│   ├── FD002/
│   ├── FD003/
│   └── FD004/
│
├── docs/
│
├── notebooks/
│
└── README.md
```

The structure represents the main project directories. Additional implementation files and experimental results can be organized within these directories during development.

## 11. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/tuannakaradagoglu/ucak-motoru-rul-tahmini-autoencoder-etkisi.git

cd ucak-motoru-rul-tahmini-autoencoder-etkisi
```

### Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow
```

### Prepare the Dataset

Download the NASA C-MAPSS dataset from the official NASA PCoE repository.

Place the required dataset files in the appropriate project directory.

### Run the Experiments

The project uses Google Colab and Jupyter Notebook for development and experimentation.

Open the relevant notebooks in the `notebooks/` directory and execute the preprocessing, training, and evaluation stages.

## 12. Expected Research Contributions

The project aims to provide the following contributions:

1. A comparative evaluation of six deep learning architectures for aircraft engine RUL prediction.
2. An investigation of Autoencoder-based feature extraction across four C-MAPSS subsets.
3. An analysis of how operating conditions and fault modes influence prediction performance.
4. An evaluation of a hybrid CNN-BiGRU-Attention architecture.
5. A systematic comparison using MAE, RMSE, and R².
6. Insights into selecting appropriate deep learning architectures for predictive maintenance applications.

## 13. Future Work

Potential future research directions include:

- Investigating alternative Autoencoder architectures.
- Exploring different latent feature dimensions.
- Performing hyperparameter optimization.
- Evaluating computational complexity and training time.
- Investigating attention-based feature learning approaches.
- Exploring uncertainty-aware RUL prediction.
- Studying deployment possibilities in real-world predictive maintenance systems.

## 14. Research Team

| Team Member | Student ID | Responsibilities |
|---|---|---|
| Ecem Beyza Dartay | 230290020 | CNN, LSTM, GRU development and evaluation |
| Tuanna Karadağoğlu | 230290002 | AE-LSTM, AE-GRU, AE-CNN-BiGRU-Attention development and evaluation |

**Research Area:** Applied Neural Networks / Deep Learning

**Application Domain:** Aircraft Engine Prognostics and Predictive Maintenance

## 15. References

1. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. [DOI](https://doi.org/10.1109/PHM.2008.4711414)

2. Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). Long short-term memory network for remaining useful life estimation. [DOI](https://doi.org/10.1109/ICPHM.2017.7998311)

3. Li, X., Ding, Q., & Sun, J.-Q. (2018). Remaining useful life estimation in prognostics using deep convolution neural networks. Reliability Engineering & System Safety. [DOI](https://doi.org/10.1016/j.ress.2017.11.021)

4. Babu, G. S., Zhao, P., & Li, X.-L. (2016). Deep convolutional neural network based regression approach for estimation of remaining useful life. [DOI](https://doi.org/10.1007/978-3-319-32025-0_14)

5. Ellefsen, A. L., et al. (2019). Remaining useful life predictions for turbofan engine degradation using semi-supervised deep architecture. [DOI](https://doi.org/10.1016/j.ress.2018.11.027)

6. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation. [DOI](https://doi.org/10.1162/neco.1997.9.8.1735)

7. Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. [DOI](https://doi.org/10.3115/v1/D14-1179)

8. Si, X.-S., et al. (2011). Remaining useful life estimation: A review on the statistical data-driven approaches. [DOI](https://doi.org/10.1016/j.ejor.2010.11.018)

---

# 🇹🇷 TÜRKÇE

## 1. Proje Hakkında

Kalan Faydalı Ömür (Remaining Useful Life - RUL) tahmini, özellikle beklenmedik motor arızalarının ciddi güvenlik risklerine ve operasyonel maliyetlere neden olabildiği havacılık sektöründe önemli bir kestirimci bakım araştırma alanıdır.

Bu proje, uçak motorlarının kalan faydalı ömür tahmininde Autoencoder tabanlı özellik çıkarımının derin öğrenme mimarilerinin performansına etkisini incelemektedir.

Çalışmada NASA tarafından geliştirilen C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) veri seti kullanılmaktadır. Veri seti, farklı çalışma koşulları altında arızaya kadar simüle edilmiş turbofan motorlarına ait çok değişkenli zaman serisi sensör ölçümlerini içermektedir.

Araştırma kapsamında FD001, FD002, FD003 ve FD004 olmak üzere dört farklı veri setinde altı derin öğrenme mimarisi değerlendirilmektedir.

Temel amaç, geleneksel derin öğrenme modelleri ile Autoencoder entegre edilmiş modelleri karşılaştırmak ve boyut indirgeme ile gizil özellik çıkarımının RUL tahmin performansına katkısını araştırmaktır.

### Araştırma Sorusu

Autoencoder tabanlı özellik çıkarımı, farklı çalışma koşulları ve arıza türleri altında derin öğrenme mimarilerinin Kalan Faydalı Ömür tahmin performansını nasıl etkilemektedir?

## 2. Projenin Amaçları

- Uçak motorlarının RUL tahmininde derin öğrenme yöntemlerini araştırmak.
- CNN, LSTM ve GRU temel mimarilerini geliştirmek.
- Autoencoder mimarisini sıralı ve hibrit derin öğrenme modellerine entegre etmek.
- Gizil özellik çıkarımı ve boyut indirgeme yöntemlerinin katkısını incelemek.
- Geleneksel ve Autoencoder destekli mimarileri ortak deneysel koşullarda karşılaştırmak.
- Farklı çalışma koşulları ve arıza türlerinde model performanslarını değerlendirmek.
- Kestirimci bakım uygulamaları için uygun mimarilerin güçlü ve zayıf yönlerini belirlemek.

## 3. Veri Seti: NASA C-MAPSS

Projede NASA Prognostics Center of Excellence (PCoE) tarafından sağlanan C-MAPSS turbofan motoru bozulma veri seti kullanılmaktadır.

Veri seti, simüle edilmiş motorların arızaya kadar olan çalışma süreçlerini temsil eden çok değişkenli zaman serisi ölçümlerinden oluşmaktadır.

### 3.1 Veri Seti Alt Kümeleri

| Veri Seti | Çalışma Koşulu | Arıza Türü |
|---|---:|---:|
| FD001 | 1 | 1 |
| FD002 | 6 | 1 |
| FD003 | 1 | 2 |
| FD004 | 6 | 2 |

### 3.2 Veri Seti İstatistikleri

| Özellik | FD001 | FD002 | FD003 | FD004 |
|---|---:|---:|---:|---:|
| Eğitim Motoru | 100 | 260 | 100 | 249 |
| Test Motoru | 100 | 259 | 100 | 248 |
| Çalışma Koşulu | 1 | 6 | 1 | 6 |
| Arıza Türü | 1 | 1 | 2 | 2 |
| Sensör Sayısı | 21 | 21 | 21 | 21 |
| Operasyonel Değişken | 3 | 3 | 3 | 3 |

**Toplam çalışma kapsamı:**

- 4 veri seti alt kümesi.
- 21 sensör ölçümü.
- 3 operasyonel değişken.
- 709 eğitim motoru.
- 707 test motoru.

### Veri Seti Kaynağı

NASA Prognostics Center of Excellence:

https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/

## 4. Yöntem ve Veri Ön İşleme

Proje; veri hazırlama, ön işleme, model geliştirme, eğitim ve karşılaştırmalı değerlendirme aşamalarından oluşmaktadır.

### 4.1 Veri Ön İşleme

| İşlem | Kullanılan Yöntem |
|---|---|
| Özellik Ölçeklendirme | StandardScaler |
| Zaman Serisi Oluşturma | Sliding Window |
| Pencere Uzunluğu | 64 döngü |
| Maksimum RUL | 125 döngü |
| Eğitim / Doğrulama | %80 / %20 |
| Veri Bölme | Motor bazında |

**StandardScaler:** Sensör ölçümlerinin standartlaştırılması ve model eğitiminde sayısal tutarlılığın sağlanması amacıyla kullanılmaktadır.

**Sliding Window:** Motorların zamansal değişimlerini öğrenebilmek amacıyla 64 ardışık çalışma döngüsünden oluşan kayan pencere yaklaşımı uygulanmaktadır.

**RUL Etiketleme:** Kalan faydalı ömür, motorun arızaya ulaşacağı çalışma döngüsü ile mevcut çalışma döngüsü arasındaki fark olarak hesaplanmaktadır.

RUL = Arıza Döngüsü - Mevcut Döngü

Maksimum RUL değeri 125 döngü ile sınırlandırılmaktadır.

**Eğitim ve Doğrulama:** Eğitim verileri motor bazında %80 eğitim ve %20 doğrulama olarak ayrılmaktadır. NASA'nın bağımsız test kümeleri nihai değerlendirmede kullanılmaktadır.

## 5. Kullanılan Derin Öğrenme Mimarileri

Araştırmada toplam altı farklı derin öğrenme mimarisi kullanılmaktadır.

### 5.1 Autoencoder Kullanılmayan Modeller

**1. CNN - Evrişimsel Sinir Ağı**

Sensör verilerindeki yerel özellikleri ve örüntüleri çıkarmak amacıyla kullanılmaktadır. Evrişim katmanları, motor bozulmasıyla ilişkili sensör değişimlerini öğrenmektedir.

**2. LSTM - Uzun Kısa Süreli Bellek**

Zaman serilerindeki uzun dönemli bağımlılıkları öğrenmek amacıyla kullanılmaktadır. Giriş, unutma ve çıkış kapıları aracılığıyla bilgi akışını düzenlemektedir.

**3. GRU - Kapılı Tekrarlayan Birim**

Güncelleme ve sıfırlama kapıları aracılığıyla zamansal bağımlılıkları modellemektedir. LSTM'ye alternatif bir sıralı veri öğrenme mimarisi olarak değerlendirilmektedir.

### 5.2 Autoencoder Destekli Modeller

Autoencoder, giriş verilerinin daha düşük boyutlu bir temsilini öğrenen sinir ağı mimarisidir.

İki temel bileşenden oluşmaktadır:

- **Encoder:** Giriş verisini sıkıştırarak gizil temsile dönüştürür.
- **Decoder:** Gizil temsilden orijinal veriyi yeniden oluşturmaya çalışır.

**4. AE-LSTM**

Autoencoder tabanlı özellik çıkarımını LSTM'nin zamansal öğrenme yeteneğiyle birleştirmektedir.

Sıkıştırılmış sensör temsillerinin motor bozulma örüntülerinin ve RUL tahmininin öğrenilmesine katkısı incelenmektedir.

**5. AE-GRU**

Autoencoder tabanlı boyut indirgeme ile GRU tabanlı zamansal öğrenmeyi bir araya getirmektedir.

Gizil özellik temsillerinin GRU tahmin performansına katkısı değerlendirilmektedir.

**6. AE-CNN-BiGRU-Attention**

Dört temel bileşenden oluşan hibrit bir mimaridir:

- **Autoencoder:** Gizil özellik çıkarımı ve boyut indirgeme.
- **CNN:** Sensör ölçümlerindeki yerel özelliklerin çıkarılması.
- **BiGRU:** İleri ve geri yönlü zamansal bağımlılıkların öğrenilmesi.
- **Attention:** Öğrenilen zamansal temsillere farklı önem ağırlıklarının atanması.

Bu mimari ile motor bozulmasına ait yerel ve zamansal örüntülerin birlikte öğrenilmesi amaçlanmaktadır.

## 6. Deneysel Tasarım

Altı farklı model, dört NASA C-MAPSS alt kümesinde değerlendirilmektedir.

| Model Grubu | Mimari | Veri Setleri |
|---|---|---|
| Geleneksel | CNN | FD001-FD004 |
| Geleneksel | LSTM | FD001-FD004 |
| Geleneksel | GRU | FD001-FD004 |
| Autoencoder Destekli | AE-LSTM | FD001-FD004 |
| Autoencoder Destekli | AE-GRU | FD001-FD004 |
| Autoencoder Destekli | AE-CNN-BiGRU-Attention | FD001-FD004 |

### Deneysel Kapsam

| Deney Bileşeni | Sayı |
|---|---:|
| Veri Seti | 4 |
| Model Mimarisi | 6 |
| AE Kullanılmayan Kombinasyon | 12 |
| AE Destekli Kombinasyon | 12 |
| Toplam Model-Veri Seti Kombinasyonu | **24** |

### 6.1 Eğitim Parametreleri

Geleneksel CNN, LSTM ve GRU modelleri için belirlenen eğitim parametreleri:

| Parametre | Değer |
|---|---|
| Epoch | 25 |
| Batch Size | 64 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |

Autoencoder destekli mimarilerde tahmin aşamasından önce özellik çıkarımı amacıyla bir ön eğitim aşaması uygulanmaktadır.

Modellerin nihai performans değerlendirmesinde bağımsız NASA test kümeleri kullanılmaktadır.

## 7. Performans Değerlendirme Metrikleri

Modellerin performansı üç regresyon metriği üzerinden değerlendirilmektedir.

### 7.1 MAE - Ortalama Mutlak Hata

Gerçek ve tahmin edilen RUL değerleri arasındaki mutlak farkların ortalamasını ölçmektedir.

Düşük MAE değeri daha başarılı tahmin performansını göstermektedir.

### 7.2 RMSE - Kök Ortalama Kare Hata

Tahmin hatalarının karelerinin ortalamasının karekökünü ifade etmektedir.

Büyük hataları daha fazla cezalandırmaktadır. Düşük RMSE tercih edilmektedir.

### 7.3 R² - Belirleme Katsayısı

Modelin gerçek RUL değerlerindeki varyansı ne ölçüde açıkladığını göstermektedir.

Yüksek R² değeri genel olarak daha iyi model uyumunu ifade etmektedir.

| Metrik | Hedef |
|---|---|
| MAE | Düşük |
| RMSE | Düşük |
| R² | Yüksek |

## 8. Karşılaştırmalı Analiz

Çalışmanın temel amacı Autoencoder destekli ve geleneksel derin öğrenme mimarilerinin performanslarını karşılaştırmaktır.

Bu kapsamda:

- Autoencoder tabanlı özellik çıkarımının tahmin başarısına katkısı incelenmektedir.
- Autoencoder kullanımının CNN, LSTM ve GRU tabanlı mimariler üzerindeki etkisi değerlendirilmektedir.
- Farklı çalışma koşullarının model performansına etkisi araştırılmaktadır.
- Farklı arıza türlerinin tahmin başarısı üzerindeki etkisi analiz edilmektedir.
- Ek mimari karmaşıklığın ölçülebilir bir performans avantajı sağlayıp sağlamadığı incelenmektedir.

Deneysel sonuçların karşılaştırmalı tablolar, hata dağılım grafikleri ve gerçek-tahmin edilen RUL grafikleriyle sunulması hedeflenmektedir.

## 9. Kullanılan Yazılım ve Teknolojiler

| Teknoloji | Kullanım Amacı |
|---|---|
| Python | Programlama dili |
| TensorFlow / Keras | Derin öğrenme modelleri |
| NumPy | Sayısal hesaplamalar |
| Pandas | Veri işleme |
| Scikit-learn | Ön işleme ve değerlendirme |
| Matplotlib | Veri görselleştirme |
| Google Colab | Geliştirme ortamı |
| NASA C-MAPSS | Veri seti |
| Git / GitHub | Versiyon kontrolü |

## 10. Proje Dosya Yapısı

```text
ucak-motoru-rul-tahmini-autoencoder-etkisi/
│
├── dataset/
│   ├── FD001/
│   ├── FD002/
│   ├── FD003/
│   └── FD004/
│
├── docs/
│
├── notebooks/
│
└── README.md
```

Bu yapı projenin temel dizinlerini göstermektedir. Geliştirme sürecinde yeni uygulama dosyaları ve deney sonuçları ilgili dizinlere eklenebilir.

## 11. Kurulum ve Kullanım

### Depoyu Klonlayın

```bash
git clone https://github.com/tuannakaradagoglu/ucak-motoru-rul-tahmini-autoencoder-etkisi.git

cd ucak-motoru-rul-tahmini-autoencoder-etkisi
```

### Gerekli Kütüphaneleri Yükleyin

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow
```

### Veri Setini Hazırlayın

NASA PCoE resmi veri deposundan C-MAPSS veri setini indirin.

Gerekli veri dosyalarını uygun proje dizinine yerleştirin.

### Deneyleri Çalıştırın

Proje geliştirme ve deney aşamalarında Google Colab ve Jupyter Notebook kullanılmaktadır.

`notebooks/` dizinindeki ilgili notebook dosyalarını açarak veri ön işleme, model eğitimi ve değerlendirme aşamalarını çalıştırın.

## 12. Beklenen Bilimsel Katkılar

1. Uçak motorlarının RUL tahmini için altı farklı derin öğrenme mimarisinin karşılaştırılması.
2. Dört farklı C-MAPSS alt kümesinde Autoencoder tabanlı özellik çıkarımının incelenmesi.
3. Çalışma koşulları ve arıza türlerinin tahmin performansına etkisinin analiz edilmesi.
4. Hibrit CNN-BiGRU-Attention mimarisinin değerlendirilmesi.
5. MAE, RMSE ve R² metrikleri üzerinden sistematik performans karşılaştırması.
6. Kestirimci bakım uygulamaları için uygun derin öğrenme mimarilerinin seçimine katkı sağlanması.

## 13. Gelecek Çalışmalar

- Alternatif Autoencoder mimarilerinin incelenmesi.
- Farklı gizil özellik boyutlarının değerlendirilmesi.
- Hiperparametre optimizasyonu yapılması.
- Hesaplama karmaşıklığı ve eğitim sürelerinin değerlendirilmesi.
- Attention tabanlı özellik öğrenme yöntemlerinin araştırılması.
- Belirsizlik farkındalıklı RUL tahmin yöntemlerinin incelenmesi.
- Gerçek kestirimci bakım sistemlerinde kullanılabilirliğin araştırılması.

## 14. Proje Ekibi

| Ekip Üyesi | Öğrenci Numarası | Projedeki Görevi |
|---|---|---|
| Ecem Beyza Dartay | 230290020 | CNN, LSTM, GRU modellerinin geliştirilmesi ve değerlendirilmesi |
| Tuanna Karadağoğlu | 230290002 | AE-LSTM, AE-GRU ve AE-CNN-BiGRU-Attention modellerinin geliştirilmesi ve değerlendirilmesi |

**Proje Alanı:** Uygulamalı Sinir Ağları / Derin Öğrenme

**Uygulama Alanı:** Uçak Motoru Prognostiği ve Kestirimci Bakım

## 15. Kaynakça

1. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. [DOI](https://doi.org/10.1109/PHM.2008.4711414)

2. Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). Long short-term memory network for remaining useful life estimation. [DOI](https://doi.org/10.1109/ICPHM.2017.7998311)

3. Li, X., Ding, Q., & Sun, J.-Q. (2018). Remaining useful life estimation in prognostics using deep convolution neural networks. Reliability Engineering & System Safety. [DOI](https://doi.org/10.1016/j.ress.2017.11.021)

4. Babu, G. S., Zhao, P., & Li, X.-L. (2016). Deep convolutional neural network based regression approach for estimation of remaining useful life. [DOI](https://doi.org/10.1007/978-3-319-32025-0_14)

5. Ellefsen, A. L., et al. (2019). Remaining useful life predictions for turbofan engine degradation using semi-supervised deep architecture. [DOI](https://doi.org/10.1016/j.ress.2018.11.027)

6. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation. [DOI](https://doi.org/10.1162/neco.1997.9.8.1735)

7. Cho, K., et al. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. [DOI](https://doi.org/10.3115/v1/D14-1179)

8. Si, X.-S., et al. (2011). Remaining useful life estimation: A review on the statistical data-driven approaches. [DOI](https://doi.org/10.1016/j.ejor.2010.11.018)

---

<p align="center">
  <b>Deep Learning for Smarter Predictive Maintenance</b>
  <br>
  Daha Akıllı Kestirimci Bakım için Derin Öğrenme
</p>
