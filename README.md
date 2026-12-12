# Klasifikasi Jenis Kacang Menggunakan Artificial Neural Network (Dry Bean)

> **Proyek Akhir Mata Kuliah KOM1327 Kecerdasan Buatan**  
> Program Studi Ilmu Komputer, Fakultas Matematika dan Ilmu Pengetahuan Alam, IPB University  
> Tahun Akademik 2026/2027

---

## 📌 Ringkasan Proyek

Kacang kering (*dry bean*) memiliki variasi bentuk dan ukuran yang saling menyerupai antarvarietas, sehingga proses pemilahan manual membutuhkan waktu lama dan rentan terhadap kesalahan manusia (*human error*). Karakteristik morfologi biji kacang (seperti luas area, keliling, kebulatan, dan rasio dimensi) dapat diukur secara kuantitatif melalui ekstraksi citra.

Proyek ini bertujuan untuk merancang, mengimplementasikan, dan mengevaluasi model **Multilayer Perceptron (MLP)** berbasis data tabular untuk mengklasifikasikan 7 jenis kacang kering berdasarkan 16 fitur morfologi. Eksperimen dilakukan secara terstruktur dengan membandingkan berbagai konfigurasi arsitektur jaringan, laju pembelajaran (*learning rate*), serta membandingkannya dengan model *baseline* (*Decision Tree*).

---

## 👥 Tim Penyusun & Pembagian Peran

| No | Nama Lengkap | NIM | Peran Utama | Rincian Jobdesk |
|:--:|:-------------|:---:|:------------|:----------------|
| 1 | **Anisa Nur Rohmah** | M0403241035 | **Anggota A** | Formulasi masalah, tinjauan teoretis metode (ANN/MLP), dan perancangan protokol eksperimen |
| 2 | **Nugraheni Dwi Ayu Putri** | M0403241012 | **Anggota B** | Pengumpulan dataset, audit integritas data, praproses (*stratified splitting*, *scaling* tanpa kebocoran data) |
| 3 | **Maulana Syarif Hidayatullah** | M0403241049 | **Anggota C** | Implementasi kode arsitektur MLP, eksekusi eksperimen E1–E3, reproduksibilitas, evaluasi final *test set* |
| 4 | **Suryani Prayudia Handayani** | M0403241063 | **Anggota D** | Evaluasi metrik, visualisasi kurva *loss*, analisis *confusion matrix*, serta integrasi laporan & presentasi |

> Dokumentasi detail masing-masing anggota dapat dilihat pada folder [`jobdesk/`](projek_ai/jobdesk/).

---

## 📂 Struktur Repositori

```text
projek_ai/
│
├── .gitignore                             # Daftar file/folder yang diabaikan oleh Git
├── README.md                              # Dokumentasi utama proyek
├── requirements.txt                       # Daftar dependensi pustaka Python
├── Proposal Proyek Akhir KOM1327...pdf   # Berkas proposal resmi proyek
│
├── data/                                  # Penyimpanan dataset
│   └── dry_bean.csv                       # Salinan lokal dataset UCI Dry Bean
│
├── src/                                   # Skrip modular & konfigurasi sistem
│   └── config.py                          # Parameter global (SEED, rasio split, ID dataset)
│
├── projek/                                # Jupyter Notebook alur kerja proyek
│   ├── 01_data_audit_prep.ipynb           # Audit data & praproses (Anggota B)
│   ├── 02_mlp_experiments.ipynb          # Implementasi eksperimen MLP & Baseline (Anggota C)
│   └── 03_eval_visualization.ipynb        # Visualisasi kurva loss & metrik evaluasi (Anggota D)
│
├── hasil/                                 # Artefak hasil eksperimen & metrik
│   ├── ringkasan_validasi.csv             # Hasil perbandingan performa pada data validasi
│   ├── loss_curves.json                   # Riwayat loss setiap epoch untuk analisis konvergensi
│   └── hasil_uji_final.json               # Hasil evaluasi final model terpilih pada data uji
│
└── jobdesk/                               # Log kontribusi & rincian tugas per anggota
    ├── jobdesk_A.md                       # Formulasi & Desain Eksperimen (Suryani P. H.)
    ├── jobdesk_B.md                       # Manajemen Data & Praproses (Nugraheni D. A. P.)
    ├── jobdesk_C.md                       # Implementasi Model & Komputasi (Maulana S. H.)
    └── jobdesk_D.md                       # Evaluasi & Visualisasi Hasil (Anisa N. R.)
```

---

## 📊 Dataset & Fitur

Dataset yang digunakan adalah **UCI Dry Bean Dataset** ([UCI Machine Learning Repository #602](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)) yang awalnya terdiri atas **13.611 baris**. Setelah penghapusan **68 baris duplikat eksak** (seluruhnya pada kelas `HOROZ`), dataset bersih berjumlah **13.543 baris** (0 *missing value*, 16 fitur numerik, 7 kelas) dengan pembagian *stratified* **8.125 Latih / 2.709 Validasi / 2.709 Uji**.

### 1. Fitur Masukan (16 Dimensi Morfologi Numerik)
- **Dimensi & Luas**: `Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `ConvexArea`, `EquivDiameter`.
- **Rasio & Bentuk Geometris**: `AspectRation`, `Eccentricity`, `Extent`, `Solidity`, `roundness`, `Compactness`.
- **Faktor Bentuk Struktural**: `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`.

### 2. Kelas Target (7 Varietas Biji Kacang)
1. `BARBUNYA`
2. `BOMBAY`
3. `CALI`
4. `DERMASON`
5. `HOROZ`
6. `SEKER`
7. `SIRA`

---

## 🔬 Metodologi & Alur Eksperimen

1. **Pencegahan Kebocoran Data (*Data Leakage Prevention*)**:
   - Pembagian data dilakukan dengan skema **60% Latih (Train)**, **20% Validasi (Validation)**, dan **20% Uji (Test)** menggunakan *stratified sampling* (`random_state=42`).
   - Normalisasi menggunakan `StandardScaler` yang hanya di-*fit* pada data latih, kemudian di-*transform* ke data validasi dan data uji.
2. **Desain Eksperimen**:
   - **Eksperimen 1 (Arsitektur Hidden Layer)**: Membandingkan konfigurasi lapisan tersembunyi `(16,)`, `(64,)`, dan `(64, 32)` dengan optimizer Adam, fungsi aktivasi ReLU, dan `learning_rate_init=0.001`.
   - **Eksperimen 2 (Tuning Learning Rate)**: Menguji variasi `learning_rate_init` (0.001 vs 0.01) pada arsitektur terbaik dari E1.
   - **Eksperimen 3 (Model Pembanding/Baseline)**: Evaluasi model `DecisionTreeClassifier` sebagai tolok ukur algoritma non-neural network.
   - **Eksperimen 4 (Analisis Kurva Loss)**: Mengevaluasi grafik penurunan loss per epoch untuk memantau kecepatan konvergensi dan risiko *overfitting*.
3. **Protokol Evaluasi Final**:
   - Pemilihan model terbaik mutlak dilakukan berdasarkan performa pada **data validasi**.
   - Model terpilih hanya diuji **satu kali** pada **data uji** untuk menjamin validitas ilmiah hasil pengujian.

---

## 📈 Ringkasan Hasil Eksperimen

### 1. Hasil Evaluasi pada Data Validasi (E1 – E3)

| Kode Eksperimen | Model / Konfigurasi | Akurasi | Macro-F1 | Waktu Latih (detik) | Keterangan |
|:---|:---|:---:|:---:|:---:|:---|
| **E1** | MLP `(16,)` | 0.9302 | 0.9408 | 6.65 | Arsitektur ringkas |
| **E1** | **MLP `(64,)`** | **0.9342** | **0.9451** | **7.85** | **Terbaik pada Validasi** |
| **E1** | MLP `(64, 32)` | 0.9320 | 0.9427 | 10.20 | Kompleksitas lebih tinggi |
| **E2** | MLP `(64,)` [lr=0.001] | 0.9342 | 0.9451 | 7.86 | Konvergensi stabil |
| **E2** | MLP `(64,)` [lr=0.01] | 0.9335 | 0.9442 | 2.69 | Konvergensi cepat, loss fluktuatif |
| **E3** | Decision Tree (*Baseline*) | 0.8997 | 0.9122 | 0.23 | Waktu sangat cepat, akurasi lebih rendah |

### 2. Hasil Evaluasi Akhir pada Data Uji (*Unseen Test Set*)

Model terbaik yang terpilih adalah **MLP `(64,)`** dengan `learning_rate_init = 0.001`. Pengujian pada data uji menghasilkan:
- **Test Accuracy**: **92.29%** (0.9229)
- **Test Macro-F1**: **93.57%** (0.9357)

#### Temuan Utama Evaluasi:
- **Keunggulan MLP**: Model MLP berhasil mengungguli baseline Decision Tree sebesar **+3.45%** pada akurasi validasi dan **+3.29%** pada Macro-F1.
- **Analisis Kebingungan (*Confusion Analysis*)**: Kelas `BOMBAY` terklasifikasi sempurna (100% tepat karena dimensi morfologinya yang jauh lebih besar). Sementara itu, kesalahan klasifikasi terbanyak terjadi antara varietas `DERMASON` dan `SIRA`, yang mencerminkan kedekatan karakteristik bentuk kedua jenis kacang tersebut.

---

## 🚀 Panduan Menjalankan Proyek

### 1. Klon Repositori & Buat Virtual Environment
```bash
# Buat virtual environment Python
python -m venv .venv

# Aktivasi virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Aktivasi virtual environment (Linux/macOS)
source .venv/bin/activate
```

### 2. Pasang Dependensi
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Eksekusi Eksperimen
Jalankan notebook secara berurutan sesuai alur kerja:
1. `projek/01_data_audit_prep.ipynb`: Memeriksa dataset dan memverifikasi distribusi data.
2. `projek/02_mlp_experiments.ipynb`: Melatih seluruh variasi model MLP dan baseline, serta mengekspor hasil ke folder `hasil/`.
3. `projek/03_eval_visualization.ipynb`: Memvisualisasikan matriks kebingungan dan kurva konvergensi loss.

---

## ⚖️ Etika & Integritas Akademik

1. **Penggunaan Data**: Dataset UCI Dry Bean digunakan secara ketat untuk keperluan studi akademik non-komersial. Sumber dataset dicantumkan secara lengkap.
2. **Keterbatasan Klaim**: Kinerja model yang dilaporkan berlaku spesifik pada dataset tabular uji coba ini dan tidak diklaim merepresentasikan kondisi variabilitas pencahayaan/lingkungan riil di lapangan.
3. **Transparansi Komputasi & AI**: Seluruh eksperimen didasarkan pada *fixed random seed* (`SEED = 42`) demi menjamin asas reproduksibilitas. Penggunaan asisten komputasi/AI didokumentasikan secara transparan dalam log proyek.
