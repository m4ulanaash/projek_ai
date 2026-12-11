# Lembar Kerja & Log Kontribusi: Anggota C

## 👤 Identitas Anggota
- **Nama**: Maulana Syarif Hidayatullah
- **NIM**: M0403241049
- **Peran**: Anggota C (Implementasi Algoritme Utama, Pengujian, dan Reproduksibilitas)
- **Mata Kuliah**: KOM1327 Kecerdasan Buatan (TA 2026/2027)

---

## 🎯 Ringkasan Tanggung Jawab
1. **Konfigurasi Global & Reproduksibilitas**: Mengelola berkas konfigurasi terpusat `src/config.py` (`SEED = 42`, `MAX_ITER = 500`, `N_SPLITS_CV = 5`, rasio *split* `60/20/20`) agar seluruh eksperimen deterministik dan reproduksibel.
2. **Data Cleaning & Anti-Data Leakage**: Menghapus 68 baris duplikat eksak (seluruhnya pada kelas `HOROZ`) sebelum pembagian data (`13.611 -> 13.543` baris) dan memverifikasi **0 duplikat lintas split**, serta membungkus `StandardScaler` dan `SMOTE` di dalam `Pipeline` agar tidak terjadi kebocoran data pada validasi silang maupun *hold-out*.
3. **Validasi Silang (*Stratified 5-Fold CV*) & Analisis Overfitting/Underfitting**: Mengevaluasi stabilitas model lintas *fold* (`Train` vs `CV Val` dan *generalization gap*) serta melacak kurva *Train vs Validation Loss & Accuracy* per *epoch*.
4. **Eksekusi 2 Skenario Eksperimen (Tanpa Resampling vs Dengan SMOTE)**:
   - **Skenario A — Data Asli (Imbalanced)** dan **Skenario B — SMOTE (Resampling pada Train Set)**: masing-masing menjalankan **E1** `(16,)`, `(64,)`, `(64, 32)`, **E2** (`lr = 0.001` vs `0.01` pada arsitektur terbaik 5-Fold CV), dan **E3** (*Baseline* `DecisionTreeClassifier`).
5. **Evaluasi Final Data Uji (*One-Time Test Evaluation*) & Analisis Confusion Matrix**: Menguji model MLP terbaik (Original & SMOTE) serta Decision Tree (Original & SMOTE) tepat satu kali pada `X_test_s`, lengkap dengan analisis *misclassification* terbanyak antarkelas.
6. **Analisis Feature Importance (SHAP & LIME) + Kembali ke Data**: Menghitung kepentingan fitur global & per kelas MLP menggunakan **SHAP (`KernelExplainer`)**, membandingkannya dengan **Decision Tree (Gini & `TreeExplainer`)**, melakukan penjelasan lokal **LIME**, serta mengembalikannya ke statistik morfologi asli tiap varietas.

---

## 💻 Konfigurasi Global (`src/config.py`)

```python
SEED = 42
DATASET_ID = 602
TEST_SIZE = 0.40
VAL_TEST_RATIO = 0.50
MAX_ITER = 500
N_SPLITS_CV = 5
```

---

## 🔬 Rekapitulasi Hasil Eksperimen (Pasca Revisi Evaluasi Dosen)

### 1. Hasil Stratified 5-Fold Cross-Validation & Diagnosis Overfitting/Underfitting (`hasil/cv_results.csv`)

| Skenario | Model | CV Train F1 | CV Val F1 (± std) | Gap F1 | Status Fit |
|:---|:---|:---:|:---:|:---:|:---|
| **Tanpa Resampling** | `E1_MLP_(16,)` | 0.9480 | 0.9411 ± 0.0046 | 0.0069 | Good Fit |
| **Tanpa Resampling** | **`E1_MLP_(64,)`** | **0.9572** | **0.9443 ± 0.0034** | **0.0129** | **Good Fit (Terbaik CV)** |
| **Tanpa Resampling** | `E1_MLP_(64, 32)` | 0.9634 | 0.9402 ± 0.0034 | 0.0233 | Overfitting Ringan |
| **Tanpa Resampling** | `E2_MLP_(64,)_lr_0.01` | 0.9581 | 0.9436 ± 0.0073 | 0.0145 | Good Fit |
| **Tanpa Resampling** | `E3_Baseline_DecisionTree` | 1.0000 | 0.9115 ± 0.0049 | 0.0885 | **Overfitting Signifikan** |
| **SMOTE** | `E1_MLP_(16,)` | 0.9472 | 0.9395 ± 0.0024 | 0.0076 | Good Fit |
| **SMOTE** | **`E1_MLP_(64,)`** | **0.9601** | **0.9419 ± 0.0041** | **0.0182** | **Good Fit (Terbaik CV SMOTE)** |
| **SMOTE** | `E1_MLP_(64, 32)` | 0.9706 | 0.9392 ± 0.0036 | 0.0314 | Overfitting Ringan |
| **SMOTE** | `E2_MLP_(64,)_lr_0.01` | 0.9575 | 0.9368 ± 0.0048 | 0.0206 | Overfitting Ringan |
| **SMOTE** | `E3_Baseline_DecisionTree` | 1.0000 | 0.9105 ± 0.0062 | 0.0895 | **Overfitting Signifikan** |

*Temuan Kritis*:
- `DecisionTreeClassifier` tanpa *pruning* menghafal data latih (`Train F1 = 1.0000`) tetapi turun tajam di validasi (`0.9115`, *gap* `0.0885` -> **Overfitting Signifikan**).
- `MLP_(64,)` memiliki skor CV tertinggi dengan *generalization gap* sangat kecil (`0.0129`) dan kurva *train vs val loss* yang berimpit rapat (**Good Fit**). Arsitektur lebih dalam `(64, 32)` mulai mengalami **overfitting ringan** (*gap* `0.0233` Original, `0.0314` SMOTE).

---

### 2. Perbandingan Hold-Out & Evaluasi Final Test Set: Tanpa Resampling vs SMOTE (`hasil/hasil_uji_final.json`)

Model terpilih berdasarkan 5-Fold CV adalah **`E1_MLP_(64,)`** (`lr=0.001`). Evaluasi satu kali pada **2.709 sampel uji bersih**:

| Model (Test Set) | Test Accuracy | Test Macro-F1 | Total Salah Prediksi |
|:---|:---:|:---:|:---:|
| **MLP `(64,)` — Tanpa Resampling (Terbaik)** | **0.9280** | **0.9383** | **195** |
| MLP `(64,)` — Dengan SMOTE | 0.9221 | 0.9337 | 211 |
| Baseline Decision Tree — Tanpa Resampling | 0.8918 | 0.9061 | 293 |
| Baseline Decision Tree — Dengan SMOTE | 0.8889 | 0.9029 | 301 |

*Analisis Dampak Imbalance & SMOTE*:
- Kelas minoritas paling kecil (`BOMBAY`, 3.84% data) sudah terklasifikasi sempurna (**100% recall & F1**) bahkan **tanpa SMOTE** karena ukuran fisiknya terpisah jauh dari varietas lain.
- Penerapan **SMOTE** sedikit meningkatkan *recall* kelas minoritas menengah (`BARBUNYA`: `91.32% -> 91.70%`; `HOROZ`: `94.62% -> 94.89%`), namun menurunkan *recall* `SIRA` (`87.86% -> 84.63%`, kesalahan `SIRA -> DERMASON` naik dari 46 ke 58) serta memperlebar *gap* latih–validasi karena sampel sintetis di area tumpang tindih (*boundary*) menambah *noise*.
- **MLP `(64,)` mengungguli Decision Tree sebesar +3.62% Akurasi dan +3.22% Macro-F1** pada *test set* (mengurangi 98 kesalahan klasifikasi, terutama pasangan `DERMASON <-> SIRA` dan `BARBUNYA <-> CALI`).

---

### 3. Analisis Feature Importance (SHAP & LIME): MLP vs Decision Tree (`hasil/feature_importance_comparison.csv`)

- **Peringkat #1 sama pada kedua model**: **`ShapeFactor1`** (MLP SHAP: `13.11%`, DT Gini: `23.05%`), diikuti irisan kuat pada **`roundness`** (#2 MLP SHAP `10.20%`, #5 DT Gini `7.39%`).
- **Perbedaan mencolok (Spearman $\rho = -0.188$)**:
  - **MLP (SHAP)** mendistribusikan bobot secara merata pada kombinasi non-linear fitur morfologi: Top-5 = `ShapeFactor1` (13.1%), `roundness` (10.2%), `AspectRation` (9.0%), `ConvexArea` (8.7%), `ShapeFactor2` (8.0%).
  - **Decision Tree (Gini)** memusatkan **77.2% bobot** hanya pada 4 fitur (`ShapeFactor1` 23.1%, `ShapeFactor3` 21.8%, `MajorAxisLength` 18.1%, `Perimeter` 14.2%) dan hampir mengabaikan fitur yang berkorelasi erat seperti `AspectRation` (0.4%, #16) dan `Area` (0.5%, #15) akibat sifat *greedy axis-aligned split* saat menghadapi multikolinearitas.
- **Kembali ke Data Asli & LIME**:
  - `BOMBAY` dipisahkan tegas oleh `Area` & `ConvexArea` (rata-rata `Perimeter` 1585.6 vs varietas lain <1060; LIME `p = 1.000`).
  - `HOROZ` didorong oleh `AspectRation` tinggi (bentuk lonjong), `SEKER` oleh `roundness` tertinggi (`0.9445`).
  - Kesalahan terbanyak (`SIRA -> DERMASON`, 46 sampel) dijelaskan secara lokal oleh LIME pada sampel uji #44 (`SIRA` berukuran lebih kecil dari rata-rata dengan `ShapeFactor1 = 0.0073` & `MinorAxisLength = 174.0`, masuk ke zona karakteristik `DERMASON`).

---

## 📋 Checklist Deliverables Anggota C (Updated)
- [x] Skrip konfigurasi terpusat `src/config.py` (`SEED = 42`, `MAX_ITER = 500`, `N_SPLITS_CV = 5`).
- [x] Pembaruan dependensi `requirements.txt` (`imbalanced-learn`, `shap`, `lime`, `scipy`).
- [x] Notebook eksperimen terverifikasi *end-to-end* `projek/02_mlp_experiments.ipynb`.
- [x] Artefak kompatibel Anggota D: `hasil/ringkasan_validasi.csv`, `hasil/loss_curves.json`, `hasil/hasil_uji_final.json`, `hasil/prediksi_validasi.csv`, `hasil/prediksi_uji.csv`.
- [x] Artefak revisi evaluasi dosen:
  - `hasil/cv_results.csv` & `hasil/train_val_curves.json`
  - `hasil/ringkasan_validasi_lengkap.csv` & `hasil/perbandingan_smote_per_kelas.csv`
  - `hasil/feature_importance_comparison.csv`, `hasil/shap_per_kelas_mlp.csv`, `hasil/profil_fitur_top_per_kelas.csv`, `hasil/lime_sample_explanations.json`
  - `hasil/analisis_confusion_matrix_test.csv`
  - Grafik: `02_train_val_overfitting_check.png`, `02_perbandingan_original_vs_smote.png`, `02_confusion_matrix_perbandingan.png`, `02_feature_importance_mlp_vs_dt.png`, `02_shap_per_kelas_mlp.png`, `02_lime_local_explanation.png`.
- [x] Pembaruan lembar kerja `jobdesk/jobdesk_C.md`.
