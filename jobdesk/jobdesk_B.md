# Lembar Kerja & Log Kontribusi: Anggota B

## 👤 Identitas Anggota
- **Nama**: Nugraheni Dwi Ayu Putri
- **NIM**: M0403241012
- **Peran**: Anggota B (Pengumpulan/Persiapan Data dan Representasi Input)
- **Mata Kuliah**: KOM1327 Kecerdasan Buatan (TA 2026/2027)

---

## 🎯 Ringkasan Tanggung Jawab
1. **Akuisisi Dataset**: Mengambil data dari UCI Machine Learning Repository (*Dry Bean Dataset*, ID 602) secara terprogram melalui pustaka `ucimlrepo` serta menyiapkan skema pencadangan (*mirror/local caching*) pada folder `data/`.
2. **Audit Integritas Data**: Memeriksa volume data (13.611 observasi), tipe data seluruh atribut, keberadaan nilai hilang (*missing values*), duplikasi data, dan distribusi frekuensi setiap kelas target.
3. **Pemisahan Data (*Dataset Splitting*)**: Membagi data ke dalam tiga himpunan terpisah: **Data Latih (60%)**, **Data Validasi (20%)**, dan **Data Uji (20%)** menggunakan metode *Stratified Sampling* berdasarkan label target dengan `random_state=42`.
4. **Standardisasi & Pencegahan Kebocoran Data (*Anti-Data Leakage*)**: Menerapkan transformasi `StandardScaler` di mana parameter statistik ($\mu$ dan $\sigma$) **hanya dihitung (*fit*) pada data latih**, kemudian diterapkan (*transform*) pada data validasi dan uji.

---

## 📊 Karakteristik & Representasi Data

### 1. Profil Dataset
- **Sumber Data**: UCI Machine Learning Repository (Dataset ID: 602).
- **Jumlah Observasi**: 13.611 baris data biji kacang.
- **Jumlah Fitur**: 16 fitur numerik bertipe `float64` / `int64`.
- **Target**: 7 kelas kategorikal jenis kacang kering.

### 2. Rincian 16 Fitur Morfologi Masukan
| No | Nama Fitur | Tipe Data | Deskripsi Geometris |
|:--:|:---|:---:|:---|
| 1 | `Area` | Integer/Float | Luas area zona biji kacang dalam piksel. |
| 2 | `Perimeter` | Float | Panjang keliling batas tepi biji kacang. |
| 3 | `MajorAxisLength` | Float | Panjang sumbu utama elips ekuivalen. |
| 4 | `MinorAxisLength` | Float | Panjang sumbu minor elips ekuivalen. |
| 5 | `AspectRation` | Float | Rasio sumbu utama terhadap sumbu minor ($L_{maj} / L_{min}$). |
| 6 | `Eccentricity` | Float | Eksentrisitas elips ekuivalen (kebulatan elips). |
| 7 | `ConvexArea` | Integer/Float | Jumlah piksel terkecil poligon cembung yang melingkupi biji. |
| 8 | `EquivDiameter` | Float | Diameter lingkaran dengan luas setara area biji ($\sqrt{4 \cdot \text{Area} / \pi}$). |
| 9 | `Extent` | Float | Rasio luas piksel biji terhadap kotak pembatas (*bounding box*). |
| 10 | `Solidity` | Float | Rasio area biji terhadap convex area ($\text{Area} / \text{ConvexArea}$). |
| 11 | `roundness` | Float | Tingkat kebulatan biji ($4 \pi \cdot \text{Area} / \text{Perimeter}^2$). |
| 12 | `Compactness` | Float | Rasio kekompakan bentuk ($\text{EquivDiameter} / \text{MajorAxisLength}$). |
| 13 | `ShapeFactor1` | Float | Faktor bentuk dimensi 1 ($L_{maj} / \text{Area}$). |
| 14 | `ShapeFactor2` | Float | Faktor bentuk dimensi 2 ($L_{min} / \text{Area}$). |
| 15 | `ShapeFactor3` | Float | Faktor bentuk dimensi 3 ($\text{Area} / (L_{maj}/2)^2 \cdot \pi$). |
| 16 | `ShapeFactor4` | Float | Faktor bentuk dimensi 4 ($\text{Area} / ((L_{maj}/2) \cdot (L_{min}/2) \cdot \pi)$). |

### 3. Distribusi Kelas Target
Kelas memiliki variasi jumlah sampel alami (*imbalanced* moderat):
1. `DERMASON`: 3.546 sampel (~26.05%)
2. `SIRA`: 2.636 sampel (~19.37%)
3. `SEKER`: 2.027 sampel (~14.89%)
4. `HOROZ`: 1.928 sampel (~14.16%)
5. `CALI`: 1.630 sampel (~11.98%)
6. `BARBUNYA`: 1.322 sampel (~9.71%)
7. `BOMBAY`: 522 sampel (~3.84%)

---

## 🛠️ Pipeline Rekayasa & Praproses Data

### 1. Skema Pembagian Bertahap (60 : 20 : 20)
Untuk memastikan model tidak pernah melihat data uji sebelum tahap evaluasi akhir:
```python
# Tahap 1: Pisahkan 40% untuk gabungan validasi dan uji
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.40, stratify=y, random_state=SEED
)
# Tahap 2: Bagi rata 40% menjadi 20% validasi dan 20% uji
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)
```
*Catatan*: Penggunaan argumen `stratify=y` memastikan bahwa proporsi ketujuh kelas pada subset latih, validasi, dan uji tetap seimbang dan mewakili populasi asli.

### 2. Standardisasi Fitur Z-Score
Karena fitur memiliki skala yang sangat berbeda (misal `Area` ribuan piksel vs `ShapeFactor1` bernilai desimal kecil), standardisasi sangat krusial bagi MLP agar gradien tidak mendominasi atau menghilang (*exploding/vanishing gradients*):
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
```python
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)  # Fit HANYA pada data latih
X_val_s   = scaler.transform(X_val)        # Transformasi menggunakan parameter train
X_test_s  = scaler.transform(X_test)       # Transformasi menggunakan parameter train
```

---

## 🗓️ Jadwal Kerja & Log Kontribusi

| Rentang Waktu | Rencana Kerja Anggota B | Realisasi & Bukti Kontribusi | Status |
|:---|:---|:---|:---:|
| **26 – 30 Nov** | Unduh dataset, lakukan pemeriksaan statistik awal, susun modul split data dan *scaling* | Dataset berhasil diambil, disimpan lokal di `data/dry_bean.csv`, modul praproses divalidasi | Selesai |
| **1 – 6 Des** | Finalisasi pipeline praproses data, dokumentasikan struktur input pada `projek/01_data_audit_prep.ipynb` | Verifikasi integritas data: 0 missing values, memastikan tidak terjadi kebocoran statistik mean/std | Selesai |
| **7 – 10 Des** | Tinjau ulang representasi data, verifikasi kestabilan array data hasil scaling untuk eksperimen E1–E3 | Koordinasi dengan Anggota C untuk memastikan konsistensi dimensi array input $(N, 16)$ | Selesai |
| **11 Des** | Tinjauan silang (*peer review*) laporan, pengecekan reproduksibilitas pemuatan data | Memastikan skrip pengunduhan fallback berjalan baik jika API UCI mengalami *downtime* | Selesai |
| **12 Des** | Pembersihan folder artefak data dan pengarsipan luaran proyek | Berkas data bersih dan terorganisir | Siap |

---

## 📋 Checklist Deliverables
- [x] Salinan berkas lokal `data/dry_bean.csv` berintegritas utuh (13.611 baris).
- [x] Logika praproses anti-*data leakage* menggunakan `StandardScaler`.
- [x] Implementasi *stratified split* 60% Train, 20% Val, 20% Test dengan `SEED=42`.
- [x] Dokumentasi audit data dan penjelasan 16 fitur morfologi di `jobdesk/jobdesk_B.md`.
- [x] Pengecekan kompatibilitas input dengan notebook eksperimen Anggota C.
