# Lembar Kerja & Log Kontribusi: Anggota D

## 👤 Identitas Anggota
- **Nama**: Suryani Prayudia Handayani
- **NIM**: M0403241063
- **Peran**: Anggota D (Evaluasi, Visualisasi, Analisis Hasil, dan Integrasi Dokumentasi)
- **Mata Kuliah**: KOM1327 Kecerdasan Buatan (TA 2026/2027)

---

## 🎯 Ringkasan Tanggung Jawab
1. **Perancangan Evaluasi Metrik**: Menyusun kerangka evaluasi komprehensif yang tidak hanya bergantung pada *accuracy* tetapi juga *macro-averaged F1-score* guna mengakomodasi variasi jumlah sampel antarkelas.
2. **Visualisasi Data & Hasil Komputasi**: Mengembangkan visualisasi kurva penurunan *loss* per epoch, heatmap matriks kebingungan (*confusion matrix*), serta grafik komparasi akurasi versus waktu latih di `projek/03_eval_visualization.ipynb`.
3. **Analisis Kritis Hasil Eksperimen**: Menginterpretasikan fenomena teknis yang terjadi (misal: perbandingan performa MLP vs Baseline Decision Tree, dampak *learning rate*, dan analisis galat prediksi antarkelas).
4. **Integrasi Dokumentasi & Media Presentasi**: Mengintegrasikan laporan akhir proyek, merapikan struktur format dokumentasi, serta menyusun materi slide presentasi dan skenario demo.

---

## 📊 Analisis & Interpretasi Hasil Eksperimen

### 1. Komparasi Kinerja Model pada Data Validasi
Berdasarkan data yang tercatat di `hasil/ringkasan_validasi.csv`:

```text
Eksperimen                 Akurasi    Macro-F1    Waktu (detik)
E1_MLP_(16,)                0.9302      0.9408         6.65
E1_MLP_(64,)                0.9342      0.9451         7.85  <-- (Model Terbaik)
E1_MLP_(64, 32)             0.9320      0.9427        10.20
E2_MLP_(64,)_lr_0.001       0.9342      0.9451         7.86
E2_MLP_(64,)_lr_0.01        0.9335      0.9442         2.69
E3_Baseline_DecisionTree    0.8997      0.9122         0.23
```

#### Interpretasi Temuan:
- **Kapasitas Model (E1)**: Menambah neuron dari 16 ke 64 pada lapisan tunggal meningkatkan Macro-F1 dari 0.9408 menjadi 0.9451 (+0.43%). Namun, penambahan lapisan kedua `(64, 32)` justru menurunkan Macro-F1 menjadi 0.9427 dan menambah waktu pelatihan hingga 10.20 detik. Ini mengindikasikan arsitektur yang terlalu kompleks cenderung mulai mengalami *overfitting* ringan pada dataset tabular ini.
- **Tuning Laju Pembelajaran (E2)**: Penggunaan `learning_rate_init = 0.01` mempercepat waktu konvergensi secara drastis (2.69 detik vs 7.86 detik), namun menghasilkan Macro-F1 yang sedikit lebih rendah (0.9442) karena lonjakan gradien yang terlalu besar pada saat mendekati minimum global fungsi loss.
- **Keunggulan MLP terhadap Baseline (E3)**: Model MLP `(64,)` mengungguli *Decision Tree* dengan selisih yang sangat signifikan: **+3.45% pada akurasi** dan **+3.29% pada Macro-F1**. Decision Tree rentan membuat batasan keputusan ortogonal (*axis-aligned splits*) yang kurang fleksibel dalam menangkap relasi kombinasi non-linear dari rasio morfologi kacang.

---

### 2. Analisis Matriks Kebingungan (*Confusion Matrix*) Data Uji
Dari evaluasi final satu kali pada data uji (`hasil/hasil_uji_final.json`), diperoleh matriks prediksi berikut:

| True \ Pred | BARBUNYA | BOMBAY | CALI | DERMASON | HOROZ | SEKER | SIRA | Akurasi Kelas |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BARBUNYA** | **241** | 0 | 9 | 0 | 2 | 7 | 5 | 91.29% |
| **BOMBAY** | 0 | **104** | 0 | 0 | 0 | 0 | 0 | **100.00%** |
| **CALI** | 10 | 0 | **310** | 0 | 6 | 0 | 0 | 95.09% |
| **DERMASON** | 0 | 0 | 0 | **657** | 0 | 11 | 42 | 92.54% |
| **HOROZ** | 0 | 0 | 5 | 3 | **373** | 0 | 5 | 96.63% |
| **SEKER** | 1 | 0 | 0 | 7 | 0 | **384** | 14 | 94.58% |
| **SIRA** | 2 | 0 | 1 | 56 | 15 | 9 | **444** | 84.25% |

#### Pola Kesalahan Klasifikasi:
1. **Klasifikasi Sempurna pada `BOMBAY`**:
   - Seluruh 104 sampel kelas `BOMBAY` terprediksi dengan benar (100% presisi dan recall). Hal ini disebabkan oleh fitur fisik varietas Bombay yang memiliki nilai `Area` dan `Perimeter` jauh melampaui varietas lainnya, sehingga pemisahannya sangat tegas di ruang fitur.
2. **Tumpang Tindih (*Confusion*) Terbesar: `DERMASON` vs `SIRA`**:
   - Terdapat **56 sampel `SIRA`** yang salah diklasifikasikan sebagai `DERMASON`, dan sebaliknya **42 sampel `DERMASON`** terprediksi sebagai `SIRA`.
   - Hal ini disebabkan oleh kemiripan morfologi geometris (rasio aspek, kebulatan, dan kepadatan) yang sangat berdekatan antara kedua varietas tersebut pada data tabular.

---

## 🗓️ Jadwal Kerja & Log Kontribusi

| Rentang Waktu | Rencana Kerja Anggota D | Realisasi & Bukti Kontribusi | Status |
|:---|:---|:---|:---:|
| **26 – 30 Nov** | Menyiapkan template pelaporan hasil, skema tabel metrik evaluasi, dan kerangka visualisasi | Template tabel validasi dan standar format visualisasi disepakati bersama tim | Selesai |
| **1 – 6 Des** | Membangun visualisasi awal, memverifikasi keterbacaan data loss curve hasil eksperimen E1 & E3 | Pembuatan grafik loss per epoch awal dan perbandingan bar chart akurasi model | Selesai |
| **7 – 10 Des** | Menganalisis kurva konvergensi E2, menghitung metrik pengujian final, membuat heatmap confusion matrix | Analisis mendalam terhadap tumpang tindih kelas Dermason-Sira dan keunggulan MLP disusun | Selesai |
| **11 Des** | Penyusunan slide presentasi kelompok, finalisasi dokumen laporan, dan gladi presentasi | Bahan paparan presentasi diselesaikan dengan visual grafik hasil evaluasi yang jelas | Selesai |
| **12 Des** | Tinjauan akhir integrasi seluruh dokumen sebelum batas pengumpulan | Laporan dan berkas hasil siap diserahkan | Siap |

---

## 📋 Checklist Deliverables
- [x] Struktur evaluasi metrik (Accuracy, Macro-F1, Confusion Matrix, Training Duration).
- [x] Analisis mendalam perbandingan E1, E2, dan E3 pada lembar `jobdesk/jobdesk_D.md`.
- [x] Analisis pola kesalahan klasifikasi dan matriks kebingungan data uji.
- [x] Integrasi hasil numerik ke dalam `README.md` repositori.
- [x] Penyusunan draf slide presentasi proyek akhir.
