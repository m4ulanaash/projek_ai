# Lembar Kerja & Log Kontribusi: Anggota C

## 👤 Identitas Anggota
- **Nama**: Maulana Syarif Hidayatullah
- **NIM**: M0403241049
- **Peran**: Anggota C (Implementasi Algoritme Utama, Pengujian, dan Reproduksibilitas)
- **Mata Kuliah**: KOM1327 Kecerdasan Buatan (TA 2026/2027)

---

## 🎯 Ringkasan Tanggung Jawab
1. **Konfigurasi Global & Reproduksibilitas**: Mengembangkan berkas konfigurasi terpusat `src/config.py` untuk mengunci nilai `SEED = 42` serta rasio pemisahan data agar seluruh eksperimen dapat direproduksi secara deterministik.
2. **Implementasi Komputasi Model MLP**: Menyusun arsitektur dan skrip pelatihan `MLPClassifier` (scikit-learn) menggunakan fungsi aktivasi ReLU, optimizer Adam, dan pengaturan *batch processing*.
3. **Eksekusi Eksperimen Terstruktur**:
   - **Eksperimen 1 (E1)**: Menguji pengaruh kapasitas lapisan tersembunyi dengan konfigurasi `(16,)`, `(64,)`, dan `(64, 32)`.
   - **Eksperimen 2 (E2)**: Menguji pengaruh laju pembelajaran awal (`learning_rate_init` = 0.001 vs 0.01) pada arsitektur terbaik dari E1.
   - **Eksperimen 3 (E3)**: Mengimplementasikan model pembanding *baseline* menggunakan `DecisionTreeClassifier`.
4. **Pencatatan & Ekspor Artefak Komputasi**: Menghitung waktu pelatihan (*training time* dalam detik), mengekstraksi riwayat penurunan fungsi kerugian (`loss_curve_`), dan mengekspor seluruh artefak ke direktori `hasil/` (`ringkasan_validasi.csv`, `loss_curves.json`, `hasil_uji_final.json`).
5. **Evaluasi Tunggal Data Uji (*One-Time Test Evaluation*)**: Menjalankan pengujian akhir tepat satu kali pada himpunan data uji yang belum pernah dilihat model selama pelatihan dan validasi.

---

## 💻 Rancang Bangun Perangkat Lunak & Kode Eksperimen

### 1. Struktur Modul & Konfigurasi (`src/config.py`)
```python
SEED = 42
DATASET_ID = 602
TEST_SIZE = 0.40
VAL_TEST_RATIO = 0.50
```

### 2. Fungsi Wrapper Evaluasi Model (`evaluasi_model`)
Fungsi modular ini dirancang untuk memastikan pengukuran waktu dan metrik dilakukan secara seragam dan objektif:
```python
def evaluasi_model(nama, model, X_tr, y_tr, X_ev, y_ev):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    durasi = time.time() - t0
    pred = model.predict(X_ev)
    return {
        "eksperimen": nama,
        "accuracy": round(accuracy_score(y_ev, pred), 4),
        "macro_f1": round(f1_score(y_ev, pred, average="macro"), 4),
        "waktu_detik": round(durasi, 4),
        "model": model,
        "cm": confusion_matrix(y_ev, pred, labels=kelas_unik).tolist(),
        "loss_curve": getattr(model, "loss_curve_", [])
    }
```

---

## 🔬 Rekapitulasi Pelaksanaan Eksperimen

### 1. Hasil Eksperimen E1 (Variasi Ukuran Hidden Layer)
- `E1_MLP_(16,)`: Akurasi Val = **0.9302**, Macro-F1 = **0.9408**, Waktu = **6.65 detik**.
- `E1_MLP_(64,)`: Akurasi Val = **0.9342**, Macro-F1 = **0.9451**, Waktu = **7.85 detik** *(Konfigurasi Terbaik E1)*.
- `E1_MLP_(64, 32)`: Akurasi Val = **0.9320**, Macro-F1 = **0.9427**, Waktu = **10.20 detik**.
*Kesimpulan Teknis*: Arsitektur `(64,)` memberikan representasi paling efisien dan optimal, mengungguli arsitektur 2-layer `(64, 32)` yang membutuhkan komputasi lebih lama namun mengalami penurunan marjinal pada skor validasi.

### 2. Hasil Eksperimen E2 (Variasi Learning Rate pada MLP `(64,)`)
- `lr = 0.001`: Akurasi Val = **0.9342**, Macro-F1 = **0.9451**, Waktu = **7.86 detik** (Konvergen halus).
- `lr = 0.01`: Akurasi Val = **0.9335**, Macro-F1 = **0.9442**, Waktu = **2.69 detik** (Selesai lebih cepat namun loss berosilasi).

### 3. Hasil Eksperimen E3 (Baseline Decision Tree)
- `E3_Baseline_DecisionTree`: Akurasi Val = **0.8997**, Macro-F1 = **0.9122**, Waktu = **0.23 detik**.

### 4. Eksekusi Evaluasi Final Data Uji
Model terbaik yang dipilih berdasarkan Macro-F1 validasi adalah **`E1_MLP_(64,)`**. Model ini kemudian dievaluasi pada `X_test_s`:
- **Akurasi Data Uji**: **92.29%** (0.9229)
- **Macro-F1 Data Uji**: **93.57%** (0.9357)
- Hasil lengkap termasuk matriks kebingungan 7x7 diekspor ke `hasil/hasil_uji_final.json`.

---

## 🗓️ Jadwal Kerja & Log Kontribusi

| Rentang Waktu | Rencana Kerja Anggota C | Realisasi & Bukti Kontribusi | Status |
|:---|:---|:---|:---:|
| **26 – 30 Nov** | Membangun struktur proyek, kerangka notebook awal, serta skrip pengujian dasar | Berkas `src/config.py`, `requirements.txt`, dan kerangka notebook `projek/02_mlp_experiments.ipynb` berhasil dibuat | Selesai |
| **1 – 6 Des** | Menjalankan pelatihan 3 konfigurasi MLP (E1) dan baseline Decision Tree (E3) | Eksperimen E1 dan E3 berhasil dieksekusi; metrik validasi dan kurva loss terekam rapi | Selesai |
| **7 – 10 Des** | Mengeksekusi variasi learning rate (E2), menentukan model terbaik, dan melakukan uji final *test set* | Eksperimen E2 selesai; ekspor `ringkasan_validasi.csv`, `loss_curves.json`, dan `hasil_uji_final.json` tuntas | Selesai |
| **11 Des** | Uji coba menyeluruh eksekusi *end-to-end* notebook (*restart kernel & run all cells*) | Verifikasi tidak adanya galat (*error-free*) dan nilai metrik identik pada setiap eksekusi | Selesai |
| **12 Des** | Pengecekan akhir kesiapan kode dan dokumentasi teknis | Repositori siap digunakan dan dipresentasikan | Siap |

---

## 📋 Checklist Deliverables
- [x] Skrip konfigurasi terpusat `src/config.py` (`SEED = 42`).
- [x] Notebook implementasi lengkap `projek/02_mlp_experiments.ipynb`.
- [x] Berkas ekspor validasi `hasil/ringkasan_validasi.csv`.
- [x] Berkas riwayat kurva loss `hasil/loss_curves.json`.
- [x] Berkas hasil evaluasi data uji `hasil/hasil_uji_final.json`.
- [x] Lembar kerja `jobdesk/jobdesk_C.md`.
