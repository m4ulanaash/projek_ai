# Lembar Kerja & Log Kontribusi: Anggota A

## 👤 Identitas Anggota
- **Nama**: Suryani Prayudia Handayani
- **NIM**: M0403241063
- **Peran**: Anggota A (Formulasi Masalah, Tinjauan Metode, dan Perancangan Eksperimen)
- **Mata Kuliah**: KOM1327 Kecerdasan Buatan (TA 2026/2027)

---

## 🎯 Ringkasan Tanggung Jawab
1. **Formulasi Masalah**: Mendefinisikan masalah pemilahan biji kacang secara matematis sebagai permasalahan klasifikasi terawasi multi-kelas (*multi-class supervised classification*).
2. **Tinjauan Pustaka & Landasan Teori**: Menyusun kajian teoretis mendalam mengenai arsitektur *Artificial Neural Network* (ANN), spesifiknya *Multilayer Perceptron* (MLP), fungsi aktivasi, fungsi loss, serta mekanisme optimasi *backpropagation*.
3. **Perancangan Protokol Eksperimen**: Menentukan skenario eksperimen (E1 hingga E4), strategi pembagian dataset, parameter kendali, metrik keberhasilan, dan aturan pengujian anti-*data leakage*.
4. **Penyusunan Proposal & Etika Akademik**: Memimpin penulisan proposal proyek dan merumuskan batasan serta pertimbangan etika penggunaan data dan kecerdasan buatan.

---

## 📚 Landasan Teori & Formulasi Masalah

### 1. Formulasi Masalah Matematis
Diberikan himpunan data berlabel $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$, di mana:
- Vektor masukan $\mathbf{x}_i \in \mathbb{R}^{16}$ merepresentasikan 16 fitur morfologi geometris biji kacang.
- Label target $y_i \in \{1, 2, \dots, 7\}$ merepresentasikan 7 varietas kacang kering: `Seker`, `Barbunya`, `Bombay`, `Cali`, `Dermason`, `Horoz`, dan `Sira`.
- Tujuannya adalah memetakan fungsi non-linear $\hat{y} = f(\mathbf{x}; \boldsymbol{\theta})$ menggunakan jaringan saraf tiruan berbobot $\boldsymbol{\theta}$ untuk meminimalkan ketidaksesuaian antara probabilitas prediksi dengan label sebenarnya.

### 2. Aliran Komputasi Multilayer Perceptron (MLP)
- **Lapisan Input**: Menerima 16 fitur masukan yang telah dinormalisasi.
- **Lapisan Tersembunyi (*Hidden Layer*)**:
  Untuk setiap neuron $j$ pada lapisan tersembunyi:
  $$z_j = \sum_{i=1}^{d} w_{ji} x_i + b_j$$
  Aktivasi non-linear menggunakan **Rectified Linear Unit (ReLU)**:
  $$a_j = \text{ReLU}(z_j) = \max(0, z_j)$$
- **Lapisan Output & Softmax**:
  Lapisan keluaran terdiri dari 7 neuron linear yang diubah menjadi distribusi probabilitas melalui fungsi **Softmax**:
  $$P(y = k \mid \mathbf{x}) = \frac{e^{z_k}}{\sum_{j=1}^{7} e^{z_j}}, \quad k \in \{1, \dots, 7\}$$
- **Fungsi Kerugian (*Loss Function*)**:
  Menggunakan *Categorical Cross-Entropy Loss*:
  $$\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{N} \sum_{i=1}^N \sum_{k=1}^7 y_{ik} \log(\hat{y}_{ik})$$
- **Algoritma Optimasi**:
  Pembaruan bobot $\boldsymbol{\theta}$ dilakukan melalui *backpropagation* turunan rantai (*chain rule*) dan algoritma **Adam** (*Adaptive Moment Estimation*) yang menggabungkan momentum orde pertama dan estimasi variansi gradien orde kedua.

---

## 🧪 Rancangan Protokol Eksperimen

| Skenario | Fokus Uji | Konfigurasi Model | Parameter Tetap | Tujuan Evaluasi |
|:---|:---|:---|:---|:---|
| **E1** | Kapasitas Arsitektur | (1) Hidden Layer `(16,)`<br>(2) Hidden Layer `(64,)`<br>(3) Hidden Layer `(64, 32)` | `solver='adam'`, `activation='relu'`, `lr=0.001`, `max_iter=300`, `random_state=42` | Menemukan kedalaman dan lebar lapisan optimal tanpa *overfitting*. |
| **E2** | Laju Pembelajaran | `learning_rate_init` = `0.001` vs `0.01` | Arsitektur terbaik dari E1 | Menilai pengaruh *step size* terhadap kestabilan dan kecepatan konvergensi. |
| **E3** | Model Pembanding | `DecisionTreeClassifier(random_state=42)` | Fitur masukan dan data latih/validasi identik | Membandingkan keunggulan representasi non-linear ANN terhadap model pohon keputusan. |
| **E4** | Dinamika Pelatihan | Analisis kurva loss (`loss_curve_`) | Seluruh model ANN E1 & E2 | Mengidentifikasi titik jenuh pelatihan dan gejala *plateau* atau osilasi. |

### Aturan Ketat Pengujian:
1. **Pemisahan Validasi vs Pengujian**: Pemilihan model terbaik mutlak dilakukan pada data validasi (20%).
2. **One-Time Final Testing**: Data uji (20%) hanya dievaluasi **satu kali** setelah model terbaik diputuskan untuk menghindari kebocoran bias pemilihan model.
3. **Metrik Utama**: `Accuracy`, `Macro-F1` (mengingat adanya variasi frekuensi kelas antar varietas), dan `Confusion Matrix`.

---

## 🗓️ Jadwal Kerja & Log Kontribusi

| Rentang Waktu | Rencana Kerja Anggota A | Realisasi & Bukti Kontribusi | Status |
|:---|:---|:---|:---:|
| **26 – 30 Nov** | Perumusan proposal, latar belakang, rumusan masalah, dan rancangan eksperimen | Proposal selesai disusun, disetujui tim, dan memuat spesifikasi eksperimen E1–E4 | Selesai |
| **1 – 6 Des** | Menulis draf Bab Metode: kajian arsitektur MLP, fungsi aktivasi ReLU, Softmax, dan optimasi Adam | Menghasilkan penjelasan teoritis alur komputasi maju dan mundur (*forward/backward pass*) | Selesai |
| **7 – 10 Des** | Menyusun bagian etika akademik, keterbatasan model, pembahasan hasil dari sudut pandang teoretis | Merumuskan analisis mengapa MLP `(64,)` lebih unggul dari `(16,)` dan perbandingan terhadap *Decision Tree* | Selesai |
| **11 Des** | Tinjauan silang (*peer review*) antarbab, memvalidasi konsistensi penjelasan metode dengan kode | Memastikan terminologi di laporan sinkron dengan output skrip Anggota C dan visualisasi Anggota D | Selesai |
| **12 Des** | Finalisasi berkas proposal/laporan proyek sebelum pengumpulan akhir | Koordinasi penyerahan luaran akhir | Siap |

---

## 📋 Checklist Deliverables
- [x] Dokumen Proposal Proyek KOM1327 bagian Latar Belakang & Rumusan Masalah.
- [x] Desain protokol eksperimen E1 hingga E4 dengan variabel kontrol terstandar.
- [x] Dokumentasi formulasi matematis MLP (Input, Hidden, Output, Loss, Backpropagation).
- [x] Tinjauan etika dan batasan penggunaan data dan model.
- [x] Berkas `jobdesk/jobdesk_A.md` terintegrasi pada repositori.
