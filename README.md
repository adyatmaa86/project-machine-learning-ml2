# Dokumentasi Kode: Data Cleaning, EDA, dan ExDA (Prediksi Penyakit Kardiovaskular)

Dokumen ini berisi penjelasan terstruktur mengenai alur logika, fungsi teknis, dan metodologi dari setiap cell kode di dalam file [`T2_Kelompok1_Notebook.ipynb`](file:///d:/matkul%20smt%205/machine%20learning/T2_Kelompok01_PrediksiPenyakitJantung/T2_Kelompok1_Notebook.ipynb).

---

## 1. Ikhtisar Alur Kerja (Pipeline Architecture)

Proses dalam notebook terbagi menjadi tiga fase utama:
1. **Data Cleaning & Anti-Data-Leakage Safeguard** (Cell 0 – 7)
2. **Exploratory Data Analysis / EDA** (Cell E1 – E7)
3. **Explanatory Data Analysis / ExDA** (Dashboard 1 Halaman Eksekutif)

```
[dataset_raw.csv] 
       │
       ▼
[0. Setup & Param] ───> [1. Inspeksi Mentah] ───> [2. Eliminasi Kolom Uninformative (id)]
                                                              │
                                                              ▼
                                              [3a. Split Train / Test (80:20)]  <-- Safeguard Zero Leakage
                                                              │
       ┌──────────────────────────────────────────────────────┴──────────────────────────────────────────────────────┐
       ▼                                                                                                             ▼
[Data Train]                                                                                                    [Data Test]
   │  • Flag nilai di luar rentang klinis -> NaN                                                                    │  • Flag nilai di luar rentang klinis -> NaN
   │  • Hitung median/mean imputasi                                                                                 │  • Terapkan nilai imputasi dari Train
   │  • Deduplikasi baris                                                                                           │  • Hapus duplikasi yang sama dengan Train
   │  • Hitung pagar IQR (capping)                                                                                  │  • Terapkan batas capping IQR dari Train
   │  • Feature Engineering (age_years, bmi, map, pulse_pressure, bp_category)                                      │  • Feature Engineering yang sama
   ▼                                                                                                                ▼
[Data Train Bersih] ──────────────────────────┐               [Data Test Bersih]
   │                                           │                      │
   ▼                                           ▼                      ▼
[EDA (E1 - E7)]                     [train_clean.csv]          [test_clean.csv]
   • E1: Distribusi Target & Ringkasan         │                      │
   • E2: Sebaran Usia (Histogram & KDE)        │                      │ (Siap untuk evaluasi
   • E3: Sebaran BMI & Ambang Obesitas         │                      │  pemodelan berikutnya
   • E4: Sebaran Tekanan Darah                 ▼                      │  tanpa leakage)
   • E5: Bivariate Analysis & Uji Statistik   [ExDA Dashboard (1 Halaman)]
   • E6: Heatmap Korelasi Spearman            (KPI, Peringkat Risiko, Donut,
   • E7: Uji Multikolinearitas (VIF)           Line Usia, Stacked Bar BMI)
```

---

## 2. Penjelasan Rinci Kode Per Cell

### BAGIAN I & II: Setup, Konfigurasi, dan Inspeksi Awal

#### Cell 02 — Setup Lingkungan & Konfigurasi Parameter
- **Fungsi:** Mengimpor pustaka utama (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `statsmodels`).
- **Parameter Kunci:**
  - `SEED = 42`: Mengunci generator angka acak untuk menjamin reproduktibilitas hasil pembagian dataset dan model.
  - `TEST_SIZE = 0.20`: Alokasi 20% data untuk evaluasi independen (uji).
  - `TARGET = "cardio"`: Menentukan atribut target klasifikasi.
  - `VALID_RANGE`: Menetapkan pagar kendali mutu fisiologis untuk orang dewasa:
    - Tinggi badan: 120 – 220 cm
    - Berat badan: 30 – 200 kg
    - Tekanan darah sistolik (`ap_hi`): 70 – 250 mmHg
    - Tekanan darah diastolik (`ap_lo`): 40 – 150 mmHg
  - `SKEW_THRESHOLD = 0.5`: Ambang kemiringan; jika $|skew| > 0.5$, imputasi menggunakan **median**, jika simetris menggunakan **mean**.
  - `CAP_METHOD = "iqr"`: Metode penanganan nilai pencilan menggunakan pagar batas IQR.

#### Cell 04 — Inspeksi Struktur Data Mentah
- **Fungsi:** Memuat file `data/dataset_raw.csv` (dengan penanganan pemisah `;` maupun `,`), memeriksa dimensi (70.000 baris × 13 kolom), tipe data, jumlah nilai unik, ketiadaan missing value bawaan, dan ringkasan statistik awal.
- **Pencatatan Audit:** Mencatat jumlah baris awal, kolom prediktor, dan mendeteksi adanya 24 baris duplikat teknis pada data mentah.

#### Cell 06 — Eliminasi Atribut Uninformative
- **Fungsi:** Mengidentifikasi dan membuang kolom yang tidak memiliki daya pembeda atau tidak memiliki korelasi fisiologis.
- **Logika:** Kolom `id` dihapus dari kumpulan prediktor karena merupakan identifier acak. Dibuat hashing sementara (`_featkey` dan `_rowkey`) untuk melacak duplikasi dan konflik semantik antar baris tanpa membocorkan indeks.

---

### BAGIAN III: Pembersihan Data Terarah & Protokol Zero Data Leakage

#### Cell 08 — Pembagian Train/Test Split
- **Fungsi:** Memisahkan data menjadi subset latih (80% / 56.000 baris) dan subset uji (20% / 14.000 baris) menggunakan `StratifiedKFold`/`train_test_split` berdasarkan kolom `cardio`.
- **Prinsip Anti-Leakage:** Seluruh parameter statistik (mean, median, kuartil IQR, dan standar deviasi) **wajib dihitung hanya dari subset train**, kemudian ditransformasikan ke subset test.

#### Cell 10 — Validasi Fisiologis Klinis & Imputasi Terarah
- **Fungsi:**
  1. `mark_invalid()`: Memeriksa nilai numerik yang berada di luar rentang validitas klinis atau jika `ap_lo >= ap_hi` (kondisi di mana tekanan diastolik melebihi sistolik), lalu menandai sel tersebut sebagai `NaN`.
  2. Melakukan evaluasi statistik kemiringan (skewness) pada data train untuk menentukan nilai imputasi (`median` untuk variabel skewed dan `mean` untuk variabel simetris; `mode` untuk data kategorikal).
  3. Mengisi nilai `NaN` pada data train dan data test menggunakan nilai imputasi yang berasal dari data train. Total terdapat 1.499 sel yang diimputasi secara tepat.

#### Cell 12 — Deduplikasi Teknis & Audit Konflik Semantik
- **Fungsi:**
  1. Menghapus 24 rekaman baris identik (*technical duplicate*) dari data train dan memastikan tidak ada data uji yang bocor menyerupai rekaman data latih.
  2. Mendeteksi duplikasi semantik (baris dengan profil fitur identik namun memiliki label target berbeda). Ditemukan 17 kelompok rekaman konflik yang dicatat sebagai bahan audit keterbatasan fitur.

#### Cell 14 & 16 — Deteksi dan Penanganan Pencilan (Capping/Winsorizing)
- **Cell 14 (`iqr_bounds`):** Menghitung batas pagar bawah ($Q_1 - 1.5 \times IQR$) dan batas pagar atas ($Q_3 + 1.5 \times IQR$) dari data train. Menghasilkan laporan perbandingan outlier berbasis IQR vs Z-Score ($|Z| > 3$).
- **Cell 16 (`cap_bounds`):** Mengaplikasikan metode *Winsorizing/Capping* pada fitur numerik (`height`, `weight`, `ap_hi`, `ap_lo`) menggunakan pagar IQR data train. Pendekatan capping dipilih dibandingkan membuang baris agar tidak menimbulkan bias seleksi klinis pada pasien berisiko tinggi. Grafik sebelum dan sesudah capping disimpan ke `figures/C1_capping_before_after.png`.

#### Cell 19 — Normalisasi & Rekayasa Fitur Turunan (Feature Engineering)
- **Fungsi:** Menghasilkan fitur klinis baru yang memiliki nilai diagnostik lebih tinggi:
  1. `age_years = age / 365.25`: Konversi usia dari satuan hari menjadi tahun biologis.
  2. `bmi = weight / (height / 100)^2`: Indeks Massa Tubuh (Body Mass Index).
  3. `map_mmhg = (ap_hi + 2 * ap_lo) / 3`: Mean Arterial Pressure (estimasi tekanan perfusi organ).
  4. `pulse_pressure = ap_hi - ap_lo`: Tekanan nadi/denyut.
  5. `bp_category`: Klasifikasi tekanan darah sesuai konsensus klinis ACC/AHA 2017 (*Normal*, *Elevated*, *Hipertensi Stage 1*, *Hipertensi Stage 2*).
  6. `bmi_category`: Klasifikasi BMI menurut standar WHO (*Kurus*, *Normal*, *Overweight*, *Obesitas*).

#### Cell 21 — Ekspor Dataset Bersih (Train & Test Terpisah) & Tabel Audit Integritas
- **Fungsi:** Menyimpan data latih bersih ke `data/train_clean.csv` (55.983 baris) dan data uji bersih ke `data/test_clean.csv` (13.993 baris) secara terpisah **tanpa `pd.concat`**.
- **Alasan Pemisahan:** Mencegah kebocoran data (*data leakage*) pada tahap pemodelan/klasifikasi berikutnya, sehingga partisi pengujian tetap murni dan tidak terkontaminasi oleh data latih.
- **Luaran:** Membangun dan mengekspor tabel verifikasi mutu pra-pemrosesan ke `figures/tabel_audit_before_after.csv` yang memvalidasi bahwa hanya 24 baris data terbuang (0,03%), bebas nilai mustahil klinis, dan bebas duplikasi.

---

### BAGIAN IV: Exploratory Data Analysis (EDA)

*Seluruh analisis EDA hanya dijalankan pada data train (`eda`) untuk mencegah data leakage visual.*

- **Cell 23 — E1: Distribusi Target & Ringkasan Univariat**
  - Menghitung frekuensi target `cardio` (50,0% Non-CVD vs 50,0% CVD) dan ringkasan statistik parametrik/non-parametrik (mean, median, std, min, max, skewness, kurtosis).
  - Menyimpan visualisasi ke `figures/E1_distribusi_target.png`.
- **Cell 26 — E2: Distribusi Usia Pasien**
  - Menampilkan histogram dan kurva KDE usia dalam tahun (`age_years`), dilengkapi garis mean dan median.
  - Menyimpan visualisasi ke `figures/E2_distribusi_usia.png`.
- **Cell 29 — E3: Distribusi BMI & Ambang Batas Obesitas**
  - Menganalisis sebaran BMI pasien serta proporsi pasien dengan status berat badan berlebih ($\ge 25$) dan obesitas ($\ge 30$).
  - Menyimpan visualisasi ke `figures/E3_distribusi_bmi.png`.
- **Cell 32 — E4: Distribusi Tekanan Darah Sistolik & Diastolik**
  - Menampilkan panel ganda sebaran tekanan darah sistolik (`ap_hi`) dan diastolik (`ap_lo`) dengan garis batas kategori klinis ACC/AHA (120, 130, 140 mmHg dan 80, 90 mmHg).
  - Menyimpan visualisasi ke `figures/E4_distribusi_tekanan_darah.png`.
- **Cell 35 — E5: Analisis Bivariat (Prediktor vs Target)**
  - Mengukur asosiasi fitur terhadap status CVD menggunakan pengujian statistik formal:
    - Variabel Kategorikal: Uji Chi-Square ($\chi^2$) dan ukuran efek *Cramer's V*.
    - Variabel Numerik: Uji non-parametrik *Mann-Whitney U* dan koefisien *rank-biserial correlation ($r$)*.
  - Menyimpan visualisasi komposit (kolesterol, kategori tensi, usia, dan BMI) ke `figures/E5_bivariate.png`.
- **Cell 37 — E6: Matriks Korelasi Spearman**
  - Menghitung korelasi peringkat non-linear antar seluruh pasangan fitur dan target.
  - Mengidentifikasi fitur yang memiliki korelasi tinggi ($|\rho| \ge 0,70$) sebagai kandidat multikolinearitas (seperti berat badan dengan BMI, dan tekanan darah dengan MAP/pulse pressure).
  - Menyimpan visualisasi ke `figures/E6_korelasi_spearman.png`.
- **Cell 39 — E7: Deteksi & Mitigasi Multikolinearitas (VIF)**
  - Menghitung nilai *Variance Inflation Factor* (VIF).
  - Menjalankan algoritma eliminasi fitur bertahap berbasis batas `VIF_THRESHOLD = 10` dan urutan preferensi eliminasi (`DROP_PREFERENCE`).
  - Fitur yang dibuang berturut-turut adalah `pulse_pressure`, `map_mmhg`, dan `weight` sehingga seluruh fitur numerik yang tersisa memiliki $\text{VIF} < 10$.
  - Menyimpan perbandingan VIF sebelum dan sesudah eliminasi ke `figures/E7_vif.png`.

---

### BAGIAN V: Explanatory Data Analysis (ExDA) — Dashboard Eksekutif 1 Halaman

#### Cell 41 — ExDA Dashboard A4 & Ringkasan KPI
- **Tujuan:** Menyajikan visualisasi data tingkat manajerial/eksekutif yang bersih, mudah dipahami tanpa jargon statistik rumit, dan berorientasi pada tindakan pencegahan klinis.
- **Komponen Dashboard:**
  1. **Executive Summary & Problem Statement:** Perumusan masalah prevalensi CVD dan disparitas risiko pada populasi bertekanan darah tinggi.
  2. **Tiga Kartu KPI Utama:**
     - Prevalensi CVD pada populasi bersih (50,0%).
     - Tingkat CVD pada penderita Hipertensi Stage 2 (78,3% vs 22,2% pada tekanan normal).
     - Tingkat CVD pada pasien dengan kolesterol jauh di atas normal (76,5%).
  3. **Grafik Peringkat Faktor Risiko (Horizontal Bar Chart):** Mengurutkan kelompok risiko berdasarkan persentase penderita CVD di dalamnya.
  4. **Donut Chart:** Proporsi status pasien (CVD vs Non-CVD).
  5. **Line Chart:** Tren peningkatan prevalensi CVD seiring bertambahnya kelompok usia.
  6. **Stacked Bar Chart:** Komposisi status kesehatan berdasarkan 4 tingkatan kategori BMI.
- **Luaran:** Diekspor ke format gambar beresolusi tinggi `figures/ExDA_dashboard_1halaman.png` dan dokumen laporan `figures/ExDA_dashboard_1halaman.pdf`.

---

### BAGIAN VI: Validasi Model Baseline & Audit Integritas

#### Cell 44 — Evaluasi Model Klasifikasi & Uji Sanitasi Kebocoran Data
- **Fungsi:** Menguji performa fitur terpilih (setelah mitigasi VIF) menggunakan model `LogisticRegression` dan `HistGradientBoostingClassifier` melalui validasi silang `StratifiedKFold(n_splits=5)`.
- **Pipeline Anti-Leakage:** Standarisasi fitur numerik (`StandardScaler`) diletakkan di dalam objek `Pipeline` scikit-learn sehingga penskalaan hanya dipelajari dari fold latih pada setiap iterasi.
- **Label-Shuffle Sanity Check:** Melakukan 10 kali pengacakan label target train. Hasil ROC-AUC test berada di sekitar $\sim 0,488$ (mendekati probabilitas acak 0,50), membuktikan secara ilmiah bahwa pipeline data bersih dari kebocoran informasi (*zero data leakage*).

---

## 3. Panduan Cepat Presentasi & Tanya-Jawab Sidang Dosen (Q&A Cheat Sheet)

Bagian ini dirancang khusus sebagai panduan Ceo Adyatma86 saat presentasi atau menghadapi pertanyaan kritis dari dosen penguji:

### Kategori A: Metodologi & Pipeline (Pertanyaan "Jebakan" Dosen)

#### 1. Dosen: *"Kenapa Train/Test Split dilakukan di awal (Cell 08) sebelum imputasi dan capping? Kenapa tidak bersihkan semua dulu baru di-split?"*
* **Jawaban Langsung:** Untuk menjamin **Zero Data Leakage (Kebocoran Data Nol)**.
* **Penjelasan Ilmiah:** Jika kita membersihkan data sebelum split, nilai statistik data uji (*test*) seperti mean, median, dan kuartil IQR akan ikut mempengaruhi nilai imputasi dan batas capping. Akibatnya, model saat diuji sudah "mencontek" karakteristik data test. Dengan split di awal, seluruh parameter statistik murni dipelajari dari **Train saja**, lalu diterapkan secara pasif ke Test.

#### 2. Dosen: *"Kenapa outlier pada tensi dan berat badan tidak dihapus saja barisnya? Kenapa malah di-capping (Winsorizing)?"*
* **Jawaban Langsung:** Untuk **mencegah Survival/Selection Bias** pada kohor penyakit kritis.
* **Penjelasan Ilmiah:** Pada data medis penyakit jantung, pasien dengan tekanan darah sangat tinggi atau obesitas ekstrem justru merupakan **populasi berisiko tinggi yang paling ingin diprediksi oleh model**. Jika barisnya dihapus, kita membuang sampel pasien yang paling penting. Dengan metode *Capping / Winsorizing* (Cell 16), varians ekstrem diredam pada batas pagar IQR tanpa membuang baris pasien (total data terbuang hanya **0,03%** atau 24 baris duplikat).

#### 3. Dosen: *"Nilai mustahil klinis diapakan? Kenapa kondisi ap_lo >= ap_hi diubah jadi NaN lalu diimputasi?"*
* **Jawaban Langsung:** Karena itu **kesalahan teknis instrumen/salah catat (typo)**, bukan variasi biologis.
* **Penjelasan Ilmiah:** Secara fisiologis, tekanan diastolik (`ap_lo`) tidak mungkin lebih tinggi atau sama dengan tekanan sistolik (`ap_hi`). Tensi negatif atau ribuan (misal 16.020 mmHg) adalah kesalahan input alat/operator. Karena bukan nilai riil pasien, sel tersebut diubah menjadi `NaN` lalu diimputasi menggunakan median/modus dari data Train (Cell 10).

#### 4. Dosen: *"Kenapa konversi usia dibagi 365.25, kenapa bukan 365?"*
* **Jawaban Langsung:** Untuk **memperhitungkan tahun kabisat (leap year)**.
* **Penjelasan Ilmiah:** Siklus bumi memiliki 365,25 hari per tahun. Dalam rentang usia pasien (33 – 65 tahun), terdapat sekitar 8–16 tahun kabisat. Menggunakan pembagi 365,25 menjaga presisi usia biologis pasien secara klinis dan baku dalam studi epidemiologi.

#### 5. Dosen: *"Kenapa pakai korelasi Spearman (Cell 37), bukan Pearson?"*
* **Jawaban Langsung:** Karena data kita **menceng (skewed) dan memiliki variabel ordinal bertingkat**.
* **Penjelasan Ilmiah:** Pearson mengasumsikan hubungan linier dan sebaran normal. Fitur seperti kolesterol dan glukosa bertipe ordinal (1, 2, 3), serta tensi memiliki ekor panjang. Spearman mengevaluasi hubungan monotonik berbasis peringkat (*rank-based*), sehingga lebih valid dan tangguh terhadap pencilan.

#### 6. Dosen: *"Kenapa ada fitur turunan yang dibuang saat uji VIF (Cell 39)?"*
* **Jawaban Langsung:** Untuk **menghilangkan multikolinearitas sempurna** akibat rumus matematika turunan.
* **Penjelasan Ilmiah:** Fitur `pulse_pressure = ap_hi - ap_lo` dan `map_mmhg = (ap_hi + 2*ap_lo)/3` diturunkan secara linier langsung dari sistolik dan diastolik, sehingga memicu nilai $\text{VIF} > 1.000$ (kolinearitas ekstrem). Jika digunakan pada model linier seperti *Logistic Regression*, koefisien bobot model akan meledak dan tidak stabil. Oleh karena itu, fitur redundan (`pulse_pressure`, `map_mmhg`, dan `weight`) dieliminasi bertahap hingga seluruh fitur memiliki $\text{VIF} < 10$.

#### 7. Dosen: *"Kenapa pd.concat dihapus dan data train & test disimpan terpisah (Cell 21)?"*
* **Jawaban Langsung:** Untuk **kesiapan pipeline pemodelan machine learning** tugas berikutnya.
* **Penjelasan Ilmiah:** Menyimpan `train_clean.csv` dan `test_clean.csv` secara terpisah memastikan penguji dan model berikutnya tidak melakukan *split* ulang sembarangan yang bisa merusak batas-batas statistik yang sudah kita jaga ketat dari kebocoran data.

#### 8. Dosen: *"Bagaimana kalian membuktikan secara empiris bahwa data kalian benar-benar tidak bocor (Zero Leakage)?"*
* **Jawaban Langsung:** Melalui **Label-Shuffle Sanity Check** di Cell 44.
* **Penjelasan Ilmiah:** Kami mengacak label target train sebanyak 10 kali secara random. Hasil skor ROC-AUC pada data test langsung anjlok ke $\sim 0,488$ (setara tebakan acak 0,50). Jika ada kebocoran data tersembunyi, model akan tetap mendapatkan akurasi/ROC-AUC tinggi meskipun label diacak.

---

### Kategori B: Bedah Setiap Output / Slide Presentasi (Jika Dosen Menunjuk Gambar)

Gunakan contekan ini jika dosen menunjuk gambar/tabel di slide presentasi:

| Berkas Luaran | Asal (Cell) | Kenapa Hasilnya Begitu? (Fakta/Angka) | Apa Alasan Ilmiah / Klinisnya? |
|---|---|---|---|
| `tabel_audit_before_after.csv` | **Cell 21** | Data terbuang hanya 24 baris (0,03%), missing value 0, invalid 0, outlier di-cap 6.951 sel. | Membuktikan akuntabilitas data: data terbuang $\ll$ batas toleransi 50%, integritas data terjaga penuh. |
| `C1_capping_before_after.png` | **Cell 14 & 16** | Boxplot setelah capping memotong rapi di pagar IQR, tidak ada titik pencilan ekstrem yang melayang. | Meredam lonjakan varians liar agar model tidak bias, tanpa menghilangkan sampel pasien obesitas/hipertensi. |
| `E1_distribusi_target.png` | **Cell 23** | Proporsi tepat 50,0% CVD (27.984) vs 50,0% Non-CVD (27.999). Rasio 1,00:1. | Dataset seimbang murni (*balanced*), sehingga metrik Akurasi valid dan tidak perlu rekayasa SMOTE. |
| `E2_distribusi_usia.png` | **Cell 26** | Rentang usia 33,4 – 64,9 tahun, rata-rata 53,3 tahun dengan distribusi mendekati normal. | Memvalidasi bahwa kohor penelitian adalah populasi usia dewasa madya yang relevan secara klinis. |
| `E3_distribusi_bmi.png` | **Cell 29** | Rata-rata BMI 27,39 kg/m² (menceng ke kanan), mayoritas pasien di atas garis batas 25 & 30 kg/m². | Menunjukkan secara empiris bahwa kelebihan berat badan (Overweight/Obesitas) adalah komorbiditas mayoritas. |
| `E4_distribusi_tekanan_darah.png` | **Cell 32** | Terdapat lonjakan frekuensi tajam tepat di angka tensi 120 mmHg dan 80 mmHg. | Mengungkap fenomena medis nyata *digit preference* (kecenderungan perawat/dokter membulatkan tensi manual). |
| `E5_bivariate.png` | **Cell 35** | Risiko CVD melonjak pada Kolesterol Tinggi (76,5%) dan Hipertensi Stage 2 (78,3%) dengan $p < 0,001$. | Menguji secara inferensial fitur mana yang menjadi faktor risiko paling signifikan terhadap penyakit jantung. |
| `E6_korelasi_spearman.png` | **Cell 37** | Heatmap menunjukkan korelasi sangat kuat ($\rho > 0,80$) antar fitur turunan tensi dan berat badan. | Mengidentifikasi pasangan fitur redundan yang berpotensi menyebabkan ketidakstabilan multikolinearitas. |
| `E7_vif.png` | **Cell 39** | Sebelum: VIF meledak ribuan. Sesudah eliminasi 3 fitur: semua fitur numerik tersisa memiliki $\text{VIF} < 10$. | Menyelamatkan model linier agar estimasi bobot prediktornya stabil dan interpretasi klinisnya tidak rancu. |
| `ExDA_dashboard_1halaman.png` / `.pdf` | **Cell 41** | 1 lembar infografis A4 merangkum KPI prevalensi, peringkat risiko, donat CVD, tren usia, dan bar BMI. | Menyajikan *Explanatory Data Analysis* yang komunikatif bagi manajemen rumah sakit dan pengambil keputusan. |


---

## 4. Milestone 3: Implementasi dan Perkembangan Eksperimen

Tahap ini mendokumentasikan implementasi awal tiga algoritma klasifikasi pada [`M3_Kelompok01_Notebook.ipynb`](file:///d:/matkul%20smt%205/machine%20learning/T2_Kelompok01_PrediksiPenyakitJantung/M3_Kelompok01_Notebook.ipynb) (serta percobaan awal pada [`percobaan_metode.ipynb`](file:///d:/matkul%20smt%205/machine%20learning/T2_Kelompok01_PrediksiPenyakitJantung/percobaan_metode.ipynb)).

### 4.1 Strategi Validasi & Anti-Leakage
- **Data Training:** `data/train_clean.csv` (55.983 baris, 16 fitur, target `cardio` seimbang 50:50).
- **Data Testing:** `data/test_clean.csv` (13.993 baris) **disimpan dan belum digunakan** pada Milestone 3 (akan dipakai satu kali pada akhir Milestone 4).
- **Validasi:** **5-Fold Stratified Cross-Validation** (`random_state=42`) dengan `StandardScaler` dan `OneHotEncoder` di dalam `Pipeline`.

### 4.2 Tiga Algoritma & Hasil Sementara (5-Fold CV)

| Algoritma | Konfigurasi Awal | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Waktu (detik) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | `max_iter=150, max_depth=6` | **0.7355** | 0.7574 | **0.6928** | **0.7236** | **0.8025** | **2.53** |
| **Random Forest** | `n_estimators=100, max_depth=12` | 0.7348 | 0.7617 | 0.6831 | 0.7202 | 0.8007 | 12.63 |
| **Logistic Regression** | `C=1.0, max_iter=1000` | 0.7306 | **0.7668** | 0.6624 | 0.7108 | 0.7958 | 6.50 |

### 4.3 Catatan Perkembangan
- **HistGradientBoostingClassifier** sementara unggul pada Accuracy, Recall, F1-Score, ROC-AUC, dan efisiensi waktu komputasi.
- **Rencana Milestone 4:** Tuning hyperparameter, analisis penyebab perbedaan hasil, serta evaluasi akhir satu kali pada `data/test_clean.csv`.
