# BRImo Sentiment Analytics Pipeline

Proyek Kerja Praktik di **PT Bank Rakyat Indonesia (Persero) Tbk, Kantor Cabang A. Rivai Palembang** (8 Juni - 8 Juli 2026) | Program Studi S1 Teknik Informatika, Universitas Sriwijaya.

Repositori ini berisi pipeline pengolahan data, analisis eksploratif, eksperimen dataset A/B, baseline model *machine learning* klasik, dan tabel agregat BI untuk **50.000 ulasan publik aplikasi BRImo** (`id.co.bri.brimo`) dari Google Play Store. Seluruh keluaran disiapkan sebagai fondasi untuk pengembangan model *deep learning* (IndoBERT) dan *dashboard* analitik yang dikerjakan secara paralel oleh anggota tim lain.

---

## Ringkasan Proyek

| Aspek | Detail |
| :--- | :--- |
| Instansi | PT Bank Rakyat Indonesia (Persero) Tbk, KC A. Rivai Palembang |
| Durasi | 4 minggu (8 Juni - 8 Juli 2026) |
| Tim | 3 orang (pembagian kerja bertahap lintas peran) |
| Peran Saya | Penanggung jawab pipeline data, EDA, eksperimen skenario dataset, baseline ML, dan ekspor data dashboard |
| Sumber Data | 50.000 ulasan publik Google Play Store (Desember 2025 - Juni 2026) |
| Hasil Utama | 48.061 data berlabel biner, 20 grafik EDA, 12 eksperimen model klasik (`Test F1-Macro 0,875`), dan 9 tabel CSV siap impor Power BI / Looker Studio |

---

## Latar Belakang & Batasan Ruang Lingkup

BRImo menerima ribuan ulasan pengguna setiap bulan di Google Play Store, mulai dari pujian hingga laporan kendala login, verifikasi KTP/wajah, layar putih, dan gangguan jaringan. Membaca dan mengelompokkan puluhan ribu ulasan secara manual memakan waktu lama dan hasilnya bergantung pada penilaian masing-masing orang.

Karena masa Kerja Praktik hanya berlangsung 1 bulan, proyek tidak dikerjakan secara serampangan dalam satu file notebook, melainkan dipecah menjadi tiga jalur kerja (*workstream*) agar setiap anggota bisa bergerak tanpa saling menunggu:

| Jalur Kerja | Penanggung Jawab | Ruang Lingkup | Keluaran & Kriteria Serah Terima |
| :--- | :--- | :--- | :--- |
| **1. Data Pipeline, EDA, Baseline ML & Data Mart** *(repositori ini)* | Wahyu Trisno Aji | Scraping (`01`), 20 grafik EDA (`02`), preprocessing NLP (`03`), perbandingan Skenario A vs B (`04`), 12 uji model klasik (`05`), ekspor 9 tabel BI (`06`), dan dokumen handoff | `brimo_preprocessed.csv`, `brimo_skenario_b.csv`, tabel benchmark `hasil_modeling_klasik.csv`, folder `dashboard_data/`, dan [dokumentasi_proyek.md](dokumentasi_proyek.md) |
| **2. Pemodelan Deep Learning** *(downstream)* | Nazwa Abelia Nabira | *Fine-tuning* IndoBERT (`indobenchmark/indobert-base-p2`) menggunakan split stratified 70/15/15 yang sama | Harus melampaui baseline F1-Macro dan F1-Negatif jalur 1. Hasil tercapai: `F1-Macro 0,904`, `F1-Negatif 0,878`, `AUC-ROC 0,971` |
| **3. Dashboard Analitik** *(downstream)* | Kenz Raki Abdurrazak | Pembuatan dashboard pemantauan KPI, tren sentimen, dan topik keluhan | Mengimpor langsung 9 file CSV agregat dari folder `dashboard_data/` |

---

## Alur Sistem

```mermaid
flowchart LR
    subgraph S1["Jalur 1: Pipeline Data & Baseline (Wahyu Trisno Aji)"]
        direction TB
        A["01_scraping_brimo.py<br/>50.000 ulasan Play Store"]
        B["02_eda_brimo.py<br/>20 grafik EDA"]
        C["03_preprocessing_brimo.py<br/>Cleaning, normalisasi, stemming, TF-IDF"]
        D["04_analisis_skenario_ulasan.py<br/>Skenario A (48.061) vs B (30.314)"]
        E["05_modeling_klasik.py<br/>6 model klasik x 2 skenario"]
        F["06_export_dashboard_data.py<br/>9 tabel CSV untuk BI"]

        A --> B
        A --> C
        C --> D
        D --> E
        C --> F
        E --> F
    end

    subgraph S2["Jalur 2: Deep Learning"]
        G["Fine-tuning IndoBERT<br/>F1-Macro 0,904 | AUC 0,971"]
    end

    subgraph S3["Jalur 3: Dashboard BI"]
        H["Dashboard Analitik<br/>Power BI / Looker Studio"]
    end

    C -. "dataset bersih" .-> G
    E -. "acuan benchmark" .-> G
    F -. "9 file CSV" .-> H
    G -. "skor IndoBERT" .-> F
```

---

## Manajemen Risiko & Keputusan Teknis

Selama pengerjaan, ada lima risiko utama yang diidentifikasi sejak awal dan ditangani langsung di level desain pipeline:

| Risiko | Dampak | Penanganan |
| :--- | :--- | :--- |
| Data mentah memuat nama akun Google (`nama_pengguna`) dan nama agen CS BRI | Pelanggaran privasi bila ikut dipublikasikan | Kolom `nama_pengguna` dan `balasan_developer` dibuang dari seluruh dataset olahan; file raw CSV dan berkas administratif KP diblokir di `.gitignore`. |
| Ketimpangan kelas 80,1% Positif vs 19,9% Negatif (rasio 4,03:1) | Metrik *Accuracy* terlihat tinggi (~80%) meski model gagal mendeteksi keluhan | Menggunakan `F1-Macro` sebagai acuan utama dan `F1-Negatif` sebagai metrik bisnis; menerapkan *stratified split* 70/15/15 dan `class_weight='balanced'` (tidak memakai SMOTE pada matriks TF-IDF sparse 5.000 dimensi). |
| Banyak ulasan positif yang hanya terdiri dari 0-1 kata setelah preprocessing | Representasi TF-IDF menjadi kosong atau terlalu tipis | Membuat eksperimen Skenario A (semua ulasan) vs Skenario B (minimal 2 kata) agar keputusan pemangkasan data didasarkan pada angka evaluasi, bukan tebakan. |
| Potensi *rate limiting* atau koneksi putus saat mengambil 50.000 ulasan | Scraping berhenti di tengah jalan atau menghasilkan data ganda | Pengambilan data per batch 200 ulasan, jeda 1,5 detik antar-request, batas retry otomatis, dan deduplikasi berdasarkan `review_id`. |
| Tim *downstream* (IndoBERT dan Dashboard) terhambat menunggu skema data | Jadwal 1 bulan berisiko molor | Menetapkan kontrak kolom, seed pembagian data (`random_state=42`), dan panduan serah terima tertulis di [dokumentasi_proyek.md](dokumentasi_proyek.md) sejak pertengahan proyek. |

---

## Temuan Utama & Prioritas Perbaikan Fitur

### Ringkasan Data (Desember 2025 - Juni 2026)

- Total ulasan terkumpul: **50.000** dengan rata-rata rating awal **4,09 / 5,0** (bintang 5: 71,1%, bintang 4: 6,0%, bintang 3: 3,9%, bintang 2: 3,5%, bintang 1: 15,6%).
- Setelah 1.939 ulasan bintang 3 (netral) dihapus, tersisa **48.061 ulasan biner**: 38.502 Positif (80,1%) dan 9.559 Negatif (19,9%), rata-rata rating 4,18 / 5,0.
- Sekitar **99%** ulasan di semua level bintang mendapat balasan dari tim developer BRI (`output_eda/08_analisis_balasan_developer.png`).
- Tren bulanan menunjukkan sentimen terbaik terjadi pada **Maret 2026** (13,7% negatif, rating rata-rata 4,42), lalu memburuk bertahap hingga mencapai **25,9% negatif pada Juni 2026** (rating turun ke 3,94, naik +12,2 poin persentase).

![Tren Volume Ulasan dan Rata-rata Rating per Bulan](output_eda/06_tren_temporal.png)

### Usulan Prioritas Backlog Berdasarkan Keluhan Pengguna

Dari kategorisasi 10 topik keluhan (`dashboard_data/05_sentimen_per_topik.csv`), area perbaikan disusun berdasarkan kombinasi jumlah keluhan dan persentase sentimen negatif:

| Prioritas | Topik Fitur | Total Sebutan | Ulasan Negatif | % Negatif | Catatan Tindak Lanjut |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **P0** | Login / Akses Akun | 4.279 | 2.941 | 68,7% | Volume keluhan terbesar; fokus pada stabilitas login, pemulihan PIN/sandi, dan sesi akun. |
| **P0** | Verifikasi Wajah / KTP | 1.530 | 1.261 | 82,4% | Persentase negatif tertinggi; perlu evaluasi alur e-KYC, tangkapan kamera, dan mekanisme coba ulang. |
| **P1** | Jaringan / Koneksi | 1.490 | 1.137 | 76,3% | Banyak keluhan pesan koneksi tidak stabil meski internet pengguna normal. |
| **P1** | Error / Bug / Crash | 968 | 733 | 75,7% | Perlu pemantauan *crash rate* per versi rilis dan pengujian regresi sebelum rilis penuh. |
| **P1** | Update / Instalasi | 1.746 | 1.163 | 66,6% | Keluhan meningkat setelah pembaruan versi; rilis bertahap (*staged rollout*) dapat menekan risiko. |
| **P1** | Layar Putih / Blank | 1.684 | 1.044 | 62,0% | Perlu pengecekan masalah *cache* dan WebView pada perangkat Android tertentu. |
| **P1** | Saldo / Mutasi | 1.396 | 955 | 68,4% | Berhubungan langsung dengan kepercayaan transaksi; perjelas status *top-up* gagal dan sinkronisasi saldo. |
| **P2** | QRIS | 303 | 206 | 68,0% | Jumlah keluhan masih kecil tetapi proporsi negatif tinggi; periksa kecepatan pemindaian dan respons transaksi. |
| **P2** | UI / Tampilan | 680 | 389 | 57,2% | Penyederhanaan alur menu dan navigasi. |
| **Pertahankan** | Transfer / Transaksi | 5.953 | 1.340 | 22,5% | Area dengan sentimen paling positif (77,5% positif); jaga kestabilannya di setiap pembaruan. |

![Pain Point Severity Matrix](output_eda/16_pain_point_severity.png)

---

## Preprocessing & Eksperimen Skenario Dataset

Tahap `03_preprocessing_brimo.py` menjalankan urutan: deduplikasi `review_id`, hapus rating 3, *case folding* dan penghapusan URL/emoji/tanda baca, normalisasi slang berbasis kamus **101 kata** (seperti `gak -> tidak`, `tf -> transfer`, `trx -> transaksi`, `lemot -> lambat`), penghapusan **165 stopword** (75 Indonesia, 79 Inggris, 11 domain perbankan), *stemming* PySastrawi dengan **26 kata terlindungi** (`kecewa`, `error`, `crash`, `login`, `transfer`, `saldo`, `qris`, `verifikasi`, dll.), lalu ekstraksi TF-IDF 5.000 fitur (`ngram_range=(1, 2)`, `min_df=5`, `max_df=0.95`, `sublinear_tf=True`).

Pada tahap `04_analisis_skenario_ulasan.py`, dataset dipecah menjadi dua skenario untuk mengukur efek ulasan sangat pendek:

| Metrik | Skenario A (Semua Ulasan) | Skenario B (Min. 2 Kata) | Perubahan |
| :--- | :---: | :---: | :--- |
| Total data | 48.061 | 30.314 | -36,9% ulasan 0-1 kata tersaring |
| Positif | 38.502 (80,1%) | 21.032 (69,4%) | Kelas mayoritas lebih proporsional |
| Negatif | 9.559 (19,9%) | 9.282 (30,6%) | 97,1% ulasan keluhan tetap terjaga |
| Rasio Positif : Negatif | 4,03 : 1 | 2,27 : 1 | Imbalance berkurang cukup jauh |
| Rata-rata fitur TF-IDF / dokumen | 5,8 | 8,6 | +48,3% lebih informatif |
| Dokumen tanpa fitur (0 token) | 988 | 111 | Berkurang 88,8% |

---

## Hasil Evaluasi Model & Pertimbangan Deployment

Pengujian dilakukan menggunakan *stratified split* 70% latih, 15% validasi, dan 15% uji (`random_state=42`).

| Model | Skenario | Tipe | Accuracy | F1-Macro | F1-Negatif | Prec-Neg | Rec-Neg | AUC-ROC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **IndoBERT** *(Jalur 2)* | B (Min 2 Kata) | Deep Learning | 91,3% | **0,9040** | **0,8780** | 0,8910 | 0,8650 | **0,9710** |
| **Random Forest** *(terbaik klasik)* | A (Semua Ulasan) | Classical ML | 91,4% | **0,8760** | 0,8077 | 0,7247 | 0,9121 | 0,9600 |
| Multinomial Naive Bayes | A (Semua Ulasan) | Classical ML | 91,4% | 0,8750 | 0,8057 | 0,7278 | 0,9024 | 0,9595 |
| Logistic Regression | A (Semua Ulasan) | Classical ML | 90,9% | 0,8734 | 0,8066 | 0,6972 | 0,9568 | 0,9619 |
| Ridge Classifier | A (Semua Ulasan) | Classical ML | 90,6% | 0,8681 | 0,7974 | 0,6977 | 0,9303 | 0,9572 |
| SGD Classifier (SVM) | A (Semua Ulasan) | Classical ML | 90,3% | 0,8671 | 0,7983 | 0,6796 | 0,9672 | 0,9572 |
| **Logistic Regression** *(F1-Neg klasik tertinggi)* | B (Min 2 Kata) | Classical ML | 87,7% | 0,8641 | **0,8229** | 0,7341 | 0,9361 | 0,9431 |
| Linear SVM (Calibrated) | A (Semua Ulasan) | Classical ML | 91,1% | 0,8600 | 0,7760 | 0,7730 | 0,7789 | 0,9582 |
| SGD Classifier (SVM) | B (Min 2 Kata) | Classical ML | 86,8% | 0,8565 | 0,8162 | 0,7107 | 0,9583 | 0,9381 |
| Ridge Classifier | B (Min 2 Kata) | Classical ML | 87,1% | 0,8564 | 0,8108 | 0,7352 | 0,9037 | 0,9353 |
| Multinomial Naive Bayes | B (Min 2 Kata) | Classical ML | 86,7% | 0,8524 | 0,8053 | 0,7314 | 0,8958 | 0,9360 |
| Random Forest | B (Min 2 Kata) | Classical ML | 86,3% | 0,8480 | 0,8003 | 0,7226 | 0,8966 | 0,9358 |
| Linear SVM (Calibrated) | B (Min 2 Kata) | Classical ML | 86,7% | 0,8435 | 0,7836 | 0,7778 | 0,7895 | 0,9380 |

Pengujian final Random Forest (Skenario A) pada *test set* menghasilkan `F1-Macro 0,8752` dan `F1-Negatif 0,8062` (1.300 True Negative, 5.285 True Positive, 134 False Positive, 491 False Negative), konsisten dengan hasil validasi.

![Heatmap Performa Model Skenario A vs B](output_model/03_heatmap_skenario_model.png)

![Confusion Matrix Model Klasik Terbaik](output_model/01_confusion_matrix_terbaik.png)

### Catatan Trade-Off untuk Deployment

- **IndoBERT (Jalur 2):** Pilihan terbaik untuk klasifikasi batch berkala karena unggul di semua metrik (`F1-Macro 0,904`, `F1-Negatif 0,878`), tetapi membutuhkan GPU atau waktu inferensi yang lebih lama.
- **Logistic Regression (Skenario B):** Kandidat paling praktis jika sistem membutuhkan *fallback* ringan di CPU untuk menyaring keluhan cepat, karena mencapai `F1-Negatif 0,8229` (Recall Negatif 93,6%), ukuran file kecil, dan koefisien fitur mudah dijelaskan ke tim bisnis.
- **Random Forest (Skenario A):** Unggul pada F1-Macro klasik (`0,876`), tetapi bobot 200 *trees* menghasilkan file `.pkl` sekitar 137 MB sehingga kurang ideal untuk layanan *real-time* ringan.

---

## Output Data Mart Dashboard (`dashboard_data/`)

Skrip `06_export_dashboard_data.py` mengekspor 9 file CSV agregat yang sudah dianonimkan untuk keperluan visualisasi di Power BI atau Google Looker Studio:

| File | Isi Data |
| :--- | :--- |
| `01_ringkasan_kpi.csv` | 8 metrik ringkasan utama (volume, rasio sentimen, rata-rata rating, periode) |
| `02_distribusi_rating.csv` | Jumlah dan persentase ulasan per rating bintang 1 sampai 5 |
| `03_tren_sentimen_bulan.csv` | Jumlah positif, negatif, total, dan persentase negatif per bulan |
| `04_tren_rating_bulan.csv` | Rata-rata dan standar deviasi rating bulanan |
| `05_sentimen_per_topik.csv` | Sebaran positif, negatif, persentase negatif, dan status pada 10 topik |
| `06_perbandingan_model.csv` | Rekap metrik 12 model klasik dan IndoBERT |
| `07_top_kata_negatif.csv` | 30 kata paling sering muncul pada ulasan negatif |
| `08_distribusi_jam.csv` | Distribusi ulasan per jam (00:00 - 23:00) |
| `09_sample_ulasan.csv` | 5.000 sampel ulasan tanpa identitas pengguna untuk tabel detail |

---

## Struktur Repositori & Cara Menjalankan

```text
.
├── 01_scraping_brimo.py                    # Pengambilan 50.000 ulasan Google Play Store
├── 02_eda_brimo.py                         # Eksplorasi data dan ekspor 20 grafik PNG
├── 03_preprocessing_brimo.py               # Cleaning, normalisasi, stemming, topik, dan TF-IDF
├── 04_analisis_skenario_ulasan.py          # Pembuatan & perbandingan Skenario A vs B
├── 05_modeling_klasik.py                   # Training & evaluasi 6 algoritma klasik x 2 skenario
├── 06_export_dashboard_data.py             # Ekspor 9 tabel CSV siap impor BI
├── dokumentasi_hasil_pemahaman_dataset.md  # Catatan inspeksi data awal (pra-EDA)
├── dokumentasi_proyek.md                   # Dokumentasi teknis & handoff tim
├── dashboard_data/                         # 9 file CSV agregat siap dashboard
├── data/
│   └── hasil_modeling_klasik.csv           # Tabel hasil evaluasi 12 model klasik
├── output_eda/                             # 20 grafik hasil EDA
├── output_model/                           # 4 grafik evaluasi model
├── requirements.txt                        # Dependensi Python
├── .gitignore                              # Pengecualian data raw PII, file >100 MB, dan berkas KP
└── README.md
```

### Menjalankan Ulang Pipeline

```bash
git clone https://github.com/WahyuTrisnoAji/Brimo-Sentiment-Analytics-Pipeline.git
cd Brimo-Sentiment-Analytics-Pipeline
pip install -r requirements.txt

python 01_scraping_brimo.py
python 02_eda_brimo.py
python 03_preprocessing_brimo.py
python 04_analisis_skenario_ulasan.py
python 05_modeling_klasik.py
python 06_export_dashboard_data.py
```

Skrip `02`, `03`, dan `06` secara otomatis mendeteksi file `data/brimo_ulasan_raw_*.csv` terbaru jika file default tidak ditemukan.

---

## Privasi Data & File yang Dikecualikan

File berikut sengaja tidak dimasukkan ke repositori publik melalui `.gitignore`:
- `data/brimo_ulasan_raw_*.csv`: mengandung kolom `nama_pengguna` (nama akun Google) dan nama agen CS BRI.
- `data/*.pkl` dan CSV antara berukuran besar (termasuk `model_terbaik_klasik.pkl` berukuran ~137 MB yang melebihi batas 100 MB GitHub): dapat dihasilkan ulang secara deterministik dengan `random_state=42`.
- Seluruh berkas administrasi Kerja Praktik (laporan berlampiran, sertifikat, absensi harian, form nilai, foto kegiatan).

*Catatan: Proyek ini merupakan studi kasus Kerja Praktik yang seluruh datanya berasal dari ulasan publik Google Play Store (`id.co.bri.brimo`) dan tidak menggunakan data internal maupun data transaksi nasabah PT Bank Rakyat Indonesia (Persero) Tbk.*

---

## Penulis

**Wahyu Trisno Aji**  
Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya  
GitHub: [WahyuTrisnoAji](https://github.com/WahyuTrisnoAji)
