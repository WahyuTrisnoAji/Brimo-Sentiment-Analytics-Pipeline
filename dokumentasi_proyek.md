# Dokumentasi Teknis & Handoff Proyek: Analisis Sentimen BRImo

**Proyek Akhir Kerja Praktik | PT Bank Rakyat Indonesia (Persero) Tbk, KC A. Rivai Palembang | 2026**

Dokumen ini menjadi panduan teknis dan spesifikasi serah terima (*handoff*) dari tahap pengolahan data dan *baseline modeling* (Wahyu Trisno Aji) ke tahap pengembangan model *deep learning* (Nazwa Abelia Nabira) serta *dashboard* analitik (Kenz Raki Abdurrazak).

---

## Ringkasan Alur Pipeline

```text
01_scraping_brimo.py
  -> 02_eda_brimo.py                 (output_eda/: 20 grafik)
  -> 03_preprocessing_brimo.py       (data/brimo_preprocessed.csv, TF-IDF)
     -> 04_analisis_skenario_ulasan.py (Skenario A vs Skenario B)
        -> 05_modeling_klasik.py       (12 eksperimen baseline, output_model/)
           -> 06_export_dashboard_data.py (dashboard_data/: 9 CSV siap BI)
           -> [Downstream] Fine-tuning IndoBERT (Kaggle GPU)
```

### Urutan Eksekusi

Instal dependensi terlebih dahulu:

```bash
pip install -r requirements.txt
```

| Tahap | Skrip | Fungsi |
| :---: | :--- | :--- |
| 1 | `01_scraping_brimo.py` | Mengambil 50.000 ulasan publik BRImo dari Google Play Store |
| 2 | `02_eda_brimo.py` | Membuat 20 grafik eksplorasi data di `output_eda/` |
| 3 | `03_preprocessing_brimo.py` | Membersihkan teks, normalisasi slang, stemming, kategorisasi topik, TF-IDF |
| 4 | `04_analisis_skenario_ulasan.py` | Memisahkan dan membandingkan Skenario A (semua ulasan) vs Skenario B (min. 2 kata) |
| 5 | `05_modeling_klasik.py` | Melatih dan mengevaluasi 6 model klasik pada kedua skenario |
| 6 | `06_export_dashboard_data.py` | Mengekspor 9 file CSV agregat anonim ke `dashboard_data/` |

Untuk melanjutkan ke tahap *deep learning* di Kaggle/Colab, cukup gunakan `brimo_preprocessed.csv` atau `brimo_skenario_b.csv` tanpa perlu menjalankan ulang tahap 1 dan 2.

---

## Tahap 01: Scraping Data (`01_scraping_brimo.py`)

Mengambil ulasan aplikasi `id.co.bri.brimo` (Bahasa Indonesia, region Indonesia) melalui library `google-play-scraper` tanpa API key atau autentikasi.

- Target: 50.000 ulasan terbaru (`Sort.NEWEST`), diambil per batch 200 dengan jeda 1,5 detik antar-request dan batas 5 kali retry berturut-turut bila terjadi gangguan jaringan.
- Deduplikasi dilakukan berdasarkan `review_id` dan ulasan kosong dihapus.
- Output: `data/brimo_ulasan_raw_<timestamp>.csv` (UTF-8 with BOM), berisi 9 kolom: `review_id`, `nama_pengguna`, `rating`, `ulasan`, `tanggal_ulasan`, `jumlah_likes`, `balasan_developer`, `tanggal_balasan`, `versi_aplikasi`.

---

## Tahap 02: Exploratory Data Analysis (`02_eda_brimo.py`)

Menghasilkan 20 visualisasi di `output_eda/` yang mencakup distribusi rating dan sentimen, panjang ulasan, top unigram/bigram/trigram, tren bulanan, persentase dan waktu respons developer, 10 topik keluhan, *pain point severity matrix*, pergeseran sentimen per versi, deteksi sinyal *churn*, penyebutan kompetitor, permintaan fitur, *repeat reviewers*, *word cloud*, dan matriks korelasi.

Temuan utama dari 50.000 ulasan (Desember 2025 - Juni 2026):
- Rating 5 bintang mendominasi (71,1%), diikuti bintang 1 (15,6%). Ulasan rating rendah cenderung lebih panjang dan rinci.
- Tingkat balasan developer BRI sangat tinggi (~99%) merata di seluruh rating.
- Topik dengan volume keluhan terbesar adalah `Login / Akses Akun` (2.941 ulasan negatif), sedangkan persentase negatif tertinggi ada pada `Verifikasi Wajah / KTP` (82,4%).
- Terjadi kenaikan proporsi ulasan negatif dari 13,7% (Maret 2026) menjadi 25,9% (Juni 2026).

---

## Tahap 03: Preprocessing Teks (`03_preprocessing_brimo.py`)

Urutan pemrosesan teks pada 48.061 ulasan biner (setelah membuang 1.939 ulasan bintang 3):

1. **Case folding & cleaning:** ubah ke huruf kecil, hapus URL, mention, hashtag, emoji, dan tanda baca.
2. **Normalisasi slang (101 entri):** menyamakan kata tidak baku dan singkatan perbankan (`gak/ga/nggak -> tidak`, `tf -> transfer`, `trx -> transaksi`, `rek -> rekening`, `lemot -> lambat`), serta menghapus partikel percakapan (`dong`, `deh`, `sih`, dll.).
3. **Tokenisasi & stopword removal (165 kata):** gabungan 75 stopword Bahasa Indonesia, 79 Bahasa Inggris, dan 11 kata domain yang muncul merata di semua kelas (`brimo`, `bri`, `aplikasi`, `bank`, dll.).
4. **Stemming (PySastrawi) + 26 kata terlindungi:** kata kunci sentimen dan istilah teknis (`kecewa`, `error`, `crash`, `login`, `transfer`, `saldo`, `qris`, `verifikasi`, dll.) tidak di-stem agar maknanya tetap utuh.
5. **Kategorisasi topik:** pelabelan multi-label ke 10 domain fitur berdasarkan kata kunci pada teks asli.
6. **TF-IDF:** `max_features=5000`, `min_df=5`, `max_df=0.95`, `ngram_range=(1, 2)`, `sublinear_tf=True`.

Catatan keputusan desain:
- **Rating 3 dihapus** karena sering berisi campuran pujian dan keluhan atau sekadar pertanyaan, sehingga mengaburkan batas klasifikasi biner.
- **Tidak memakai SMOTE** karena interpolasi sintetis pada matriks TF-IDF *sparse* berdimensi 5.000 mudah memunculkan noise; penyeimbangan kelas ditangani lewat `class_weight='balanced'`.
- Kolom `nama_pengguna` dan `balasan_developer` tidak disertakan pada file ekspor demi privasi.

Output: `data/brimo_preprocessed.csv`, `data/brimo_tfidf_matrix.pkl`, `data/kamus_normalisasi.pkl`.

---

## Tahap 04: Perbandingan Skenario Dataset (`04_analisis_skenario_ulasan.py`)

Setelah preprocessing, cukup banyak ulasan positif yang hanya menyisakan 0-1 kata. Tahap ini menyiapkan dua versi dataset agar pengaruhnya bisa diuji secara langsung pada tahap modeling:

| Metrik | Skenario A (Semua Ulasan) | Skenario B (Min. 2 Kata) |
| :--- | :---: | :---: |
| Total data | 48.061 | 30.314 |
| Positif | 38.502 (80,1%) | 21.032 (69,4%) |
| Negatif | 9.559 (19,9%) | 9.282 (30,6%) |
| Rasio P:N | 4,03 : 1 | 2,27 : 1 |
| Rata-rata fitur/dokumen | 5,8 | 8,6 |
| Dokumen tanpa fitur TF-IDF | 988 | 111 |

Output: `data/brimo_skenario_a.csv`, `data/brimo_skenario_b.csv`, `data/brimo_tfidf_skenario_a.pkl`, `data/brimo_tfidf_skenario_b.pkl`.

---

## Tahap 05: Modeling Klasik (`05_modeling_klasik.py`)

Data dibagi dengan *stratified split* **70% Train / 15% Validation / 15% Test** (`random_state=42`). Enam model diuji pada kedua skenario (total 12 eksperimen): Logistic Regression, Linear SVM (terkalibrasi), Multinomial Naive Bayes, SGD Classifier, Ridge Classifier, dan Random Forest.

Prioritas metrik evaluasi:
1. **F1-Macro (utama):** menilai performa kedua kelas secara seimbang di kondisi data timpang.
2. **F1-Negatif (kritis bisnis):** mengukur akurasi deteksi keluhan pengguna.
3. **AUC-ROC (pendukung):** kemampuan pemisahan probabilistik.
4. **Accuracy (informasi tambahan):** tidak dijadikan acuan utama karena kelas positif dominan 80,1%.

Ringkasan hasil utama:
- **F1-Macro klasik tertinggi:** Random Forest (Skenario A) dengan `Val F1-Macro 0,8760` (`Test F1-Macro 0,8752`, `Test F1-Negatif 0,8062`, `AUC-ROC 0,9600`).
- **F1-Negatif klasik tertinggi:** Logistic Regression (Skenario B) dengan `Val F1-Negatif 0,8229` (`Rec-Negatif 0,9361`, `F1-Macro 0,8641`).

Cara memuat model tersimpan (`data/model_terbaik_klasik.pkl`):

```python
import pickle

with open("data/model_terbaik_klasik.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
vectorizer = bundle["vectorizer"]
label_map = bundle["label_map"]  # {0: "Negatif", 1: "Positif"}

X_baru = vectorizer.transform(["aplikasi sering error tidak bisa login"])
print(label_map[model.predict(X_baru)[0]])
```

Output: `data/hasil_modeling_klasik.csv`, `data/model_terbaik_klasik.pkl`, dan 4 grafik di `output_model/`.

---

## Tahap 06: Ekspor Data Dashboard (`06_export_dashboard_data.py`)

Menggabungkan `data/brimo_preprocessed.csv`, `data/hasil_modeling_klasik.csv`, hasil benchmark IndoBERT, dan (opsional) data mentah untuk menghasilkan 9 file CSV anonim di `dashboard_data/`:

- `01_ringkasan_kpi.csv` dan `02_distribusi_rating.csv`
- `03_tren_sentimen_bulan.csv` dan `04_tren_rating_bulan.csv`
- `05_sentimen_per_topik.csv` dan `07_top_kata_negatif.csv`
- `06_perbandingan_model.csv`
- `08_distribusi_jam.csv` dan `09_sample_ulasan.csv` (5.000 sampel tanpa nama pengguna)

---

## Spesifikasi Handoff untuk Tahap Deep Learning (IndoBERT)

1. **Input kolom:** untuk model berbasis Transformer seperti IndoBERT (`indobenchmark/indobert-base-p2`), gunakan kolom teks sebelum stemming agresif (`ulasan_asli` atau `ulasan_bersih`) dan kolom target `label` (`0 = Negatif`, `1 = Positif`).
2. **Skema split seragam:** gunakan `test_size=0.15`, lalu `val_size=0.1765` dari sisa 85% dengan `random_state=42` dan `stratify=y` agar hasil dapat dibandingkan secara adil dengan model klasik.
3. **Target kualitas (*quality gate*):** model *deep learning* harus melampaui baseline klasik (`F1-Macro > 0,876` dan `F1-Negatif > 0,823`).
4. **Hasil verifikasi downstream:** implementasi IndoBERT oleh tim berhasil mencapai `Accuracy 91,3%`, `F1-Macro 0,904`, `F1-Negatif 0,878`, dan `AUC-ROC 0,971` (tercatat pada `dashboard_data/06_perbandingan_model.csv`).
