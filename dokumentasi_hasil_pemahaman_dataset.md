# Catatan Pemahaman Data Awal: Ulasan BRImo

**Proyek Kerja Praktik Bank BRI | 24 Juni 2026**

> **Catatan status dokumen:** Ini adalah arsip hasil inspeksi manual data mentah pada tahap awal (*pre-EDA*). Beberapa temuan awal (misalnya pola balasan developer yang setelah dicek penuh ternyata mencapai ~99% di semua rating) serta penamaan skrip final diperbarui di [README.md](README.md) dan [dokumentasi_proyek.md](dokumentasi_proyek.md).

---

## 1. Informasi Umum Dataset

| Atribut | Nilai |
| :--- | :--- |
| Sumber Data | Google Play Store (`id.co.bri.brimo`) |
| Aplikasi Target | BRImo (BRI Mobile Banking) |
| Metode Pengumpulan | Web scraping menggunakan `google-play-scraper` |
| Total Data Awal | 50.000 ulasan |
| Platform | Android (Google Play Store Indonesia) |
| Tanggal Pengumpulan | 19 - 24 Juni 2026 (mencakup ulasan Desember 2025 - Juni 2026) |

---

## 2. Struktur Kolom Data Mentah

| Kolom | Tipe Data | Keterangan |
| :--- | :--- | :--- |
| `review_id` | String | ID unik ulasan dari Google Play |
| `nama_pengguna` | String | Nama akun Google penulis ulasan |
| `rating` | Integer (1-5) | Nilai bintang yang diberikan pengguna |
| `ulasan` | String | Teks ulasan pengguna (fitur utama) |
| `tanggal_ulasan` | DateTime | Waktu ulasan dipublikasikan |
| `jumlah_likes` | Integer | Jumlah pengguna lain yang menyukai ulasan |
| `balasan_developer` | String / NaN | Balasan resmi dari tim CS BRI |
| `tanggal_balasan` | DateTime / NaN | Waktu balasan developer dipublikasikan |
| `versi_aplikasi` | String / NaN | Versi aplikasi BRImo saat ulasan ditulis |

---

## 3. Hasil Inspeksi Manual per Kolom

### 3.1 Kolom `ulasan`

Selain opini positif dan negatif murni, sebagian pengguna memakai kolom ulasan untuk mengajukan pertanyaan teknis atau meminta fitur baru:

- Opini positif: *"Aplikasi BRImo sangat membantu, mudah digunakan"*
- Opini negatif: *"Sering error dan tidak bisa login, sangat mengecewakan"*
- Pertanyaan: *"Kenapa saldo saya tidak bisa ditarik?"*
- Permintaan fitur: *"Tolong tambahkan fitur QRIS ya"*
- Laporan bug: *"Tombol transfer tiba-tiba tidak muncul"*

Ulasan bertipe pertanyaan dan permintaan fitur ditandai tersendiri pada tahap EDA (`02_eda_brimo.py`) agar bisa dibedakan dari opini murni.

### 3.2 Kolom `jumlah_likes`

Sebagian besar baris bernilai `0` dan sangat jarang melebihi 5. Karena variansinya rendah, kolom ini tidak dipakai sebagai fitur pemodelan, tetapi tetap dipertahankan di EDA untuk melihat keluhan yang paling banyak disetujui pengguna lain.

### 3.3 Kolom `balasan_developer`

Teks balasan developer BRI cenderung memakai template resmi dan memuat nama agen CS di bagian penutup. Kolom ini diubah menjadi indikator biner `ada_balasan` (0/1) untuk kebutuhan EDA responsivitas layanan, lalu dibuang dari dataset publikasi demi menjaga privasi nama agen CS.

### 3.4 Kolom `review_id`

Tidak memiliki makna semantik untuk klasifikasi sentimen, tetapi dipertahankan sebagai kunci deduplikasi dan penelusuran data (*traceability*).

### 3.5 Kolom `nama_pengguna`

Mengandung nama akun Google pengguna. Hanya dipakai sementara di tahap EDA lokal untuk menghitung *repeat reviewers* (tanpa menampilkan nama pada grafik), lalu dihapus sepenuhnya dari semua file keluaran terolah (`brimo_preprocessed.csv` dan `dashboard_data/`) demi privasi pengguna.

---

## 4. Ringkasan Keputusan per Kolom

| Kolom | Dipakai di Model | Fungsi di EDA | Keputusan Pengolahan |
| :--- | :---: | :--- | :--- |
| `review_id` | Tidak | Deduplikasi & audit data | Simpan sebagai ID, tidak masuk fitur model |
| `nama_pengguna` | Tidak | Deteksi *repeat reviewer* | Hapus dari seluruh dataset terolah (privasi) |
| `ulasan` | Ya (fitur utama) | N-gram, topik, churn, word cloud | Bersihkan, normalisasi, stopword removal, stemming |
| `rating` | Ya (sumber label) | Distribusi bintang & tren | Konversi ke label sentimen biner |
| `tanggal_ulasan` | Tidak | Tren bulanan & pola jam | Ekstrak bulan, hari, dan jam |
| `jumlah_likes` | Tidak | Identifikasi keluhan viral | Simpan untuk EDA, drop dari fitur model |
| `balasan_developer` | Tidak | Persentase & waktu respons | Buat kolom biner `ada_balasan`, drop teks balasan dari publikasi |
| `versi_aplikasi` | Tidak | Rating & sentimen per versi | Simpan sebagai metadata analisis rilis |

---

## 5. Aturan Konversi Rating ke Label Sentimen

| Rating | Label Sentimen | Kode | Keterangan |
| :---: | :--- | :---: | :--- |
| 1 - 2 bintang | Negatif | `0` | Tidak puas / keluhan |
| 3 bintang | Netral | - | Dihapus pada pemodelan biner karena sering ambigu |
| 4 - 5 bintang | Positif | `1` | Puas / apresiasi |

Catatan: Rating bintang tidak selalu selaras dengan teks (misalnya memberi bintang 5 sambil menuliskan keluhan kendala login). Hal ini menjadi salah satu alasan mengapa pemodelan lanjutan menggunakan IndoBERT tetap diperlukan untuk membaca konteks kalimat.

---

## 6. Keterbatasan Data

1. **Satu platform:** hanya mencakup pengguna Android (Google Play Store), belum mewakili pengguna iOS.
2. **Self-selection bias:** pengguna yang sedang mengalami kendala atau sangat puas lebih terdorong menulis ulasan dibanding pengguna biasa.
3. **Campuran tipe teks:** sebagian ulasan berupa pertanyaan layanan pelanggan, bukan opini murni.
4. **Interaksi likes rendah:** mayoritas ulasan memiliki `jumlah_likes = 0`.
