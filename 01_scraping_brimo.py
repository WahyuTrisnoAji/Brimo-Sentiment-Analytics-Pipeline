"""
01_scraping_brimo.py
Pengumpulan ulasan publik aplikasi BRImo (id.co.bri.brimo) dari Google Play Store.

Output:
    data/brimo_ulasan_raw_<YYYYMMDD_HHMMSS>.csv (UTF-8 with BOM)
"""

from datetime import datetime
import os
import time

import pandas as pd
from google_play_scraper import Sort, app, reviews

APP_ID = "id.co.bri.brimo"
BAHASA = "id"
NEGARA = "id"
BATCH_SIZE = 200
TARGET_TOTAL = 50_000
DELAY_DETIK = 1.5
RETRY_DELAY_DETIK = 10
MAX_CONSECUTIVE_ERRORS = 5
OUTPUT_DIR = "data"

KOLOM_API = [
    "reviewId",
    "userName",
    "score",
    "content",
    "at",
    "thumbsUpCount",
    "replyContent",
    "repliedAt",
    "appVersion",
]

KOLOM_OUTPUT = [
    "review_id",
    "nama_pengguna",
    "rating",
    "ulasan",
    "tanggal_ulasan",
    "jumlah_likes",
    "balasan_developer",
    "tanggal_balasan",
    "versi_aplikasi",
]


def ambil_info_aplikasi():
    """Ambil metadata publik aplikasi BRImo dari Google Play Store."""
    print("\n[1/5] Mengambil informasi aplikasi...")
    info = app(APP_ID, lang=BAHASA, country=NEGARA)

    print(f"  Nama App       : {info.get('title', 'N/A')}")
    print(f"  Developer      : {info.get('developer', 'N/A')}")
    print(f"  Rating         : {info.get('score', 0):.2f} / 5.0")
    print(f"  Total Rating   : {info.get('ratings', 'N/A'):,}")
    print(f"  Total Install  : {info.get('realInstalls', 'N/A'):,}")
    print(f"  Versi Terbaru  : {info.get('version', 'N/A')}")
    return info


def scraping_ulasan():
    """Ambil ulasan secara bertahap per batch dengan jeda untuk menghindari rate limit."""
    print(f"\n[2/5] Mengambil {TARGET_TOTAL:,} ulasan terbaru...")

    semua_ulasan = []
    continuation_token = None
    batch_ke = 0
    error_berturut = 0

    while len(semua_ulasan) < TARGET_TOTAL:
        batch_ke += 1
        sisa = TARGET_TOTAL - len(semua_ulasan)
        jumlah_batch = min(BATCH_SIZE, sisa)

        try:
            result, continuation_token = reviews(
                APP_ID,
                lang=BAHASA,
                country=NEGARA,
                sort=Sort.NEWEST,
                count=jumlah_batch,
                continuation_token=continuation_token,
                filter_score_with=None,
            )
            error_berturut = 0

            if not result:
                print(f"  Batch {batch_ke}: tidak ada data lagi. Berhenti.")
                break

            semua_ulasan.extend(result)
            persen = (len(semua_ulasan) / TARGET_TOTAL) * 100
            print(
                f"  Batch {batch_ke:3d} | +{len(result):3d} ulasan | "
                f"Total: {len(semua_ulasan):,} / {TARGET_TOTAL:,} ({persen:.1f}%)"
            )

            if continuation_token is None:
                print("  Halaman ulasan sudah habis. Berhenti.")
                break

            time.sleep(DELAY_DETIK)

        except Exception as err:
            error_berturut += 1
            print(f"  Error pada batch {batch_ke} ({error_berturut}/{MAX_CONSECUTIVE_ERRORS}): {err}")
            if error_berturut >= MAX_CONSECUTIVE_ERRORS:
                print("  Batas retry tercapai. Menyimpan data yang sudah terkumpul.")
                break
            time.sleep(RETRY_DELAY_DETIK)

    print(f"  Total terkumpul: {len(semua_ulasan):,} ulasan")
    return semua_ulasan


def proses_dataframe(data_mentah):
    """Konversi hasil scraping ke DataFrame, hapus duplikat review_id dan ulasan kosong."""
    print("\n[3/5] Membersihkan data hasil scraping...")
    if not data_mentah:
        raise ValueError("Tidak ada data ulasan yang berhasil diambil.")

    df = pd.DataFrame(data_mentah)[KOLOM_API].copy()
    df.columns = KOLOM_OUTPUT

    jumlah_awal = len(df)
    duplikat = int(df.duplicated(subset=["review_id"]).sum())
    df = df.drop_duplicates(subset=["review_id"])

    mask_valid = df["ulasan"].notna() & (df["ulasan"].astype(str).str.strip().str.len() > 0)
    kosong = int((~mask_valid).sum())
    df = df[mask_valid].reset_index(drop=True)

    print(f"  Data mentah      : {jumlah_awal:,} baris")
    print(f"  Duplikat dihapus : {duplikat:,} baris")
    print(f"  Ulasan kosong    : {kosong:,} baris dihapus")
    print(f"  Data bersih      : {len(df):,} baris")
    return df


def tampilkan_statistik(df):
    """Tampilkan ringkasan distribusi rating dan rentang waktu ulasan."""
    print("\n[4/5] Ringkasan dataset:")
    print(f"  Rentang waktu     : {df['tanggal_ulasan'].min()} s.d. {df['tanggal_ulasan'].max()}")
    print(f"  Rata-rata rating  : {df['rating'].mean():.2f}")
    print(f"  Ulasan ber-likes  : {(df['jumlah_likes'] > 0).sum():,}")
    print(f"  Dibalas developer : {df['balasan_developer'].notna().sum():,}")
    print(f"  Ada versi app     : {df['versi_aplikasi'].notna().sum():,}")

    print("\n  Distribusi rating:")
    for rating in [5, 4, 3, 2, 1]:
        jumlah = int((df["rating"] == rating).sum())
        persen = (jumlah / len(df)) * 100
        print(f"    Bintang {rating} : {jumlah:>6,} ({persen:5.1f}%)")


def simpan_csv(df):
    """Simpan DataFrame ke CSV dengan encoding UTF-8 BOM agar terbaca rapi di Excel."""
    print("\n[5/5] Menyimpan file CSV...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(OUTPUT_DIR, f"brimo_ulasan_raw_{timestamp}.csv")
    df.to_csv(filename, index=False, encoding="utf-8-sig")

    size_mb = os.path.getsize(filename) / (1024 * 1024)
    print(f"  File   : {filename}")
    print(f"  Ukuran : {size_mb:.2f} MB ({len(df):,} baris x {len(df.columns)} kolom)")
    return filename


def main():
    waktu_mulai = time.time()
    print(f"Scraping ulasan {APP_ID} (target {TARGET_TOTAL:,}) - {datetime.now():%Y-%m-%d %H:%M:%S}")

    ambil_info_aplikasi()
    data_mentah = scraping_ulasan()
    df = proses_dataframe(data_mentah)
    tampilkan_statistik(df)
    output_file = simpan_csv(df)

    durasi = time.time() - waktu_mulai
    print(f"\nSelesai dalam {durasi:.0f} detik ({durasi / 60:.1f} menit). Output: {output_file}")


if __name__ == "__main__":
    main()
