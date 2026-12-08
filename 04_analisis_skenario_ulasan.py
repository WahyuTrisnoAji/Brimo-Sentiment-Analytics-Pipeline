"""
04_analisis_skenario_ulasan.py
Perbandingan dua skenario dataset untuk menguji dampak ulasan sangat pendek (0-1 kata):
    - Skenario A: seluruh ulasan biner dipertahankan
    - Skenario B: hanya ulasan dengan minimal 2 kata pada ulasan_final

Input:
    data/brimo_preprocessed.csv
Output:
    data/brimo_skenario_a.csv
    data/brimo_skenario_b.csv
    data/brimo_tfidf_skenario_a.pkl
    data/brimo_tfidf_skenario_b.pkl
"""

from collections import Counter
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

FILE_INPUT = os.path.join("data", "brimo_preprocessed.csv")
OUTPUT_DIR = "data"


def hitung_distribusi(label, dataframe):
    """Hitung dan tampilkan distribusi kelas sentimen pada satu skenario."""
    dist = dataframe["sentimen"].value_counts()
    total = len(dataframe)
    pos = int(dist.get("Positif", 0))
    neg = int(dist.get("Negatif", 0))
    rasio = pos / neg if neg > 0 else float("inf")

    print(f"\n  [{label}]")
    print(f"  Positif : {pos:>6,} ({pos / total * 100:5.1f}%)")
    print(f"  Negatif : {neg:>6,} ({neg / total * 100:5.1f}%)")
    print(f"  Total   : {total:>6,} | Rasio P:N = {rasio:.2f}:1")
    return {"positif": pos, "negatif": neg, "total": total, "rasio": rasio}


def build_tfidf(dataframe, label):
    """Bangun matriks TF-IDF untuk satu skenario dengan konfigurasi seragam."""
    tfidf = TfidfVectorizer(
        max_features=5000,
        min_df=5,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    teks = dataframe["ulasan_final"].fillna("")
    matrix = tfidf.fit_transform(teks)

    sparsity = (1 - matrix.nnz / (matrix.shape[0] * matrix.shape[1])) * 100
    feature_names = tfidf.get_feature_names_out()
    tokens_per_doc = np.diff(matrix.indptr)

    print(f"\n  [{label}]")
    print(f"  Dimensi          : {matrix.shape} | Sparsity: {sparsity:.2f}%")
    print(f"  Avg fitur/dok    : {tokens_per_doc.mean():.1f} | Dokumen 0 fitur: {(tokens_per_doc == 0).sum():,}")
    return matrix, tfidf, feature_names


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"[1/6] Memuat data: {FILE_INPUT}")
    df = pd.read_csv(FILE_INPUT)
    df["ulasan_final"] = df["ulasan_final"].fillna("")
    df["jumlah_kata"] = df["ulasan_final"].str.split().apply(len)
    print(f"  Total data: {len(df):,} baris")

    print("\n  Distribusi panjang teks (ulasan_final):")
    bins = [-1, 0, 1, 5, 10, 50, 10_000]
    labels_bin = ["0 kata", "1 kata", "2-5 kata", "6-10 kata", "11-50 kata", ">50 kata"]
    df["bin_kata"] = pd.cut(df["jumlah_kata"], bins=bins, labels=labels_bin, right=True)
    for label in labels_bin:
        count = int((df["bin_kata"] == label).sum())
        print(f"  - {label:12s}: {count:>6,} ({count / len(df) * 100:5.1f}%)")

    print("\n[2/6] Memisahkan Skenario A dan Skenario B...")
    df_a = df.copy()
    df_b = df[df["jumlah_kata"] >= 2].reset_index(drop=True)
    difilter = len(df_a) - len(df_b)
    print(f"  Skenario A : {len(df_a):,} ulasan")
    print(f"  Skenario B : {len(df_b):,} ulasan (tersaring: {difilter:,} / {difilter / len(df_a) * 100:.1f}%)")

    print("\n[3/6] Distribusi sentimen antar skenario:")
    stats_a = hitung_distribusi("Skenario A - Semua Ulasan", df_a)
    stats_b = hitung_distribusi("Skenario B - Min 2 Kata", df_b)

    ulasan_pendek = df[df["jumlah_kata"] < 2]
    print(f"\n[4/6] Top 15 kata tunggal yang tersaring (total 0-1 kata: {len(ulasan_pendek):,}):")
    kata_tunggal = ulasan_pendek["ulasan_final"].str.strip()
    kata_counter = Counter(k for k in kata_tunggal if k)
    for kata, count in kata_counter.most_common(15):
        dominan = ulasan_pendek[kata_tunggal == kata]["sentimen"].value_counts().index[0]
        print(f"  - '{kata:20s}': {count:>5,}x (dominan: {dominan})")

    print("\n[5/6] Ekstraksi TF-IDF untuk kedua skenario:")
    matrix_a, tfidf_a, features_a = build_tfidf(df_a, "Skenario A - Semua Ulasan")
    matrix_b, tfidf_b, features_b = build_tfidf(df_b, "Skenario B - Min 2 Kata")

    set_a, set_b = set(features_a), set(features_b)
    print(
        f"\n  Overlap vocabulary: sama={len(set_a & set_b):,}, "
        f"hanya A={len(set_a - set_b):,}, hanya B={len(set_b - set_a):,}"
    )

    tokens_a = np.diff(matrix_a.indptr)
    tokens_b = np.diff(matrix_b.indptr)
    print("\n  Ringkasan perbandingan:")
    print(f"  {'Metrik':<30s} {'Skenario A':>14s} {'Skenario B':>14s}")
    print(f"  {'Total data':<30s} {len(df_a):>14,} {len(df_b):>14,}")
    print(f"  {'Rasio P:N':<30s} {stats_a['rasio']:>13.2f}:1 {stats_b['rasio']:>13.2f}:1")
    print(f"  {'Avg fitur per dokumen':<30s} {tokens_a.mean():>14.1f} {tokens_b.mean():>14.1f}")
    print(f"  {'Dokumen tanpa fitur':<30s} {(tokens_a == 0).sum():>14,} {(tokens_b == 0).sum():>14,}")

    print("\n[6/6] Menyimpan dataset dan matriks TF-IDF kedua skenario...")
    kolom_export = [
        "review_id", "ulasan_asli", "ulasan_bersih", "ulasan_final",
        "rating", "sentimen", "label", "topik", "jumlah_kata",
    ]
    kolom_tersedia = [c for c in kolom_export if c in df_a.columns]

    csv_a = os.path.join(OUTPUT_DIR, "brimo_skenario_a.csv")
    csv_b = os.path.join(OUTPUT_DIR, "brimo_skenario_b.csv")
    df_a[kolom_tersedia].to_csv(csv_a, index=False, encoding="utf-8-sig")
    df_b[kolom_tersedia].to_csv(csv_b, index=False, encoding="utf-8-sig")

    for pkl_name, matrix, vec, df_s, feats, label_sk in [
        ("brimo_tfidf_skenario_a.pkl", matrix_a, tfidf_a, df_a, features_a, "A - Semua Ulasan"),
        ("brimo_tfidf_skenario_b.pkl", matrix_b, tfidf_b, df_b, features_b, "B - Min 2 Kata"),
    ]:
        pkl_path = os.path.join(OUTPUT_DIR, pkl_name)
        with open(pkl_path, "wb") as f:
            pickle.dump(
                {
                    "matrix": matrix,
                    "vectorizer": vec,
                    "labels": df_s["label"].values,
                    "feature_names": feats.tolist(),
                    "skenario": label_sk,
                },
                f,
            )
        print(f"  Disimpan: {pkl_path} ({os.path.getsize(pkl_path) / (1024 * 1024):.2f} MB)")

    print("\nSelesai. Kedua skenario siap untuk tahap modeling.")


if __name__ == "__main__":
    main()
