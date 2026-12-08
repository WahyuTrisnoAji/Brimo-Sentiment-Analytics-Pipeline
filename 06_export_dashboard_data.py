"""
06_export_dashboard_data.py
Agregasi hasil preprocessing dan benchmark model menjadi 9 file CSV anonim
siap impor ke Power BI atau Google Looker Studio.

Input:
    data/brimo_preprocessed.csv
    data/hasil_modeling_klasik.csv
    data/brimo_ulasan_raw_*.csv (opsional, untuk KPI total awal & distribusi rating 3)
Output:
    dashboard_data/01_ringkasan_kpi.csv s.d. 09_sample_ulasan.csv
"""

from collections import Counter
import glob
import os

import pandas as pd

DATA_DIR = "data"
OUTPUT_DIR = "dashboard_data"
DEFAULT_RAW = os.path.join(DATA_DIR, "brimo_ulasan_raw_240626.csv")

# Hasil evaluasi model downstream IndoBERT (Stream 2) sebagai pembanding di dashboard
INDOBERT_BENCHMARK = {
    "Skenario": "B - Min 2 Kata (Deep Learning)",
    "Model": "IndoBERT",
    "Accuracy": 0.913,
    "F1-Macro": 0.904,
    "F1-Positif": 0.930,
    "F1-Negatif": 0.878,
    "Prec-Negatif": 0.891,
    "Rec-Negatif": 0.865,
    "Prec-Positif": 0.925,
    "Rec-Positif": 0.935,
    "AUC-ROC": 0.971,
}

STOPWORDS_NEGATIF = {
    "yang", "di", "ke", "dari", "dan", "atau", "ini", "itu", "ada",
    "untuk", "tidak", "bisa", "sudah", "saya", "kami", "kita", "tapi",
    "dengan", "lebih", "juga", "aja", "saja", "mau", "masih", "akan",
    "lagi", "punya", "karena", "padahal", "harus", "sama", "kalo",
    "kalau", "terus", "trus", "jadi", "saat", "agar", "nya", "dong",
    "nih", "sih", "lah", "deh", "banget", "sangat", "sekali",
    "tolong", "mohon", "please", "kok", "emang", "memang", "gimana",
    "kenapa", "krena", "karna", "dr", "sy", "gw", "gue",
}


def find_raw_csv():
    if os.path.exists(DEFAULT_RAW):
        return DEFAULT_RAW
    candidates = sorted(glob.glob(os.path.join(DATA_DIR, "brimo_ulasan_raw_*.csv")))
    return candidates[-1] if candidates else None


def save_csv(df, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  [saved] {path} ({len(df):,} baris)")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    preproc_path = os.path.join(DATA_DIR, "brimo_preprocessed.csv")
    print(f"Memuat data terolah: {preproc_path}")
    df = pd.read_csv(preproc_path, parse_dates=["tanggal_ulasan"])
    n_total = len(df)
    n_positif = int((df["sentimen"] == "Positif").sum())
    n_negatif = int((df["sentimen"] == "Negatif").sum())
    avg_rating = round(float(df["rating"].mean()), 2)

    raw_path = find_raw_csv()
    df_raw = pd.read_csv(raw_path, usecols=["review_id", "rating"]) if raw_path else None
    if df_raw is not None:
        df_raw = df_raw.drop_duplicates(subset="review_id")

    # 1. Ringkasan KPI
    periode_teks = (
        f"{df['tanggal_ulasan'].min().strftime('%b %Y')} - "
        f"{df['tanggal_ulasan'].max().strftime('%b %Y')}"
    )
    kpi_rows = []
    if df_raw is not None:
        n_raw = len(df_raw)
        n_netral = int((df_raw["rating"] == 3).sum())
        avg_raw = round(float(df_raw["rating"].mean()), 2)
        kpi_rows.extend([
            ("Total Ulasan Terkumpul", n_raw, 100.0, f"{n_raw:,} ulasan"),
            ("Total Ulasan Dianalisis", n_total, round(n_total / n_raw * 100, 1), f"{n_total:,} ulasan"),
            ("Ulasan Netral Dihapus", n_netral, round(n_netral / n_raw * 100, 1), f"{n_netral:,} ulasan (rating 3)"),
        ])
    else:
        kpi_rows.append(("Total Ulasan Dianalisis", n_total, 100.0, f"{n_total:,} ulasan"))

    kpi_rows.extend([
        ("Sentimen Positif", n_positif, round(n_positif / n_total * 100, 1), f"{n_positif:,} ulasan"),
        ("Sentimen Negatif", n_negatif, round(n_negatif / n_total * 100, 1), f"{n_negatif:,} ulasan"),
        ("Rata-rata Rating", avg_rating, None, f"{avg_rating} / 5.0"),
    ])
    if df_raw is not None:
        kpi_rows.append(("Rata-rata Rating (Data Asli)", avg_raw, None, f"{avg_raw} / 5.0"))
    kpi_rows.append(("Periode Data", None, None, periode_teks))

    kpi = pd.DataFrame(kpi_rows, columns=["Metrik", "Nilai_Angka", "Nilai_Persen", "Nilai_Teks"])
    save_csv(kpi, "01_ringkasan_kpi.csv")

    # 2. Distribusi rating (1-5 bintang jika data raw tersedia)
    sumber_rating = df_raw if df_raw is not None else df
    dist_rating = sumber_rating["rating"].value_counts().sort_index().reset_index()
    dist_rating.columns = ["Rating", "Jumlah"]
    dist_rating["Persen"] = (dist_rating["Jumlah"] / len(sumber_rating) * 100).round(1)
    dist_rating["Label"] = dist_rating["Rating"].apply(lambda x: f"Bintang {int(x)}")
    save_csv(dist_rating, "02_distribusi_rating.csv")

    # 3. Tren sentimen per bulan
    df["bulan"] = df["tanggal_ulasan"].dt.to_period("M").astype(str)
    tren = df.groupby(["bulan", "sentimen"]).size().unstack(fill_value=0).reset_index()
    tren.columns.name = None
    for col in ("Positif", "Negatif"):
        if col not in tren.columns:
            tren[col] = 0
    tren["Total"] = tren["Positif"] + tren["Negatif"]
    tren["Pct_Negatif"] = (tren["Negatif"] / tren["Total"] * 100).round(1)
    save_csv(tren.sort_values("bulan"), "03_tren_sentimen_bulan.csv")

    # 4. Tren rating per bulan
    tren_rating = df.groupby("bulan")["rating"].agg(["mean", "count", "std"]).reset_index()
    tren_rating.columns = ["Bulan", "Avg_Rating", "Jumlah_Ulasan", "Std_Rating"]
    tren_rating["Avg_Rating"] = tren_rating["Avg_Rating"].round(2)
    tren_rating["Std_Rating"] = tren_rating["Std_Rating"].round(2)
    save_csv(tren_rating.sort_values("Bulan"), "04_tren_rating_bulan.csv")

    # 5. Sentimen per topik fitur
    df_topik = df[["sentimen", "topik"]].dropna(subset=["topik"]).copy()
    df_topik["topik_list"] = df_topik["topik"].str.split("|")
    df_exp = df_topik.explode("topik_list")
    df_exp["topik_list"] = df_exp["topik_list"].str.strip()
    df_exp = df_exp[df_exp["topik_list"] != "Lainnya"]

    sent_topik = df_exp.groupby(["topik_list", "sentimen"]).size().unstack(fill_value=0).reset_index()
    sent_topik.columns.name = None
    for col in ("Positif", "Negatif"):
        if col not in sent_topik.columns:
            sent_topik[col] = 0
    sent_topik["Total"] = sent_topik["Positif"] + sent_topik["Negatif"]
    sent_topik["Pct_Negatif"] = (sent_topik["Negatif"] / sent_topik["Total"] * 100).round(1)
    sent_topik["Status"] = sent_topik["Pct_Negatif"].apply(
        lambda x: "KRITIS" if x >= 40 else ("PERHATIAN" if x >= 25 else "BAIK")
    )
    sent_topik = (
        sent_topik[sent_topik["Total"] >= 50]
        .sort_values("Pct_Negatif", ascending=False)
        .rename(columns={"topik_list": "Topik"})
    )
    save_csv(sent_topik, "05_sentimen_per_topik.csv")

    # 6. Perbandingan semua model (Klasik + IndoBERT)
    model_df = pd.read_csv(os.path.join(DATA_DIR, "hasil_modeling_klasik.csv"))
    model_df = pd.concat([model_df, pd.DataFrame([INDOBERT_BENCHMARK])], ignore_index=True)
    model_df["Tipe"] = model_df["Model"].apply(
        lambda x: "Deep Learning" if x == "IndoBERT" else "Classical ML"
    )
    for col in ("Accuracy", "F1-Macro", "F1-Negatif", "AUC-ROC"):
        model_df[f"{col}_Pct"] = (pd.to_numeric(model_df[col], errors="coerce") * 100).round(1)
    save_csv(model_df, "06_perbandingan_model.csv")

    # 7. Top 30 kata dominan ulasan negatif
    teks_neg = df[df["sentimen"] == "Negatif"]["ulasan_bersih"].dropna()
    all_words = " ".join(teks_neg).split()
    filtered = [w for w in all_words if len(w) > 3 and w not in STOPWORDS_NEGATIF]
    word_df = pd.DataFrame(Counter(filtered).most_common(30), columns=["Kata", "Frekuensi"])
    word_df["Rank"] = range(1, len(word_df) + 1)
    save_csv(word_df, "07_top_kata_negatif.csv")

    # 8. Distribusi jam ulasan
    df["jam"] = df["tanggal_ulasan"].dt.hour
    dist_jam = df.groupby(["jam", "sentimen"]).size().unstack(fill_value=0).reset_index()
    dist_jam.columns.name = None
    for col in ("Positif", "Negatif"):
        if col not in dist_jam.columns:
            dist_jam[col] = 0
    save_csv(dist_jam.sort_values("jam"), "08_distribusi_jam.csv")

    # 9. Sampel 5.000 ulasan anonim (tanpa kolom nama_pengguna)
    sample_df = (
        df[["tanggal_ulasan", "rating", "sentimen", "topik", "ulasan_asli"]]
        .sample(n=min(5000, len(df)), random_state=42)
        .reset_index(drop=True)
    )
    sample_df["tanggal_ulasan"] = sample_df["tanggal_ulasan"].dt.strftime("%Y-%m-%d")
    save_csv(sample_df, "09_sample_ulasan.csv")

    print(f"\nSelesai. Seluruh 9 file CSV tersimpan di folder {OUTPUT_DIR}/.")


if __name__ == "__main__":
    main()
