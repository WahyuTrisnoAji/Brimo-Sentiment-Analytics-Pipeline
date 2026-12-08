"""
02_eda_brimo.py
Exploratory Data Analysis (EDA) ulasan aplikasi BRImo dari Google Play Store.

Menghasilkan 20 grafik visualisasi di folder output_eda/ yang mencakup:
distribusi rating/sentimen, panjang teks, n-gram (unigram/bigram/trigram),
tren temporal, respons developer, topik keluhan, pain-point severity,
pergeseran sentimen per versi, repeat reviewer, word cloud, dan korelasi.
"""

from collections import Counter
import glob
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

DEFAULT_INPUT = os.path.join("data", "brimo_ulasan_raw_240626.csv")
OUTPUT_DIR = "output_eda"

COLORS_RATING = ["#d32f2f", "#f57c00", "#fbc02d", "#7cb342", "#388e3c"]
COLORS_SENTIMEN = {"Positif": "#388e3c", "Netral": "#fbc02d", "Negatif": "#d32f2f"}
SENTIMENT_ORDER = ["Positif", "Netral", "Negatif"]

STOPWORDS_EDA = {
    "yang", "di", "dan", "ini", "itu", "dengan", "untuk", "tidak", "dari",
    "ke", "pada", "ada", "juga", "saya", "sudah", "bisa", "ya", "aja",
    "nya", "tapi", "jadi", "lagi", "kok", "gak", "ga", "udah", "mau",
    "dong", "deh", "sih", "kan", "yg", "tp", "sm", "kalo", "kalau",
    "se", "si", "lah", "tuh", "nih", "tau", "dg", "sdh", "krn", "krna",
    "the", "is", "and", "to", "of", "a", "in", "it", "very", "good",
    "app", "i", "my", "but", "so", "this", "was", "have", "are", "be",
}

TOPIK_KEYWORDS = {
    "Login / Akses Akun": ["login", "masuk", "log in", "password", "pin", "sandi", "lupa password", "lupa pin"],
    "Transfer / Transaksi": ["transfer", "transaksi", "kirim", "bayar", "pembayaran", "gagal transfer", "gagal transaksi"],
    "Layar Putih / Blank": ["layar putih", "putih", "blank", "white screen", "layar kosong"],
    "Error / Bug / Crash": ["error", "bug", "crash", "force close", "berhenti", "not responding", "macet"],
    "Verifikasi Wajah / KTP": ["verifikasi wajah", "verifikasi", "face", "ktp", "foto ktp", "selfie", "biometrik"],
    "Jaringan / Koneksi": ["jaringan", "koneksi", "internet", "server", "timeout", "connection", "sinyal"],
    "Update / Instalasi": ["update", "instal", "install", "upgrade", "versi terbaru", "pembaruan"],
    "QRIS": ["qris", "qr", "scan qr", "barcode"],
    "Saldo / Mutasi": ["saldo", "mutasi", "rekening", "balance"],
    "UI / Tampilan": ["tampilan", "desain", "ui", "ux", "user interface", "tema", "dark mode"],
}

KATA_INGGRIS = {
    "the", "is", "are", "was", "were", "have", "has", "had", "been", "being",
    "will", "would", "could", "should", "can", "may", "might", "shall",
    "very", "good", "great", "nice", "bad", "best", "worst", "love", "hate",
    "thank", "thanks", "please", "help", "need", "want", "like", "just",
    "really", "always", "never", "still", "because", "after", "before",
    "excellent", "amazing", "awesome", "terrible", "horrible", "wonderful",
}

CHURN_KEYWORDS = [
    "uninstall", "uninstal", "hapus", "delete", "copot",
    "pindah bank", "pindah ke", "ganti bank", "ganti aplikasi",
    "cabut", "tinggalkan", "berhenti pakai", "tidak mau pakai",
    "kapok", "menyesal", "kecewa berat", "sangat kecewa",
    "tutup rekening", "tutup akun",
]

COMPETITORS = {
    "BCA": ["bca", "bca mobile", "m-bca", "mybca"],
    "Mandiri": ["mandiri", "livin", "livin mandiri"],
    "BNI": ["bni", "bni mobile", "bni banking"],
    "BSI": ["bsi", "bsi mobile"],
    "DANA": ["dana"],
    "OVO": ["ovo"],
    "GoPay": ["gopay", "go-pay"],
    "ShopeePay": ["shopeepay", "shopee pay"],
    "Bank Jago": ["jago", "bank jago"],
    "SeaBank": ["seabank", "sea bank"],
    "Blu by BCA": ["blu"],
}

REQUEST_PATTERNS = [
    re.compile(r"tolong\s+(?:tambah|buat|sedia|perbaiki|update)"),
    re.compile(r"mohon\s+(?:tambah|buat|sedia|perbaiki|update)"),
    re.compile(r"kapan\s+(?:ada|bisa|fitur)"),
    re.compile(r"harap\s+(?:tambah|buat|sedia|perbaiki)"),
    re.compile(r"semoga\s+(?:ada|bisa|ditambah)"),
    re.compile(r"seharusnya\s+(?:ada|bisa)"),
    re.compile(r"lebih\s+baik\s+(?:kalau|jika|bila)"),
    re.compile(r"tambah(?:kan|in)?\s+fitur"),
    re.compile(r"perlu\s+(?:ada|ditambah)"),
    re.compile(r"butuh\s+(?:fitur|menu)"),
]

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")


def resolve_input_file():
    """Gunakan file raw default jika ada, atau cari file brimo_ulasan_raw_*.csv terbaru."""
    if os.path.exists(DEFAULT_INPUT):
        return DEFAULT_INPUT
    candidates = sorted(glob.glob(os.path.join("data", "brimo_ulasan_raw_*.csv")))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(
        "File ulasan mentah tidak ditemukan di folder data/. Jalankan 01_scraping_brimo.py terlebih dahulu."
    )


def rating_to_sentiment(rating):
    if rating <= 2:
        return "Negatif"
    if rating == 3:
        return "Netral"
    return "Positif"


def tokenize_simple(text):
    tokens = TOKEN_PATTERN.findall(str(text).lower())
    return [t for t in tokens if t not in STOPWORDS_EDA and len(t) > 1]


def get_ngrams(tokens_series, n=1):
    counter = Counter()
    for tokens in tokens_series:
        for i in range(len(tokens) - n + 1):
            counter[" ".join(tokens[i : i + n])] += 1
    return counter


def categorize_topic(text):
    text_lower = str(text).lower()
    topics = [t for t, kws in TOPIK_KEYWORDS.items() if any(kw in text_lower for kw in kws)]
    return topics if topics else ["Lainnya"]


def detect_language(text):
    words = str(text).lower().split()
    if len(words) < 2:
        return "Tidak Terdeteksi"
    eng_count = sum(1 for w in words if w in KATA_INGGRIS)
    return "Inggris" if (eng_count / len(words)) > 0.4 else "Indonesia"


def detect_churn(text):
    text_lower = str(text).lower()
    return [kw for kw in CHURN_KEYWORDS if kw in text_lower]


def detect_competitors(text):
    text_lower = str(text).lower()
    return [comp for comp, kws in COMPETITORS.items() if any(kw in text_lower for kw in kws)]


def detect_feature_request(text):
    text_lower = str(text).lower()
    return any(pat.search(text_lower) for pat in REQUEST_PATTERNS)


def save_fig(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"  [saved] {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["font.size"] = 10

    file_path = resolve_input_file()
    print(f"Memuat data: {file_path}")
    df = pd.read_csv(file_path)
    print(f"  Dimensi awal: {len(df):,} baris x {len(df.columns)} kolom")

    duplikat = int(df.duplicated(subset="review_id").sum())
    if duplikat > 0:
        df = df.drop_duplicates(subset="review_id").reset_index(drop=True)
        print(f"  Duplikat dihapus: {duplikat:,} -> tersisa {len(df):,} baris")

    # 1. Distribusi rating
    dist_rating = df["rating"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(dist_rating.index, dist_rating.values, color=COLORS_RATING, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, dist_rating.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xlabel("Rating (Bintang)")
    ax.set_ylabel("Jumlah Ulasan")
    ax.set_title("Distribusi Rating Ulasan BRImo")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    save_fig("01_distribusi_rating.png")

    # 2. Distribusi sentimen
    df["sentimen"] = df["rating"].apply(rating_to_sentiment)
    dist_sentimen = df["sentimen"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    vals = [dist_sentimen.get(s, 0) for s in SENTIMENT_ORDER]
    bars = ax.bar(SENTIMENT_ORDER, vals, color=[COLORS_SENTIMEN[s] for s in SENTIMENT_ORDER],
                  edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                f"{val:,} ({val / len(df) * 100:.1f}%)", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_ylabel("Jumlah Ulasan")
    ax.set_title("Distribusi Sentimen Ulasan BRImo")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    save_fig("02_distribusi_sentimen.png")

    # 3. Panjang teks ulasan & deteksi pertanyaan
    df["ulasan"] = df["ulasan"].fillna("")
    df["jumlah_kata"] = df["ulasan"].apply(lambda x: len(str(x).split()))
    df["is_pertanyaan"] = df["ulasan"].str.contains(r"\?", regex=True, na=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["jumlah_kata"], bins=50, color="#1976d2", edgecolor="white", alpha=0.9)
    axes[0].axvline(df["jumlah_kata"].mean(), color="red", linestyle="--",
                    label=f"Mean: {df['jumlah_kata'].mean():.1f}")
    axes[0].set_xlabel("Jumlah Kata")
    axes[0].set_ylabel("Frekuensi")
    axes[0].set_title("Distribusi Panjang Ulasan (Kata)")
    axes[0].legend()

    for s in SENTIMENT_ORDER:
        axes[1].hist(df[df["sentimen"] == s]["jumlah_kata"], bins=50, alpha=0.6,
                     label=s, color=COLORS_SENTIMEN[s])
    axes[1].set_xlabel("Jumlah Kata")
    axes[1].set_ylabel("Frekuensi")
    axes[1].set_title("Distribusi Panjang Ulasan per Sentimen")
    axes[1].legend()
    save_fig("03_distribusi_panjang_teks.png")

    # 4 & 5. Top Unigram & Bigram per sentimen
    df["tokens"] = df["ulasan"].apply(tokenize_simple)
    for n_val, judul, fname in [
        (1, "Kata Paling Sering Muncul per Sentimen", "04_top_unigram_per_sentimen.png"),
        (2, "Frasa (Bigram) Paling Sering Muncul per Sentimen", "05_top_bigram_per_sentimen.png"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for idx, s in enumerate(SENTIMENT_ORDER):
            top15 = get_ngrams(df[df["sentimen"] == s]["tokens"], n_val).most_common(15)
            labels_n = [w for w, _ in top15][::-1]
            counts_n = [c for _, c in top15][::-1]
            axes[idx].barh(labels_n, counts_n, color=COLORS_SENTIMEN[s], edgecolor="white")
            axes[idx].set_title(f"Top 15 {'Kata' if n_val == 1 else 'Bigram'} - {s}")
            axes[idx].set_xlabel("Frekuensi")
        plt.suptitle(judul, fontsize=13, fontweight="bold")
        save_fig(fname)

    # 6 & 7. Tren temporal volume, rating, dan proporsi sentimen bulanan
    df["tanggal_ulasan"] = pd.to_datetime(df["tanggal_ulasan"], errors="coerce")
    df["bulan"] = df["tanggal_ulasan"].dt.to_period("M")

    vol_bulan = df.groupby("bulan").size()
    rating_bulan = df.groupby("bulan")["rating"].mean()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].bar(vol_bulan.index.astype(str), vol_bulan.values, color="#1976d2", edgecolor="white", alpha=0.85)
    axes[0].set_ylabel("Jumlah Ulasan")
    axes[0].set_title("Volume Ulasan per Bulan")
    axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    axes[1].plot(rating_bulan.index.astype(str), rating_bulan.values,
                 color="#d32f2f", marker="o", linewidth=2, markersize=4)
    axes[1].set_ylabel("Rata-rata Rating")
    axes[1].set_title("Rata-rata Rating per Bulan")
    axes[1].set_ylim(1, 5)
    axes[1].axhline(y=3, color="gray", linestyle="--", alpha=0.5)
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=7)
    save_fig("06_tren_temporal.png")

    sentimen_bulan = df.groupby(["bulan", "sentimen"]).size().unstack(fill_value=0)
    sentimen_pct = sentimen_bulan.div(sentimen_bulan.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(14, 6))
    sentimen_pct.reindex(columns=SENTIMENT_ORDER).plot(
        kind="area", stacked=True, ax=ax, color=["#388e3c", "#fbc02d", "#d32f2f"], alpha=0.8
    )
    ax.set_ylabel("Proporsi (%)")
    ax.set_title("Tren Proporsi Sentimen per Bulan")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    save_fig("07_tren_sentimen_bulan.png")

    # 8. Balasan developer
    df["ada_balasan"] = df["balasan_developer"].notna().astype(int)
    balasan_per_rating = df.groupby("rating")["ada_balasan"].mean() * 100
    balasan_per_sent = df.groupby("sentimen")["ada_balasan"].mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar([str(r) for r in balasan_per_rating.index], balasan_per_rating.values,
                color=COLORS_RATING, edgecolor="white")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("% Dibalas")
    axes[0].set_title("Persentase Ulasan Dibalas per Rating")

    sent_vals = [balasan_per_sent.get(s, 0) for s in SENTIMENT_ORDER]
    axes[1].bar(SENTIMENT_ORDER, sent_vals, color=[COLORS_SENTIMEN[s] for s in SENTIMENT_ORDER], edgecolor="white")
    axes[1].set_ylabel("% Dibalas")
    axes[1].set_title("Persentase Ulasan Dibalas per Sentimen")
    save_fig("08_analisis_balasan_developer.png")

    # 9. Korelasi panjang ulasan vs rating
    rata_kata = df.groupby("rating")["jumlah_kata"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar([str(r) for r in rata_kata.index], rata_kata.values, color=COLORS_RATING, edgecolor="white")
    axes[0].set_xlabel("Rating")
    axes[0].set_ylabel("Rata-rata Jumlah Kata")
    axes[0].set_title("Rata-rata Panjang Ulasan per Rating")

    bp = axes[1].boxplot(
        [df[df["rating"] == r]["jumlah_kata"].values for r in range(1, 6)],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], COLORS_RATING):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_xticklabels(["1", "2", "3", "4", "5"])
    axes[1].set_xlabel("Rating")
    axes[1].set_ylabel("Jumlah Kata")
    axes[1].set_title("Boxplot Panjang Ulasan per Rating (tanpa outlier)")
    save_fig("09_korelasi_panjang_vs_rating.png")

    # 10. Kategorisasi topik keluhan
    df["topik"] = df["ulasan"].apply(categorize_topic)
    topik_counter = Counter(t for t_list in df["topik"] for t in t_list)
    topik_negatif = Counter(
        t for t_list in df[df["sentimen"] == "Negatif"]["topik"] for t in t_list
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    t_items = topik_counter.most_common()
    axes[0].barh([t for t, _ in t_items][::-1], [c for _, c in t_items][::-1], color="#1976d2", edgecolor="white")
    axes[0].set_xlabel("Jumlah Ulasan")
    axes[0].set_title("Distribusi Topik (Semua Ulasan)")

    tn_items = topik_negatif.most_common()
    axes[1].barh([t for t, _ in tn_items][::-1], [c for _, c in tn_items][::-1], color="#d32f2f", edgecolor="white")
    axes[1].set_xlabel("Jumlah Ulasan")
    axes[1].set_title("Distribusi Topik (Ulasan Negatif)")
    save_fig("10_kategorisasi_topik.png")

    # 11. Waktu respons developer
    df["tanggal_balasan"] = pd.to_datetime(df["tanggal_balasan"], errors="coerce")
    df_balasan = df[df["balasan_developer"].notna() & df["tanggal_balasan"].notna()].copy()
    df_balasan["respons_jam"] = (df_balasan["tanggal_balasan"] - df_balasan["tanggal_ulasan"]).dt.total_seconds() / 3600
    df_balasan = df_balasan[(df_balasan["respons_jam"] > 0) & (df_balasan["respons_jam"] < 720)]

    respons_per_rating = df_balasan.groupby("rating")["respons_jam"].median()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df_balasan["respons_jam"], bins=50, color="#1976d2", edgecolor="white", alpha=0.9)
    axes[0].axvline(df_balasan["respons_jam"].median(), color="red", linestyle="--",
                    label=f"Median: {df_balasan['respons_jam'].median():.1f} jam")
    axes[0].set_xlabel("Waktu Respons (jam)")
    axes[0].set_ylabel("Frekuensi")
    axes[0].set_title("Distribusi Waktu Respons Developer")
    axes[0].legend()

    axes[1].bar([str(r) for r in respons_per_rating.index], respons_per_rating.values,
                color=COLORS_RATING, edgecolor="white")
    axes[1].set_xlabel("Rating")
    axes[1].set_ylabel("Median Waktu Respons (jam)")
    axes[1].set_title("Median Waktu Respons per Rating")
    save_fig("11_waktu_respons_developer.png")

    # 12. Distribusi hari dan jam ulasan
    hari_en = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    hari_id = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    dist_hari = df["tanggal_ulasan"].dt.day_name().value_counts().reindex(hari_en, fill_value=0)
    dist_jam = df["tanggal_ulasan"].dt.hour.value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(hari_id, dist_hari.values, color="#1976d2", edgecolor="white")
    axes[0].set_xlabel("Hari")
    axes[0].set_ylabel("Jumlah Ulasan")
    axes[0].set_title("Distribusi Ulasan per Hari")
    axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    axes[1].bar([f"{int(h):02d}:00" for h in dist_jam.index], dist_jam.values, color="#f57c00", edgecolor="white")
    axes[1].set_xlabel("Jam")
    axes[1].set_ylabel("Jumlah Ulasan")
    axes[1].set_title("Distribusi Ulasan per Jam")
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=7)
    save_fig("12_distribusi_hari_jam.png")

    # 13. Rating per versi aplikasi (Top 10)
    df["bahasa"] = df["ulasan"].apply(detect_language)
    top_versi = df["versi_aplikasi"].value_counts().head(10).index.tolist()
    versi_stats = (
        df[df["versi_aplikasi"].isin(top_versi)]
        .groupby("versi_aplikasi")
        .agg(
            jumlah_ulasan=("rating", "count"),
            rata_rating=("rating", "mean"),
            pct_negatif=("sentimen", lambda x: (x == "Negatif").sum() / len(x) * 100),
        )
        .sort_index()
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    x_labels = [f"v{v}" for v in versi_stats.index]
    axes[0].bar(x_labels, versi_stats["rata_rating"], color="#1976d2", edgecolor="white")
    axes[0].axhline(y=df["rating"].mean(), color="red", linestyle="--", alpha=0.6,
                    label=f"Mean keseluruhan: {df['rating'].mean():.2f}")
    axes[0].set_ylabel("Rata-rata Rating")
    axes[0].set_title("Rata-rata Rating per Versi Aplikasi (Top 10)")
    axes[0].set_ylim(1, 5)
    axes[0].legend()

    axes[1].bar(x_labels, versi_stats["pct_negatif"], color="#d32f2f", edgecolor="white")
    axes[1].set_ylabel("% Ulasan Negatif")
    axes[1].set_title("Persentase Ulasan Negatif per Versi Aplikasi")
    for ax in axes:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save_fig("13_rating_per_versi.png")

    # 14. Trigram per sentimen
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    for idx, s in enumerate(SENTIMENT_ORDER):
        top15 = get_ngrams(df[df["sentimen"] == s]["tokens"], 3).most_common(15)
        axes[idx].barh([w for w, _ in top15][::-1], [c for _, c in top15][::-1],
                       color=COLORS_SENTIMEN[s], edgecolor="white")
        axes[idx].set_title(f"Top 15 Trigram - {s}")
        axes[idx].set_xlabel("Frekuensi")
    plt.suptitle("Trigram Paling Sering Muncul per Sentimen", fontsize=13, fontweight="bold")
    save_fig("14_top_trigram_per_sentimen.png")

    # 15. Deteksi sinyal churn, penyebutan kompetitor, dan permintaan fitur
    df["churn_keywords"] = df["ulasan"].apply(detect_churn)
    df["is_churn_risk"] = df["churn_keywords"].apply(bool)
    df["competitor_mentions"] = df["ulasan"].apply(detect_competitors)
    df["is_feature_request"] = df["ulasan"].apply(detect_feature_request)

    comp_counter = Counter(c for c_list in df["competitor_mentions"] for c in c_list)
    if comp_counter:
        fig, ax = plt.subplots(figsize=(10, 5))
        comp_items = comp_counter.most_common()
        ax.barh([c for c, _ in comp_items][::-1], [n for _, n in comp_items][::-1],
                color="#7b1fa2", edgecolor="white")
        ax.set_xlabel("Jumlah Sebutan")
        ax.set_title("Kompetitor yang Disebut dalam Ulasan BRImo")
        save_fig("15_competitor_mention.png")

    # 16. Pain point severity matrix
    topik_severity = {}
    for _, row in df.iterrows():
        for t in row["topik"]:
            if t == "Lainnya":
                continue
            entry = topik_severity.setdefault(t, {"count": 0, "total_rating": 0, "negatif": 0})
            entry["count"] += 1
            entry["total_rating"] += row["rating"]
            if row["sentimen"] == "Negatif":
                entry["negatif"] += 1

    severity_df = pd.DataFrame([
        {
            "Topik": topik,
            "Frekuensi": st["count"],
            "Rata-rata Rating": round(st["total_rating"] / st["count"], 2),
            "Persen Negatif": round(st["negatif"] / st["count"] * 100, 1),
        }
        for topik, st in topik_severity.items()
    ]).sort_values("Persen Negatif", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter = ax.scatter(
        severity_df["Frekuensi"],
        severity_df["Persen Negatif"],
        s=severity_df["Frekuensi"] / severity_df["Frekuensi"].max() * 500 + 50,
        c=severity_df["Rata-rata Rating"],
        cmap="RdYlGn",
        vmin=1, vmax=5,
        edgecolors="black",
        alpha=0.8,
    )
    for _, row in severity_df.iterrows():
        ax.annotate(row["Topik"], (row["Frekuensi"], row["Persen Negatif"]),
                    fontsize=7, ha="center", va="bottom", xytext=(0, 8), textcoords="offset points")
    ax.set_xlabel("Frekuensi Ulasan")
    ax.set_ylabel("Persentase Ulasan Negatif (%)")
    ax.set_title("Pain Point Severity Matrix\n(Ukuran: frekuensi, Warna: rata-rata rating)")
    plt.colorbar(scatter, ax=ax, label="Rata-rata Rating")
    save_fig("16_pain_point_severity.png")

    # 17. Pergeseran sentimen per versi aplikasi (min 50 ulasan)
    df_with_versi = df[df["versi_aplikasi"].notna()]
    versi_counts = df_with_versi["versi_aplikasi"].value_counts()
    versi_major = versi_counts[versi_counts >= 50].index.tolist()
    if versi_major:
        versi_sent = (
            df_with_versi[df_with_versi["versi_aplikasi"].isin(versi_major)]
            .groupby(["versi_aplikasi", "sentimen"])
            .size()
            .unstack(fill_value=0)
        )
        versi_pct = versi_sent.div(versi_sent.sum(axis=1), axis=0) * 100
        try:
            versi_pct = versi_pct.sort_index(
                key=lambda x: x.map(lambda v: tuple(int(p) for p in str(v).split(".")))
            )
        except (ValueError, TypeError):
            versi_pct = versi_pct.sort_index()

        fig, ax = plt.subplots(figsize=(14, 6))
        versi_pct.reindex(columns=SENTIMENT_ORDER).plot(
            kind="bar", stacked=True, ax=ax, color=["#388e3c", "#fbc02d", "#d32f2f"], alpha=0.85
        )
        ax.set_ylabel("Proporsi (%)")
        ax.set_xlabel("Versi Aplikasi")
        ax.set_title("Pergeseran Sentimen per Versi Aplikasi")
        ax.set_ylim(0, 100)
        ax.legend(loc="upper right")
        plt.xticks(rotation=45, ha="right")
        save_fig("17_sentiment_shift_versi.png")

    # 18. Distribusi repeat reviewers (anonim, tanpa mencetak nama pengguna)
    repeat_count = 0
    if "nama_pengguna" in df.columns:
        user_counts = df.groupby("nama_pengguna")["review_id"].count()
        repeat_users = user_counts[user_counts > 1]
        repeat_count = len(repeat_users)
        if repeat_count > 0:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.hist(repeat_users.clip(upper=10), bins=range(2, 12),
                    color="#1976d2", edgecolor="white", alpha=0.9, align="left")
            ax.set_xlabel("Jumlah Ulasan per Pengguna")
            ax.set_ylabel("Jumlah Pengguna")
            ax.set_title("Distribusi Repeat Reviewers (pengguna dengan > 1 ulasan)")
            ax.set_xticks(range(2, 11))
            ax.set_xticklabels([str(x) if x < 10 else "10+" for x in range(2, 11)])
            save_fig("18_repeat_complainers.png")

    # 19. Word cloud per sentimen
    try:
        from wordcloud import WordCloud

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        cmaps = {"Positif": "RdYlGn", "Netral": "YlOrBr", "Negatif": "Reds"}
        for idx, s in enumerate(SENTIMENT_ORDER):
            text_all = " ".join(df[df["sentimen"] == s]["tokens"].apply(" ".join))
            if text_all.strip():
                wc = WordCloud(
                    width=800, height=400, background_color="white",
                    colormap=cmaps[s], max_words=100, max_font_size=80, random_state=42,
                ).generate(text_all)
                axes[idx].imshow(wc, interpolation="bilinear")
            axes[idx].set_title(f"Word Cloud - {s}", fontsize=13, fontweight="bold")
            axes[idx].axis("off")
        plt.suptitle("Word Cloud per Sentimen", fontsize=15, fontweight="bold")
        save_fig("19_word_cloud.png")
    except ImportError:
        print("  [skip] Library wordcloud belum terpasang (pip install wordcloud).")

    # 20. Correlation heatmap variabel numerik
    df["panjang_ulasan"] = df["jumlah_kata"]
    df["ada_pertanyaan"] = df["is_pertanyaan"].astype(int)
    numeric_cols = ["rating", "jumlah_likes", "panjang_ulasan", "ada_balasan", "ada_pertanyaan"]
    corr_matrix = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(numeric_cols)))
    ax.set_yticks(range(len(numeric_cols)))
    ax.set_xticklabels(numeric_cols, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(numeric_cols, fontsize=9)
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            val = corr_matrix.values[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color="white" if abs(val) > 0.5 else "black", fontsize=9)
    ax.set_title("Correlation Heatmap - Variabel Numerik")
    plt.colorbar(im, ax=ax, label="Korelasi")
    save_fig("20_correlation_heatmap.png")

    # Ringkasan akhir
    print("\nRingkasan EDA:")
    print(f"  Total data             : {len(df):,} (duplikat dihapus: {duplikat:,})")
    print(f"  Rentang waktu          : {df['tanggal_ulasan'].min()} s.d. {df['tanggal_ulasan'].max()}")
    print(f"  Rata-rata rating       : {df['rating'].mean():.2f}")
    print(f"  Positif / Netral / Neg : {dist_sentimen.get('Positif', 0):,} / "
          f"{dist_sentimen.get('Netral', 0):,} / {dist_sentimen.get('Negatif', 0):,}")
    print(f"  Dibalas developer      : {df['ada_balasan'].mean() * 100:.1f}% "
          f"(median respons: {df_balasan['respons_jam'].median():.1f} jam)")
    print(f"  Sinyal churn           : {int(df['is_churn_risk'].sum()):,}")
    print(f"  Permintaan fitur       : {int(df['is_feature_request'].sum()):,}")
    print(f"  Repeat reviewers       : {repeat_count:,}")
    print(f"  Output grafik          : {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
