"""
03_preprocessing_brimo.py
Pipeline preprocessing teks ulasan BRImo untuk klasifikasi sentimen biner.

Tahapan:
    1. Load data, deduplikasi, dan filter ulasan kosong
    2. Konversi rating ke label biner (hapus rating 3 / Netral)
    3. Case folding dan pembersihan noise (URL, mention, emoji, tanda baca)
    4. Normalisasi slang dan singkatan domain perbankan (101 entri)
    5. Tokenisasi dan penghapusan stopword (165 kata)
    6. Stemming PySastrawi dengan daftar kata terlindungi (26 kata)
    7. Kategorisasi topik keluhan (10 domain fitur)
    8. Ekstraksi fitur TF-IDF (5.000 fitur unigram + bigram)
    9. Ekspor CSV terolah dan artefak TF-IDF

Output:
    data/brimo_preprocessed.csv
    data/brimo_tfidf_matrix.pkl
    data/kamus_normalisasi.pkl
"""

from collections import Counter
import glob
import os
import pickle
import re
import time

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_INPUT = os.path.join("data", "brimo_ulasan_raw_240626.csv")
OUTPUT_DIR = "data"
BATCH_STEM = 5000

URL_PATTERN = re.compile(r"http\S+|www\.\S+")
MENTION_TAG_PATTERN = re.compile(r"@\w+|#\w+")
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "]+",
    flags=re.UNICODE,
)
PUNCT_PATTERN = re.compile(r"[^\w\s\d]")
SPACE_PATTERN = re.compile(r"\s+")

KAMUS_NORMALISASI = {
    # Negasi
    "gak": "tidak", "ga": "tidak", "gk": "tidak",
    "tdk": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "kagak": "tidak", "kaga": "tidak", "gx": "tidak", "ndak": "tidak",
    # Sudah / belum
    "udah": "sudah", "udh": "sudah", "sdh": "sudah", "uda": "sudah",
    "blm": "belum", "blom": "belum", "belom": "belum",
    # Kata penghubung dan keterangan
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "dng": "dengan",
    "utk": "untuk", "tuk": "untuk",
    "dr": "dari", "pd": "pada", "dlm": "dalam", "krn": "karena",
    "krna": "karena", "soalnya": "karena", "karna": "karena",
    "tp": "tapi", "tpi": "tapi", "cuma": "hanya", "cman": "hanya",
    "cmn": "hanya", "doang": "saja", "doank": "saja", "aja": "saja",
    "aj": "saja",
    # Kata kerja dan penegas
    "bs": "bisa", "bsa": "bisa", "msh": "masih", "msih": "masih",
    "lg": "lagi", "jg": "juga", "jga": "juga", "jd": "jadi",
    "jdi": "jadi", "hrs": "harus", "hrus": "harus",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget",
    "bkn": "bukan", "bukn": "bukan",
    "cb": "coba", "cba": "coba", "tlg": "tolong", "tlng": "tolong",
    "pengen": "ingin", "pgn": "ingin", "pngen": "ingin",
    "tau": "tahu", "tw": "tahu",
    # Partikel percakapan (dihapus)
    "dong": "", "deh": "", "sih": "", "nih": "", "lah": "",
    "loh": "", "lho": "", "tuh": "",
    "wkwk": "", "wkwkwk": "", "haha": "", "hehe": "",
    # Singkatan domain perbankan
    "tf": "transfer", "trx": "transaksi", "rek": "rekening",
    "pwd": "password", "app": "aplikasi", "apps": "aplikasi",
    # Kualitas dan sentimen
    "bgs": "bagus", "jlk": "jelek",
    "mantab": "mantap", "mantul": "mantap",
    "prh": "parah",
    "lemot": "lambat", "lelet": "lambat", "lmot": "lambat",
    "ribet": "rumit", "ruwet": "rumit",
    # Waktu
    "slalu": "selalu", "sllu": "selalu",
    "kdg": "kadang", "kdng": "kadang",
    "skrg": "sekarang", "skrang": "sekarang",
    "kmrn": "kemarin", "kmarin": "kemarin",
}

STOPWORDS_ID = {
    "yang", "di", "dan", "ini", "itu", "dengan", "untuk", "dari",
    "ke", "pada", "ada", "juga", "sudah", "ya", "nya", "tapi",
    "jadi", "lagi", "akan", "atau", "oleh", "saat", "belum",
    "jika", "kalau", "saya", "kami", "kita", "mereka", "dia",
    "anda", "kamu", "aku", "ia", "tersebut",
    "bahwa", "karena", "seperti", "bisa", "hanya", "lebih",
    "sangat", "paling", "sekali", "sedang", "telah", "pernah",
    "antara", "setiap", "semua", "mau", "harus", "dapat",
    "banyak", "saja", "masih", "sama", "lain", "sendiri",
    "masing", "sebagai", "tentang", "ketika", "sebelum",
    "sesudah", "selama", "sampai", "hingga", "dalam",
    "secara", "apabila", "agar", "supaya", "serta", "maupun",
}

STOPWORDS_EN = {
    "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can",
    "a", "an", "and", "but", "or", "so", "if", "then",
    "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "as", "into", "about", "after", "before",
    "this", "that", "these", "those", "it", "its",
    "i", "me", "my", "we", "our", "you", "your", "he", "she",
    "they", "them", "their", "what", "which", "who", "how",
    "very", "just", "not", "no", "also", "more", "most",
    "than", "too", "only", "still", "already", "really",
}

STOPWORDS_DOMAIN = {
    "brimo", "bri", "aplikasi", "bank", "mobile", "banking",
    "pengguna", "nasabah", "akun", "hp", "handphone",
}

STOPWORDS_ALL = STOPWORDS_ID | STOPWORDS_EN | STOPWORDS_DOMAIN

# Kata emosional dan istilah teknis yang dipertahankan bentuk aslinya saat stemming
PROTECTED_WORDS = {
    "kecewa", "kapok", "menyesal", "parah", "mantap", "bagus",
    "jelek", "buruk", "lambat", "rumit", "gagal", "error",
    "crash", "blank", "freeze", "hang", "login", "logout",
    "transfer", "transaksi", "saldo", "mutasi", "qris",
    "verifikasi", "password", "rekening",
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


def resolve_input_file():
    """Gunakan file raw default jika ada, atau ambil file brimo_ulasan_raw_*.csv terbaru."""
    if os.path.exists(DEFAULT_INPUT):
        return DEFAULT_INPUT
    candidates = sorted(glob.glob(os.path.join(OUTPUT_DIR, "brimo_ulasan_raw_*.csv")))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(
        "File ulasan mentah tidak ditemukan di folder data/. Jalankan 01_scraping_brimo.py terlebih dahulu."
    )


def rating_to_label(rating):
    """Konversi rating bintang 1-5 menjadi kelas sentimen."""
    if rating >= 4:
        return "Positif"
    if rating <= 2:
        return "Negatif"
    return "Netral"


def clean_text(text):
    """Lowercase dan hapus URL, mention, hashtag, emoji, serta tanda baca."""
    text = str(text).lower()
    text = URL_PATTERN.sub("", text)
    text = MENTION_TAG_PATTERN.sub("", text)
    text = EMOJI_PATTERN.sub("", text)
    text = PUNCT_PATTERN.sub("", text)
    text = text.replace("_", "")
    return SPACE_PATTERN.sub(" ", text).strip()


def normalize_slang(text):
    """Ganti kata tidak baku/singkatan berdasarkan KAMUS_NORMALISASI."""
    normalized = []
    for word in text.split():
        replacement = KAMUS_NORMALISASI.get(word, word)
        if replacement:
            normalized.append(replacement)
    return " ".join(normalized)


def tokenize_and_remove_stopwords(text):
    """Tokenisasi berbasis spasi, hapus stopword dan token 1 karakter."""
    return [t for t in str(text).split() if t not in STOPWORDS_ALL and len(t) > 1]


def categorize_topic(text):
    """Klasifikasikan ulasan ke satu atau beberapa topik berdasarkan kata kunci."""
    text_lower = str(text).lower()
    topics = []
    for topik, keywords in TOPIK_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            topics.append(topik)
    return topics if topics else ["Lainnya"]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    input_path = resolve_input_file()

    print(f"[1/9] Memuat data: {input_path}")
    df = pd.read_csv(input_path)
    print(f"  Data awal: {len(df):,} baris, {len(df.columns)} kolom")

    duplikat = int(df.duplicated(subset="review_id").sum())
    if duplikat > 0:
        df = df.drop_duplicates(subset="review_id").reset_index(drop=True)
        print(f"  Duplikat dihapus: {duplikat:,} baris")

    mask_valid = df["ulasan"].notna() & (df["ulasan"].astype(str).str.strip().str.len() > 0)
    ulasan_kosong = int((~mask_valid).sum())
    df = df[mask_valid].reset_index(drop=True)
    print(f"  Ulasan kosong dihapus: {ulasan_kosong:,} baris | Tersisa: {len(df):,} baris")

    print("\n[2/9] Pelabelan sentimen biner (menghapus rating 3 / Netral)...")
    df["sentimen"] = df["rating"].apply(rating_to_label)
    jumlah_netral = int((df["sentimen"] == "Netral").sum())
    df = df[df["sentimen"] != "Netral"].reset_index(drop=True)
    df["label"] = df["sentimen"].map({"Positif": 1, "Negatif": 0})
    print(f"  Netral dihapus: {jumlah_netral:,} baris | Total biner: {len(df):,} baris")
    for label, count in df["sentimen"].value_counts().items():
        print(f"  - {label}: {count:,} ({count / len(df) * 100:.1f}%)")

    print("\n[3/9] Case folding dan pembersihan teks...")
    df["ulasan_asli"] = df["ulasan"].copy()
    df["ulasan_bersih"] = df["ulasan"].apply(clean_text)

    print(f"\n[4/9] Normalisasi slang ({len(KAMUS_NORMALISASI)} entri)...")
    df["ulasan_bersih"] = df["ulasan_bersih"].apply(normalize_slang)

    print(f"\n[5/9] Tokenisasi dan stopword removal ({len(STOPWORDS_ALL)} stopwords)...")
    df["tokens"] = df["ulasan_bersih"].apply(tokenize_and_remove_stopwords)
    print(f"  Rata-rata token per ulasan: {df['tokens'].apply(len).mean():.1f}")

    print(f"\n[6/9] Stemming PySastrawi ({len(PROTECTED_WORDS)} kata dilindungi)...")
    stemmer = StemmerFactory().create_stemmer()
    stem_cache = {}

    def stem_tokens(tokens):
        hasil = []
        for token in tokens:
            if token in PROTECTED_WORDS:
                hasil.append(token)
            elif token in stem_cache:
                hasil.append(stem_cache[token])
            else:
                stemmed = stemmer.stem(token)
                stem_cache[token] = stemmed
                hasil.append(stemmed)
        return hasil

    start_time = time.time()
    tokens_list = df["tokens"].tolist()
    stemmed_all = []
    total = len(tokens_list)

    for i in range(0, total, BATCH_STEM):
        end = min(i + BATCH_STEM, total)
        stemmed_all.extend(stem_tokens(tok) for tok in tokens_list[i:end])
        elapsed = time.time() - start_time
        print(f"  Progress: {end:,}/{total:,} ({end / total * 100:.1f}%) - {elapsed:.1f}s")

    df["tokens_stemmed"] = stemmed_all
    df["ulasan_final"] = df["tokens_stemmed"].apply(" ".join)
    print(f"  Cache kata unik: {len(stem_cache):,}")

    print("\n[7/9] Kategorisasi topik keluhan (10 domain)...")
    df["topik"] = df["ulasan_asli"].apply(categorize_topic)
    topik_counter = Counter(t for topik_list in df["topik"] for t in topik_list)
    for topik, count in topik_counter.most_common():
        print(f"  - {topik:25s}: {count:,} ({count / len(df) * 100:.1f}%)")

    print("\n[8/9] Ekstraksi fitur TF-IDF...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        min_df=5,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(df["ulasan_final"])
    sparsity = (1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])) * 100
    feature_names = tfidf.get_feature_names_out()
    print(f"  Dimensi TF-IDF: {tfidf_matrix.shape} | Sparsity: {sparsity:.2f}%")

    print("\n[9/9] Menyimpan output...")
    kolom_export = [
        "review_id", "ulasan_asli", "ulasan_bersih", "ulasan_final",
        "rating", "sentimen", "label", "topik",
        "tanggal_ulasan", "versi_aplikasi",
    ]
    df_export = df[kolom_export].copy()
    df_export["topik"] = df_export["topik"].apply("|".join)

    csv_path = os.path.join(OUTPUT_DIR, "brimo_preprocessed.csv")
    df_export.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  CSV   : {csv_path} ({os.path.getsize(csv_path) / (1024 * 1024):.2f} MB)")

    tfidf_data = {
        "matrix": tfidf_matrix,
        "vectorizer": tfidf,
        "labels": df["label"].values,
        "feature_names": feature_names.tolist(),
    }
    pkl_path = os.path.join(OUTPUT_DIR, "brimo_tfidf_matrix.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(tfidf_data, f)
    print(f"  PKL   : {pkl_path} ({os.path.getsize(pkl_path) / (1024 * 1024):.2f} MB)")

    kamus_path = os.path.join(OUTPUT_DIR, "kamus_normalisasi.pkl")
    with open(kamus_path, "wb") as f:
        pickle.dump(KAMUS_NORMALISASI, f)
    print(f"  KAMUS : {kamus_path}")
    print(f"\nSelesai. Total data siap modeling: {len(df):,} ulasan.")


if __name__ == "__main__":
    main()
