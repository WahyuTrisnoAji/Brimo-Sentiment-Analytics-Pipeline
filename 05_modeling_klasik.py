"""
05_modeling_klasik.py
Training dan evaluasi 6 algoritma baseline klasifikasi sentimen (TF-IDF)
pada dua skenario dataset (Skenario A dan Skenario B).

Algoritma yang diuji:
    1. Logistic Regression
    2. Linear SVM (LinearSVC terkalibrasi)
    3. Multinomial Naive Bayes
    4. SGD Classifier (hinge loss)
    5. Ridge Classifier
    6. Random Forest

Input:
    data/brimo_tfidf_skenario_a.pkl
    data/brimo_tfidf_skenario_b.pkl
Output:
    data/hasil_modeling_klasik.csv
    data/model_terbaik_klasik.pkl
    output_model/ (4 grafik evaluasi)
"""

import os
import pickle
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

OUTPUT_DIR = "output_model"
DATA_DIR = "data"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

COLORS = {
    "primary": "#4FC3F7",
    "accent": "#FF7043",
    "bg": "#1a1a2e",
    "card": "#16213e",
    "text": "#E0E0E0",
}


def load_tfidf(path, label):
    with open(path, "rb") as f:
        data = pickle.load(f)
    X = data["matrix"]
    y = data["labels"]
    print(f"  [{label}] X={X.shape} | Positif={int(y.sum()):,}, Negatif={int((y == 0).sum()):,}")
    return X, y, data.get("vectorizer"), data.get("feature_names")


def split_data(X, y, label):
    """Stratified split 70% train / 15% val / 15% test."""
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    val_ratio = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_ratio, random_state=RANDOM_STATE, stratify=y_tmp
    )
    print(f"  [{label}] Train={X_train.shape[0]:,} | Val={X_val.shape[0]:,} | Test={X_test.shape[0]:,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, C=1.0, solver="lbfgs", random_state=RANDOM_STATE
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", max_iter=2000, C=1.0, random_state=RANDOM_STATE)
        ),
        "Naive Bayes": MultinomialNB(alpha=1.0),
        "SGD (SVM)": SGDClassifier(
            loss="hinge", class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Ridge Classifier": RidgeClassifier(class_weight="balanced", alpha=1.0),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced", n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(model, X_train, X_val, y_train, y_val, name, skenario):
    """Latih satu model pada train set dan hitung seluruh metrik pada validation set."""
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start

    y_pred = model.predict(X_val)

    auc = np.nan
    try:
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, y_score)
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_val)
            auc = roc_auc_score(y_val, y_score)
    except Exception:
        auc = np.nan

    return {
        "Skenario": skenario,
        "Model": name,
        "Accuracy": round(float((y_pred == y_val).mean()), 4),
        "F1-Macro": round(float(f1_score(y_val, y_pred, average="macro")), 4),
        "F1-Positif": round(float(f1_score(y_val, y_pred, pos_label=1)), 4),
        "F1-Negatif": round(float(f1_score(y_val, y_pred, pos_label=0)), 4),
        "Prec-Negatif": round(float(precision_score(y_val, y_pred, pos_label=0, zero_division=0)), 4),
        "Rec-Negatif": round(float(recall_score(y_val, y_pred, pos_label=0, zero_division=0)), 4),
        "Prec-Positif": round(float(precision_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "Rec-Positif": round(float(recall_score(y_val, y_pred, pos_label=1, zero_division=0)), 4),
        "AUC-ROC": round(float(auc), 4) if not np.isnan(auc) else np.nan,
        "Waktu (s)": round(elapsed, 2),
        "_model_obj": model,
    }


def plot_visualizations(df_res, all_results, best_row, y_te_final, y_test_pred, feat_a, feat_b):
    plt.style.use("dark_background")

    # 1. Confusion matrix model terbaik (test set)
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=COLORS["bg"])
    ax.set_facecolor(COLORS["card"])
    cm = confusion_matrix(y_te_final, y_test_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Positif"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(
        f"Confusion Matrix - {best_row['Model']}\nSkenario {best_row['Skenario']} | Test Set",
        color=COLORS["text"], fontsize=12, pad=15,
    )
    ax.tick_params(colors=COLORS["text"])
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_confusion_matrix_terbaik.png"),
                dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()

    # 2. Perbandingan F1-Macro & F1-Negatif seluruh model
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=COLORS["bg"])
    fig.suptitle("Perbandingan F1-Macro & F1-Negatif - Model Klasik NLP",
                 color=COLORS["text"], fontsize=14, fontweight="bold", y=1.01)

    for ax, sk_key, sk_title in [
        (axes[0], "A - Semua Ulasan", "Skenario A\n(Semua 48.061 Ulasan)"),
        (axes[1], "B - Min 2 Kata", "Skenario B\n(30.314 Ulasan >= 2 Kata)"),
    ]:
        ax.set_facecolor(COLORS["card"])
        sub = df_res[df_res["Skenario"] == sk_key].sort_values("F1-Macro", ascending=True)
        models_name = sub["Model"].tolist()
        x = np.arange(len(models_name))
        width = 0.38

        bars1 = ax.barh(x - width / 2, sub["F1-Macro"].tolist(), width,
                        label="F1-Macro", color=COLORS["primary"], alpha=0.85)
        bars2 = ax.barh(x + width / 2, sub["F1-Negatif"].tolist(), width,
                        label="F1-Negatif", color=COLORS["accent"], alpha=0.85)

        for bar in list(bars1) + list(bars2):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.3f}", va="center", ha="left", color=COLORS["text"], fontsize=8)

        ax.set_yticks(x)
        ax.set_yticklabels(models_name, color=COLORS["text"], fontsize=9)
        ax.set_xlabel("Score", color=COLORS["text"])
        ax.set_title(sk_title, color=COLORS["text"], fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1.1)
        ax.tick_params(colors=COLORS["text"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ax.spines.values():
            spine.set_color("#444")
        ax.legend(facecolor=COLORS["card"], labelcolor=COLORS["text"], fontsize=9)
        ax.axvline(0.8, color="#555", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_perbandingan_f1_semua_model.png"),
                dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()

    # 3. Heatmap perbandingan Skenario A vs B
    pivot_macro = df_res.pivot(index="Model", columns="Skenario", values="F1-Macro")
    pivot_neg = df_res.pivot(index="Model", columns="Skenario", values="F1-Negatif")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=COLORS["bg"])
    fig.suptitle("Heatmap Performa - Skenario A vs B", color=COLORS["text"], fontsize=14, fontweight="bold")

    for ax, pivot, title in [(axes[0], pivot_macro, "F1-Macro"), (axes[1], pivot_neg, "F1-Negatif")]:
        ax.set_facecolor(COLORS["card"])
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlOrRd",
                    ax=ax, cbar_kws={"shrink": 0.8}, linewidths=0.5, linecolor="#333")
        ax.set_title(title, color=COLORS["text"], fontsize=11, fontweight="bold")
        ax.set_xlabel("Skenario", color=COLORS["text"])
        ax.set_ylabel("Model", color=COLORS["text"])
        ax.tick_params(colors=COLORS["text"])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_heatmap_skenario_model.png"),
                dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()

    # 4. Feature importance (koefisien Logistic Regression)
    lr_result = next(
        (r for r in all_results if r["Model"] == "Logistic Regression" and best_row["Skenario"] in r["Skenario"]),
        None,
    )
    if lr_result is None:
        lr_result = next(
            (r for r in all_results if r["Model"] == "Logistic Regression" and "B" in r["Skenario"]),
            None,
        )

    if lr_result is not None:
        coefs = lr_result["_model_obj"].coef_[0]
        feat_names = feat_b if "B" in lr_result["Skenario"] else feat_a
        top_n = 20
        top_pos_idx = coefs.argsort()[-top_n:][::-1]
        top_neg_idx = coefs.argsort()[:top_n]

        fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=COLORS["bg"])
        fig.suptitle(
            f"Top {top_n} Fitur - Logistic Regression\n(Skenario {lr_result['Skenario']})",
            color=COLORS["text"], fontsize=13, fontweight="bold",
        )
        for ax, idx, color, title in [
            (axes[0], top_pos_idx, COLORS["primary"], f"Top {top_n} -> Prediksi POSITIF"),
            (axes[1], top_neg_idx, COLORS["accent"], f"Top {top_n} -> Prediksi NEGATIF"),
        ]:
            ax.set_facecolor(COLORS["card"])
            ax.barh(range(top_n), np.abs(coefs[idx])[::-1], color=color, alpha=0.85)
            ax.set_yticks(range(top_n))
            ax.set_yticklabels([feat_names[i] for i in idx][::-1], color=COLORS["text"], fontsize=8)
            ax.set_title(title, color=COLORS["text"], fontsize=10, fontweight="bold")
            ax.set_xlabel("|Koefisien|", color=COLORS["text"])
            ax.tick_params(colors=COLORS["text"])
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "04_feature_importance_lr.png"),
                    dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
        plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("[1/5] Memuat matriks TF-IDF kedua skenario...")
    X_a, y_a, vec_a, feat_a = load_tfidf(os.path.join(DATA_DIR, "brimo_tfidf_skenario_a.pkl"), "Skenario A")
    X_b, y_b, vec_b, feat_b = load_tfidf(os.path.join(DATA_DIR, "brimo_tfidf_skenario_b.pkl"), "Skenario B")

    print("\n[2/5] Stratified Train/Val/Test Split (70/15/15)...")
    X_a_tr, X_a_val, X_a_te, y_a_tr, y_a_val, y_a_te = split_data(X_a, y_a, "Skenario A")
    X_b_tr, X_b_val, X_b_te, y_b_tr, y_b_val, y_b_te = split_data(X_b, y_b, "Skenario B")

    print("\n[3/5] Melatih dan mengevaluasi 6 model pada kedua skenario...")
    all_results = []
    scenarios = [
        ("A - Semua Ulasan", X_a_tr, X_a_val, y_a_tr, y_a_val),
        ("B - Min 2 Kata", X_b_tr, X_b_val, y_b_tr, y_b_val),
    ]
    for sk_label, X_tr, X_vl, y_tr, y_vl in scenarios:
        print(f"\n  Skenario {sk_label}:")
        for name, model in get_models().items():
            res = evaluate_model(model, X_tr, X_vl, y_tr, y_vl, name, sk_label)
            all_results.append(res)
            auc_str = f"{res['AUC-ROC']:.4f}" if pd.notna(res["AUC-ROC"]) else "-"
            print(
                f"    {name:<20} | F1-Macro={res['F1-Macro']:.4f} | "
                f"F1-Neg={res['F1-Negatif']:.4f} | AUC={auc_str} | {res['Waktu (s)']}s"
            )

    df_res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in all_results])
    df_res_sorted = df_res.sort_values("F1-Macro", ascending=False)

    csv_out = os.path.join(DATA_DIR, "hasil_modeling_klasik.csv")
    df_res_sorted.drop(columns=["Waktu (s)"], errors="ignore").to_csv(
        csv_out, index=False, encoding="utf-8-sig"
    )
    print(f"\n  Rekapitulasi disimpan: {csv_out}")

    best_idx = df_res["F1-Macro"].idxmax()
    best_row = df_res.loc[best_idx]
    best_model = all_results[best_idx]["_model_obj"]

    print("\n[4/5] Evaluasi final model terbaik pada unseen test set...")
    X_te_final, y_te_final = (X_a_te, y_a_te) if "A" in best_row["Skenario"] else (X_b_te, y_b_te)
    y_test_pred = best_model.predict(X_te_final)
    f1_test = float(f1_score(y_te_final, y_test_pred, average="macro"))
    f1_neg_test = float(f1_score(y_te_final, y_test_pred, pos_label=0))

    print(f"  Model terbaik : {best_row['Model']} (Skenario {best_row['Skenario']})")
    print(f"  Val  F1-Macro : {best_row['F1-Macro']:.4f} | Val  F1-Negatif: {best_row['F1-Negatif']:.4f}")
    print(f"  Test F1-Macro : {f1_test:.4f} | Test F1-Negatif: {f1_neg_test:.4f}\n")
    print(classification_report(y_te_final, y_test_pred, target_names=["Negatif (0)", "Positif (1)"]))

    print("[5/5] Menyimpan visualisasi dan bundle model terbaik...")
    plot_visualizations(df_res, all_results, best_row, y_te_final, y_test_pred, feat_a, feat_b)

    pkl_out = os.path.join(DATA_DIR, "model_terbaik_klasik.pkl")
    with open(pkl_out, "wb") as f:
        pickle.dump(
            {
                "model": best_model,
                "model_name": best_row["Model"],
                "skenario": best_row["Skenario"],
                "vectorizer": vec_b if "B" in best_row["Skenario"] else vec_a,
                "feature_names": feat_b if "B" in best_row["Skenario"] else feat_a,
                "val_f1_macro": best_row["F1-Macro"],
                "val_f1_negatif": best_row["F1-Negatif"],
                "test_f1_macro": round(f1_test, 4),
                "test_f1_negatif": round(f1_neg_test, 4),
                "label_map": {0: "Negatif", 1: "Positif"},
            },
            f,
        )
    print(f"  Model disimpan : {pkl_out} ({os.path.getsize(pkl_out) / (1024 * 1024):.2f} MB)")
    print(f"  Grafik         : {OUTPUT_DIR}/ (4 file PNG)")


if __name__ == "__main__":
    main()
