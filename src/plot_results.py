
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import METRICS_DIR, FIGURES_DIR
from src.train import MODELS


K_VALUES = [5, 10, 20, 50]

MODEL_LABELS = {
    "baseline": "Baseline",
    "recent_popularity": "Recent Popularity",
    "user_knn": "User-KNN",
    "item_knn": "Item-KNN",
    "matrix_factorization": "Matrix Factorization",
    "content_based": "Content-Based",
    "hybrid": "Hybrid",
}


# ==========================================
# 1. CHARGEMENT DES RESULTATS
# ==========================================

def load_results(split):

    path = (
        METRICS_DIR /
        f"model_comparison_{split}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("Aucun resultat disponible")

    df["label"] = df["model"].map(
        MODEL_LABELS
    ).fillna(df["model"])

    return df


# ==========================================
# 2. SAUVEGARDE DES GRAPHIQUES
# ==========================================

def save_figure(fig, name, split):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = FIGURES_DIR / f"{split}_{name}.png"

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Graphique :", path)


# ==========================================
# 3. METRIQUES DE CLASSEMENT SELON K
# ==========================================

def plot_ranking(df, metric, split):

    fig, ax = plt.subplots(figsize=(11, 6))

    for _, row in df.iterrows():

        values = [
            row[f"{metric}@{k}"]
            for k in K_VALUES
        ]

        ax.plot(
            K_VALUES,
            values,
            marker="o",
            linewidth=2,
            label=row["label"],
        )

    ax.set_title(
        f"Comparaison {metric}@K - {split.upper()}"
    )

    ax.set_xlabel("Nombre de recommandations K")
    ax.set_ylabel(metric)
    ax.set_xticks(K_VALUES)
    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.25)
    ax.legend()

    save_figure(
        fig,
        metric.lower(),
        split,
    )


# ==========================================
# 4. GRAPHIQUES EN BARRES
# ==========================================

def plot_bar(df, metric, ylabel, filename, split):

    valid = df.dropna(subset=[metric]).copy()

    if valid.empty:
        print("Metrique indisponible :", metric)
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        valid["label"],
        valid[metric],
    )

    ax.bar_label(
        bars,
        fmt="%.5f",
        padding=4,
        fontsize=9,
    )

    ax.set_title(
        f"{ylabel} - {split.upper()}"
    )

    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.set_ylim(bottom=0)
    ax.margins(y=0.15)
    ax.grid(axis="y", alpha=0.25)

    missing = len(df) - len(valid)

    if missing:

        ax.text(
            0.98,
            0.98,
            f"{missing} modele(s) sans valeur",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )

    save_figure(fig, filename, split)


# ==========================================
# 5. COMPARAISON DES METRIQUES TOP 10
# ==========================================

def plot_top10(df, split):

    metrics = [
        "PRECISION@10",
        "RECALL@10",
        "NDCG@10",
        "F1@10",
    ]

    x = np.arange(len(metrics))

    width = 0.8 / len(df)

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, (_, row) in enumerate(df.iterrows()):

        offset = (
            i - (len(df) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            [row[m] for m in metrics],
            width,
            label=row["label"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)

    ax.set_title(
        f"Performances Top 10 - {split.upper()}"
    )

    ax.set_ylabel("Score")
    ax.set_ylim(bottom=0)

    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    save_figure(fig, "top10_comparison", split)


# ==========================================
# 6. PROGRAMME PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    args = parser.parse_args()

    plt.style.use("ggplot")

    df = load_results(args.split)

    print("\n===== GENERATION DES GRAPHIQUES =====")

    print("Modeles disponibles :", len(df))

    if len(df) < len(MODELS):
        print("Attention : comparaison partielle")

    # Metriques de recommandation

    for metric in [
        "PRECISION",
        "RECALL",
        "NDCG",
        "F1",
        "Coverage",
    ]:

        plot_ranking(df, metric, args.split)

    # Comparaison Top 10

    plot_top10(df, args.split)

    # Erreurs de prediction

    plot_bar(
        df,
        "MAE",
        "Mean Absolute Error",
        "mae",
        args.split,
    )

    plot_bar(
        df,
        "RMSE",
        "Root Mean Squared Error",
        "rmse",
        args.split,
    )

    # Temps d'entrainement

    plot_bar(
        df,
        "training_time_seconds",
        "Temps entrainement (secondes)",
        "training_time",
        args.split,
    )

    # Temps d'inference

    plot_bar(
        df,
        "inference_time_ms_per_user",
        "Temps inference par utilisateur (ms)",
        "inference_time",
        args.split,
    )

    print("\nGENERATION TERMINEE")


if __name__ == "__main__":
    main()
