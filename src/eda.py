import json
import ast
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.config import (
    BIG_MATRIX_PATH,
    ITEM_CATEGORIES_PATH,
    CAPTION_CATEGORY_PATH,
    FIGURES_DIR,
    METRICS_DIR,
    create_directories,
)

CHUNK_SIZE = 500_000

COLUMNS = [
    "user_id",
    "video_id",
    "play_duration",
    "video_duration",
    "timestamp",
    "watch_ratio",
]


# 1. Analyse de Big Matrix
def analyze_interactions():

    total = 0
    valid_total = 0

    missing = Counter()
    anomalies = Counter()

    users = Counter()
    videos = Counter()

    ratio_parts = []
    pair_parts = []

    reader = pd.read_csv(
        BIG_MATRIX_PATH,
        usecols=COLUMNS,
        chunksize=CHUNK_SIZE,
    )

    for chunk in tqdm(reader, desc="Analyse Big Matrix"):

        total += len(chunk)

        # Conversion en valeurs numeriques
        chunk = chunk.apply(pd.to_numeric, errors="coerce")

        # Valeurs manquantes
        missing.update(chunk.isna().sum().to_dict())

        # Detection des anomalies
        invalid_duration = chunk["video_duration"] <= 0
        negative_play = chunk["play_duration"] < 0
        negative_ratio = chunk["watch_ratio"] < 0

        invalid_ids = (
            (chunk["user_id"] < 0)
            | (chunk["video_id"] < 0)
            | (chunk["user_id"] >= 2**32)
            | (chunk["video_id"] >= 2**32)
            | (chunk["user_id"] % 1 != 0)
            | (chunk["video_id"] % 1 != 0)
        )

        finite = np.isfinite(chunk.to_numpy()).all(axis=1)

        dates = pd.to_datetime(
            chunk["timestamp"],
            unit="s",
            utc=True,
            errors="coerce",
        )

        anomalies["invalid_duration"] += int(invalid_duration.sum())
        anomalies["negative_play"] += int(negative_play.sum())
        anomalies["negative_ratio"] += int(negative_ratio.sum())
        anomalies["invalid_ids"] += int(invalid_ids.sum())
        anomalies["invalid_timestamp"] += int(dates.isna().sum())
        anomalies["non_finite_rows"] += int((~finite).sum())

        # Interactions provisoirement considerees valides
        valid = chunk.loc[
            finite
            & ~invalid_duration
            & ~negative_play
            & ~negative_ratio
            & ~invalid_ids
            & dates.notna()
        ]

        valid_total += len(valid)

        # Nombre d'interactions par utilisateur et video
        users.update(
            valid["user_id"].astype("int64").value_counts().to_dict()
        )

        videos.update(
            valid["video_id"].astype("int64").value_counts().to_dict()
        )

        # Watch ratios
        ratio_parts.append(
            valid["watch_ratio"].to_numpy(dtype=np.float32)
        )

        # Encodage des couples utilisateur-video
        pairs = (
            valid["user_id"].to_numpy(dtype=np.uint64) << 32
        ) | valid["video_id"].to_numpy(dtype=np.uint64)

        pair_parts.append(np.unique(pairs))

    if valid_total == 0:
        raise ValueError("Aucune interaction valide.")

    ratios = np.concatenate(ratio_parts)

    unique_pairs = np.unique(
        np.concatenate(pair_parts)
    ).size

    matrix_size = len(users) * len(videos)

    density = unique_pairs / matrix_size

    stats = {
        "total_interactions": total,
        "valid_interactions": valid_total,
        "invalid_interactions": total - valid_total,
        "users": len(users),
        "videos": len(videos),
        "unique_pairs": int(unique_pairs),
        "repeated_pairs": int(valid_total - unique_pairs),
        "matrix_size": matrix_size,
        "density_pct": density * 100,
        "sparsity_pct": (1 - density) * 100,
        "missing_values": {
            k: int(v) for k, v in missing.items()
        },
        "anomalies": dict(anomalies),
        "watch_ratio": {
            "min": float(ratios.min()),
            "max": float(ratios.max()),
            "mean": float(ratios.mean()),
            "median": float(np.median(ratios)),
            "p95": float(np.quantile(ratios, 0.95)),
            "p99": float(np.quantile(ratios, 0.99)),
            "equal_zero": int((ratios == 0).sum()),
            "above_one": int((ratios > 1).sum()),
        },
    }

    return stats, ratios, users, videos


# 2. Analyse des categories numeriques
def analyze_categories(video_ids):

    df = pd.read_csv(ITEM_CATEGORIES_PATH)

    tags = Counter()
    invalid_tags = 0

    for value in df["feat"]:

        try:
            values = ast.literal_eval(str(value))

            if not isinstance(values, list):
                raise ValueError("Liste attendue")

            tags.update(int(tag) for tag in values)

        except (ValueError, SyntaxError, TypeError, OverflowError):
            invalid_tags += 1

    metadata_ids = set(df["video_id"].dropna())

    covered = video_ids.intersection(metadata_ids)

    return {
        "rows": len(df),
        "columns": df.columns.tolist(),
        "unique_tags": len(tags),
        "tag_ids": sorted(tags.keys()),
        "invalid_tags": invalid_tags,
        "covered_videos": len(covered),
        "coverage_pct": len(covered) / len(video_ids) * 100,
    }


# 3. Analyse des descriptions et categories textuelles
def analyze_captions(video_ids):

    df = pd.read_csv(
        CAPTION_CATEGORY_PATH,
        engine="python",
        encoding="utf-8",
        on_bad_lines="error"
    )

    # Verification des identifiants
    print("\nType des identifiants :")
    print(df["video_id"].dtype)

    print("\nExemples des identifiants :")
    print(df["video_id"].head(10).tolist())

    # Conversion des identifiants en nombres
    numeric_ids = pd.to_numeric(
        df["video_id"], errors="coerce"
    )

    print("\nIdentifiants apres conversion :")
    print(numeric_ids.head(10).tolist())

    print(
        "Identifiants non convertibles :",
        numeric_ids.isna().sum()
    )

    metadata_ids = set(numeric_ids.dropna())

    covered = video_ids.intersection(metadata_ids)

    print("Videos communes :", len(covered))

    result = {
        "rows": len(df),
        "columns": df.columns.tolist(),
        "covered_videos": len(covered),
        "coverage_pct": len(covered) / len(video_ids) * 100,
        "missing_values": {
            k: int(v) for k, v in df.isna().sum().items()
        },
    }

    # Nombre de categories par niveau
    for level in ["first", "second", "third"]:

        column = f"{level}_level_category_name"

        if column in df.columns:

            categories = df[column].dropna().unique()

            result[f"{level}_level_count"] = len(categories)

            result[f"{level}_level_categories"] = sorted(
                categories.astype(str).tolist()
            )

    return result


# 4. Generation des graphiques
def generate_figures(stats, ratios, users, videos):

    # Distribution du watch ratio
    plt.figure(figsize=(10, 5))
    plt.hist(np.clip(ratios, 0, 5), bins=100)
    plt.xlabel("Watch ratio")
    plt.ylabel("Nombre d'interactions")
    plt.title("Distribution du watch ratio (plafond visuel : 5)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "watch_ratio.png", dpi=150)
    plt.close()

    # Activite des utilisateurs
    plt.figure(figsize=(10, 5))
    plt.hist(list(users.values()), bins=50)
    plt.xlabel("Nombre d'interactions")
    plt.ylabel("Nombre d'utilisateurs")
    plt.title("Activite des utilisateurs")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "user_activity.png", dpi=150)
    plt.close()

    # Popularite des videos
    plt.figure(figsize=(10, 5))
    plt.hist(list(videos.values()), bins=50)
    plt.xlabel("Nombre d'interactions")
    plt.ylabel("Nombre de videos")
    plt.title("Popularite des videos")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "video_popularity.png", dpi=150)
    plt.close()

    # Densite et sparsite
    plt.figure(figsize=(7, 7))
    plt.pie(
        [stats["density_pct"], stats["sparsity_pct"]],
        labels=["Interactions observees", "Inconnues"],
        autopct="%1.2f%%",
    )
    plt.title("Densite et sparsite")
    plt.savefig(FIGURES_DIR / "matrix_density.png", dpi=150)
    plt.close()


# 5. Programme principal
def main():

    create_directories()

    stats, ratios, users, videos = analyze_interactions()

    stats["item_categories"] = analyze_categories(
        set(videos.keys())
    )

    stats["caption_category"] = analyze_captions(
        set(videos.keys())
    )

    generate_figures(stats, ratios, users, videos)

    output = METRICS_DIR / "eda_stats.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4, ensure_ascii=False)

    print(json.dumps(stats, indent=4, ensure_ascii=False))

    print("\nEDA terminee avec succes !")
    print(f"Statistiques : {output}")
    print(f"Graphiques : {FIGURES_DIR}")


if __name__ == "__main__":
    main()
