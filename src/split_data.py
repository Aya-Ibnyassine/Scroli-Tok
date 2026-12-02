import json

import numpy as np
import pandas as pd

from src.config import (
    INTERACTIONS_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    DATASET_STATS_PATH,
    create_directories,
)

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10

POSITIVE_QUANTILE = 0.75


# 1. Chargement et tri chronologique
def load_interactions():

    print("Chargement des interactions...")

    df = pd.read_parquet(INTERACTIONS_PATH)

    print("Nombre d'interactions :", len(df))

    df.sort_values(
        "timestamp",
        kind="stable",
        inplace=True,
        ignore_index=True,
    )

    return df


# 2. Decoupage chronologique
def split_interactions(df):

    n = len(df)

    train_position = round(n * TRAIN_RATIO)

    validation_position = round(
        n * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    timestamps = df["timestamp"]

    validation_start = timestamps.iloc[train_position]
    test_start = timestamps.iloc[validation_position]

    # Eviter de separer les timestamps identiques
    train_end = timestamps.searchsorted(
        validation_start, side="left"
    )

    validation_end = timestamps.searchsorted(
        test_start, side="left"
    )

    if not 0 < train_end < validation_end < n:
        raise ValueError("Decoupage chronologique invalide.")

    return {
        "train": (0, train_end, TRAIN_PATH),
        "validation": (
            train_end,
            validation_end,
            VALIDATION_PATH,
        ),
        "test": (validation_end, n, TEST_PATH),
    }


# 3. Normalisation du watch ratio
def normalize_scores(ratios):

    scores = ratios / (1.0 + ratios)

    return scores.astype("float32")


# 4. Determination du seuil sur le Train
def determine_threshold(df, train_end):

    train_ratios = df.iloc[:train_end]["watch_ratio"]

    train_scores = normalize_scores(train_ratios)

    threshold = float(
        train_scores.quantile(POSITIVE_QUANTILE)
    )

    print("\nSeuil de pertinence :", threshold)

    return threshold


# 5. Preparation et sauvegarde des ensembles
def save_split(df, name, start, end, path, threshold):

    subset = df.iloc[start:end].copy()

    # Score normalise
    subset["score"] = normalize_scores(
        subset["watch_ratio"]
    )

    # Interaction positive ou non
    subset["is_positive"] = (
        subset["score"] >= threshold
    )

    subset.to_parquet(
        path,
        index=False,
        compression="snappy",
    )

    stats = {
        "interactions": len(subset),
        "users": int(subset["user_id"].nunique()),
        "videos": int(subset["video_id"].nunique()),
        "positive_interactions": int(
            subset["is_positive"].sum()
        ),
        "positive_percentage": float(
            subset["is_positive"].mean() * 100
        ),
        "score_min": float(subset["score"].min()),
        "score_max": float(subset["score"].max()),
        "start_date": subset["timestamp"].min().isoformat(),
        "end_date": subset["timestamp"].max().isoformat(),
    }

    print(f"\n{name.upper()}")
    print(json.dumps(stats, indent=4))

    return stats


# 6. Programme principal
def main():

    create_directories()

    df = load_interactions()

    splits = split_interactions(df)

    train_end = splits["train"][1]

    threshold = determine_threshold(
        df,
        train_end,
    )

    split_stats = {}

    for name, (start, end, path) in splits.items():

        split_stats[name] = save_split(
            df,
            name,
            start,
            end,
            path,
            threshold,
        )

    total = sum(
        stats["interactions"]
        for stats in split_stats.values()
    )

    # Verification du nombre d'interactions
    assert total == len(df)

    # Verification de l'ordre chronologique
    assert (
        pd.Timestamp(split_stats["train"]["end_date"])
        < pd.Timestamp(
            split_stats["validation"]["start_date"]
        )
    )

    assert (
        pd.Timestamp(
            split_stats["validation"]["end_date"]
        )
        < pd.Timestamp(
            split_stats["test"]["start_date"]
        )
    )

    # Mise a jour des statistiques du dataset
    dataset_stats = {}

    if DATASET_STATS_PATH.exists():

        with open(
            DATASET_STATS_PATH,
            "r",
            encoding="utf-8",
        ) as file:

            dataset_stats = json.load(file)

    dataset_stats["split"] = split_stats

    dataset_stats["normalization"] = {
        "formula": "watch_ratio / (1 + watch_ratio)",
        "positive_quantile": POSITIVE_QUANTILE,
        "positive_threshold": threshold,
        "threshold_source": "train",
    }

    with open(
        DATASET_STATS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            dataset_stats,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nSPLIT ET NORMALISATION TERMINES")
    print("Total interactions conservees :", total)


if __name__ == "__main__":
    main()
