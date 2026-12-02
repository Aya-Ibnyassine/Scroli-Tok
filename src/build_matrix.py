import json

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz

from src.config import (
    TRAIN_PATH,
    TRAIN_MATRIX_PATH,
    TRAIN_OBSERVED_PATH,
    USER_IDS_PATH,
    VIDEO_IDS_PATH,
    DATASET_STATS_PATH,
    create_directories,
)


def main():

    create_directories()

    # 1. Chargement du Train uniquement
    print("Chargement du Train...")

    train = pd.read_parquet(
        TRAIN_PATH,
        columns=["user_id", "video_id", "score"],
    )

    print("Interactions :", len(train))

    # 2. Agregation des visionnages repetes
    print("Agregation des interactions...")

    aggregated = (
        train.groupby(
            ["user_id", "video_id"],
            as_index=False,
            sort=False,
        )["score"]
        .mean()
    )

    print("Couples uniques :", len(aggregated))

    # 3. Identifiants des utilisateurs et videos
    user_ids = np.sort(
        aggregated["user_id"].unique()
    ).astype(np.int64)

    video_ids = np.sort(
        aggregated["video_id"].unique()
    ).astype(np.int64)

    # 4. Conversion des identifiants en indices
    rows = np.searchsorted(
        user_ids,
        aggregated["user_id"].to_numpy(),
    )

    cols = np.searchsorted(
        video_ids,
        aggregated["video_id"].to_numpy(),
    )

    scores = aggregated["score"].to_numpy(
        dtype=np.float32
    )

    shape = (len(user_ids), len(video_ids))

    # 5. Matrice sparse des scores
    train_matrix = csr_matrix(
        (scores, (rows, cols)),
        shape=shape,
        dtype=np.float32,
    )

    # 6. Matrice des interactions observees
    observed_matrix = csr_matrix(
        (
            np.ones(len(aggregated), dtype=bool),
            (rows, cols),
        ),
        shape=shape,
        dtype=bool,
    )

    # 7. Sauvegarde
    save_npz(TRAIN_MATRIX_PATH, train_matrix)
    save_npz(TRAIN_OBSERVED_PATH, observed_matrix)

    np.save(USER_IDS_PATH, user_ids)
    np.save(VIDEO_IDS_PATH, video_ids)

    # 8. Statistiques
    observed = int(observed_matrix.nnz)
    total_cells = shape[0] * shape[1]

    density = observed / total_cells
    sparsity = 1 - density

    stats = {
        "users": int(shape[0]),
        "videos": int(shape[1]),
        "total_cells": int(total_cells),
        "train_interactions": len(train),
        "observed_pairs": observed,
        "unknown_pairs": int(total_cells - observed),
        "aggregated_repeated_interactions": (
            len(train) - len(aggregated)
        ),
        "observed_zero_scores": int((scores == 0).sum()),
        "density_pct": float(density * 100),
        "sparsity_pct": float(sparsity * 100),
        "aggregation": "mean",
        "source": "train",
    }

    # 9. Mise a jour des statistiques globales
    dataset_stats = {}

    if DATASET_STATS_PATH.exists():

        with open(
            DATASET_STATS_PATH,
            "r",
            encoding="utf-8",
        ) as file:

            dataset_stats = json.load(file)

    dataset_stats["train_matrix"] = stats

    with open(
        DATASET_STATS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(dataset_stats, file, indent=4)

    print("\nCONSTRUCTION DE LA MATRICE TERMINEE")
    print(json.dumps(stats, indent=4))


if __name__ == "__main__":
    main()
