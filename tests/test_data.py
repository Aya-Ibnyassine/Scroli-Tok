import json

import numpy as np
import pandas as pd
import pytest

from scipy.sparse import load_npz

from src.config import (
    INTERACTIONS_PATH,
    ITEMS_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    TEST_PATH,
    DATASET_STATS_PATH,
    TRAIN_MATRIX_PATH,
    TRAIN_OBSERVED_PATH,
    USER_IDS_PATH,
    VIDEO_IDS_PATH,
    BASELINE_MODEL_PATH,
)

from src.models.baseline import PopularityModel


# Chargement partage des donnees
@pytest.fixture(scope="module")
def splits():

    return {
        "train": pd.read_parquet(TRAIN_PATH),
        "validation": pd.read_parquet(VALIDATION_PATH),
        "test": pd.read_parquet(TEST_PATH),
    }


@pytest.fixture(scope="module")
def stats():

    with open(
        DATASET_STATS_PATH,
        encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture(scope="module")
def items():

    return pd.read_parquet(ITEMS_PATH)


@pytest.fixture(scope="module")
def matrices():

    return (
        load_npz(TRAIN_MATRIX_PATH),
        load_npz(TRAIN_OBSERVED_PATH),
        np.load(USER_IDS_PATH),
        np.load(VIDEO_IDS_PATH),
    )


# 1. Verification des fichiers
def test_required_files():

    paths = [
        INTERACTIONS_PATH,
        ITEMS_PATH,
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
        DATASET_STATS_PATH,
        TRAIN_MATRIX_PATH,
        TRAIN_OBSERVED_PATH,
        USER_IDS_PATH,
        VIDEO_IDS_PATH,
    ]

    for path in paths:
        assert path.exists(), f"Fichier absent : {path}"


# 2. Conservation des interactions
def test_interactions_count(splits, stats):

    total = sum(
        len(df) for df in splits.values()
    )

    assert total == stats["valid_interactions"]
    assert total == 12530806


# 3. Verification des colonnes
def test_required_columns(splits):

    required = {
        "user_id",
        "video_id",
        "timestamp",
        "play_duration",
        "video_duration",
        "watch_ratio",
        "score",
        "is_positive",
    }

    for df in splits.values():

        assert required.issubset(df.columns)


# 4. Valeurs manquantes
def test_no_missing_values(splits):

    for df in splits.values():

        assert not df.isna().any().any()


# 5. Verification des durees
def test_valid_durations(splits):

    for df in splits.values():

        assert (df["video_duration"] > 0).all()
        assert (df["play_duration"] >= 0).all()
        assert (df["watch_ratio"] >= 0).all()


# 6. Ordre chronologique
def test_chronological_split(splits):

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    assert (
        train["timestamp"].max()
        < validation["timestamp"].min()
    )

    assert (
        validation["timestamp"].max()
        < test["timestamp"].min()
    )


# 7. Proportions du split
def test_split_ratios(splits):

    total = sum(
        len(df) for df in splits.values()
    )

    assert abs(
        len(splits["train"]) / total - 0.80
    ) < 0.01

    assert abs(
        len(splits["validation"]) / total - 0.10
    ) < 0.01

    assert abs(
        len(splits["test"]) / total - 0.10
    ) < 0.01


# 8. Scores normalises
def test_score_range(splits):

    for df in splits.values():

        assert np.isfinite(df["score"]).all()

        assert df["score"].between(0, 1).all()


# 9. Formule de normalisation
def test_normalization_formula(splits):

    for df in splits.values():

        ratios = df["watch_ratio"].to_numpy()

        expected = ratios / (1 + ratios)

        np.testing.assert_allclose(
            df["score"].to_numpy(),
            expected,
            rtol=1e-6,
            atol=1e-7,
        )


# 10. Seuil calcule sur le Train
def test_positive_threshold(splits, stats):

    expected = float(
        splits["train"]["score"].quantile(0.75)
    )

    actual = stats["normalization"][
        "positive_threshold"
    ]

    assert np.isclose(actual, expected)

    assert (
        stats["normalization"]["threshold_source"]
        == "train"
    )


# 11. Coherence des interactions positives
def test_positive_labels(splits, stats):

    threshold = stats["normalization"][
        "positive_threshold"
    ]

    for df in splits.values():

        expected = df["score"] >= threshold

        assert (
            df["is_positive"] == expected
        ).all()


# 12. Unicite des videos du catalogue
def test_unique_items(items):

    assert items["video_id"].is_unique
    assert len(items) == 10728


# 13. Couverture des metadonnees
def test_metadata_coverage(items, splits):

    item_ids = set(items["video_id"])

    for df in splits.values():

        assert set(df["video_id"]).issubset(
            item_ids
        )


# 14. Categories disponibles
def test_item_categories(items):

    assert items["categories"].map(len).gt(0).all()


# 15. Dimensions des matrices
def test_matrix_shapes(matrices):

    scores, observed, users, videos = matrices

    expected = (len(users), len(videos))

    assert scores.shape == expected
    assert observed.shape == expected


# 16. Identifiants uniques et tries
def test_matrix_identifiers(matrices):

    _, _, users, videos = matrices

    assert np.array_equal(
        users, np.unique(users)
    )

    assert np.array_equal(
        videos, np.unique(videos)
    )


# 17. Couples observes
def test_observed_pairs(matrices, splits):

    _, observed, _, _ = matrices

    expected = (
        splits["train"][
            ["user_id", "video_id"]
        ]
        .drop_duplicates()
        .shape[0]
    )

    assert observed.nnz == expected
    assert observed.data.all()


# 18. Scores et masque d'observation
def test_matrix_scores(matrices):

    scores, observed, _, _ = matrices

    assert np.isfinite(scores.data).all()

    assert (scores.data >= 0).all()
    assert (scores.data <= 1).all()

    assert scores.nnz == observed.nnz

    assert np.array_equal(
        scores.indptr, observed.indptr
    )

    assert np.array_equal(
        scores.indices, observed.indices
    )


# 19. Verification des statistiques
def test_matrix_statistics(matrices, stats):

    _, observed, _, _ = matrices

    density = (
        observed.nnz
        / (observed.shape[0] * observed.shape[1])
    )

    assert np.isclose(
        density * 100,
        stats["train_matrix"]["density_pct"]
    )

    assert np.isclose(
        (1 - density) * 100,
        stats["train_matrix"]["sparsity_pct"]
    )


# 20. Chargement de la Baseline
def test_baseline_loading():

    assert BASELINE_MODEL_PATH.exists()

    model = PopularityModel.load(
        BASELINE_MODEL_PATH
    )

    assert len(model.video_scores) == 9072

    assert 0 <= model.global_mean <= 1


# 21. Predictions de la Baseline
def test_baseline_predictions():

    model = PopularityModel.load(
        BASELINE_MODEL_PATH
    )

    candidates = list(model.video_scores)[:10]

    scores = model.score(1, candidates)

    assert len(scores) == len(candidates)

    assert np.isfinite(scores).all()

    assert (scores >= 0).all()
    assert (scores <= 1).all()


# 22. Baseline non personnalisee
def test_baseline_non_personalized():

    model = PopularityModel.load(
        BASELINE_MODEL_PATH
    )

    candidates = list(model.video_scores)[:10]

    np.testing.assert_allclose(
        model.score(1, candidates),
        model.score(2, candidates),
    )


# 23. Cold Start video
def test_baseline_unknown_video():

    model = PopularityModel.load(
        BASELINE_MODEL_PATH
    )

    score = model.score(1, [-1])[0]

    assert np.isclose(
        score,
        model.global_mean
    )
