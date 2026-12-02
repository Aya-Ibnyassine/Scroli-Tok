import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from src.models.matrix_factorization import MatrixFactorizationModel


# Petits paramètres pour des tests rapides sur CPU.
@pytest.fixture
def model():
    return MatrixFactorizationModel(n_factors=4, n_iters=5, random_state=42)


# Données synthétiques : jamais utilisées pour l'évaluation scientifique.
@pytest.fixture(params=["offline", "online", "mixed"])
def data(request):
    users = np.array([1, 2, 3, 4], dtype=object)
    videos = np.array([101, 102, 103, 104], dtype=object)

    if request.param == "online":
        users = np.array(["u1", "u2", "u3", "u4"], dtype=object)
        videos = np.array(["demo_001", "demo_002", "demo_003", "demo_004"], dtype=object)
    elif request.param == "mixed":
        videos = np.array([101, "demo_002", 103, "demo_004"], dtype=object)

    train = pd.DataFrame([
        (users[0], videos[0], 0.6),
        (users[0], videos[0], 1.0),  # moyenne = 0.8
        (users[0], videos[1], 0.0),  # zéro réellement observé
        (users[1], videos[0], 0.8),
        (users[1], videos[2], 0.9),
        (users[2], videos[0], 0.8),
        (users[2], videos[2], 0.0),
    ], columns=["user_id", "video_id", "score"])
    items = pd.DataFrame({"video_id": videos})
    return train, items, users, videos


def test_fit_and_observations(model, data):
    train, items, users, videos = data
    assert model.fit(*data) is model
    assert issparse(model.observed)
    assert model.observed.shape == (4, 4)
    assert model.observed.nnz == 6  # doublon agrégé
    assert model.observed[0, 1] == 1  # score observé nul
    assert model.observed[0, 2] == 0  # interaction inconnue
    assert model.video_means[0] == pytest.approx(0.8)
    assert model.video_means[1] == pytest.approx(0.0)
    assert model.video_means[2] == pytest.approx(0.45)


def test_score_and_candidate_order(model, data):
    model.fit(*data)
    _, _, users, videos = data
    candidates = [videos[2], videos[0], "unknown_video", videos[2]]
    scores = model.score(users[0], candidates)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (4,)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))
    for candidate, score in zip(candidates, scores):
        assert score == pytest.approx(model.score(users[0], [candidate])[0])
    assert model.score(users[0], []).size == 0


def test_cold_start(model, data):
    model.fit(*data)
    _, _, users, videos = data
    expected = [0.8, 0.0, 0.45, 0.55, 0.55]
    candidates = [*videos, "unknown_video"]
    # Nouvel utilisateur et utilisateur inscrit mais sans historique.
    np.testing.assert_allclose(model.score("unknown_user", candidates), expected, atol=1e-6)
    np.testing.assert_allclose(model.score(users[3], candidates), expected, atol=1e-6)


def test_recommend(model, data):
    model.fit(*data)
    _, _, users, videos = data
    recs = model.recommend(users[0], top_k=10)
    assert len(recs) == 2
    assert set(recs) == set(videos[2:])
    assert len(model.recommend(users[0], top_k=1)) == 1


def test_save_load(model, data, tmp_path):
    model.fit(*data)
    _, _, users, videos = data
    path = tmp_path / "model.joblib"
    model.save(path)
    loaded = type(model).load(path)
    np.testing.assert_allclose(loaded.score(users[0], videos), model.score(users[0], videos))


@pytest.mark.parametrize("n_users,n_videos", [(0, 0), (0, 3), (2, 0), (2, 3)])
def test_empty_data(model, n_users, n_videos):
    train = pd.DataFrame(columns=["user_id", "video_id", "score"])
    users = np.arange(n_users)
    videos = np.arange(n_videos)
    items = pd.DataFrame({"video_id": videos})
    model.fit(train, items, users, videos)
    np.testing.assert_allclose(model.score(999, videos), np.full(n_videos, 0.5))
    assert len(model.recommend(999, top_k=10)) == n_videos


@pytest.mark.parametrize("bad_score", [-0.1, 1.2, np.nan, np.inf])
def test_invalid_score(model, bad_score):
    train = pd.DataFrame({"user_id": [1], "video_id": [101], "score": [bad_score]})
    with pytest.raises(ValueError):
        model.fit(train, pd.DataFrame({"video_id": [101]}), [1], [101])


def test_als_zero_observed():
    train = pd.DataFrame({"user_id": [1], "video_id": [101], "score": [0.]})
    model = MatrixFactorizationModel(n_factors=2, n_iters=2).fit(train, pd.DataFrame({"video_id": [101, 102]}), [1], [101, 102])
    assert model.active_users[0]
    assert model.active_items[0]
    assert not model.active_items[1]
    assert model.score(1, [101])[0] == pytest.approx(0.)


def test_latent_factors_and_reproducibility(data):
    first = MatrixFactorizationModel(n_factors=4, n_iters=5, random_state=42).fit(*data)
    second = MatrixFactorizationModel(n_factors=4, n_iters=5, random_state=42).fit(*data)
    _, _, users, videos = data
    assert first.P.shape == (len(users), 4)
    assert first.Q.shape == (len(videos), 4)
    assert np.isfinite(first.P).all()
    assert np.isfinite(first.Q).all()
    np.testing.assert_allclose(first.score(users[0], videos), second.score(users[0], videos))


@pytest.mark.parametrize("params", [
    {"n_factors": 0}, {"n_iters": 0}, {"reg": 0}, {"reg": -0.1}, {"reg": np.nan}
])
def test_invalid_hyperparameters(params):
    with pytest.raises(ValueError):
        MatrixFactorizationModel(**params)


# Test d'intégration facultatif : utilise tout le Train réel, jamais le Test.
@pytest.mark.skipif(os.getenv("SCROLITOK_BIG_MATRIX") != "1", reason="Test Big Matrix à activer explicitement")
def test_big_matrix(model):
    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    matrices = root / "data" / "matrices"
    train = pd.read_parquet(processed / "train.parquet", columns=["user_id", "video_id", "score"])
    items = pd.read_parquet(processed / "items.parquet")
    users = np.load(matrices / "user_ids.npy", allow_pickle=False)
    videos = np.load(matrices / "video_ids.npy", allow_pickle=False)
    assert not train.empty
    model.fit(train, items, users, videos)
    assert model.observed.shape == (len(users), len(videos))
    # Quelques candidats pour vérifier l'inférence, pas pour mesurer la qualité.
    candidates = videos[:10]
    scores = model.score(train["user_id"].iloc[0], candidates)
    assert scores.shape == (len(candidates),)
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))
