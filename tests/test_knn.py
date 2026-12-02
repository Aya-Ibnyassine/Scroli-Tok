import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import issparse

from src.models.user_knn import UserKNNModel
from src.models.item_knn import ItemKNNModel


# Répéter les tests communs pour les deux modèles KNN.
@pytest.fixture(params=[UserKNNModel, ItemKNNModel])
def model(request):
    return request.param(k=30)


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


def test_user_knn_weighted_prediction():
    # U2 a observé C avec 0 ; U3 ne l'a jamais observée.
    train = pd.DataFrame([(1, 101, 1.), (2, 101, 1.), (2, 102, 0.),
                          (3, 101, 1.)], columns=["user_id", "video_id", "score"])
    model = UserKNNModel(k=30).fit(train, pd.DataFrame({"video_id": [101, 102]}), [1, 2, 3], [101, 102])
    assert model.score(1, [102])[0] == pytest.approx(0.)


def test_user_knn_unknown_excluded_from_denominator():
    train = pd.DataFrame([(1, 101, 1.), (2, 101, 1.), (2, 102, .8),
                          (3, 101, 1.)], columns=["user_id", "video_id", "score"])
    model = UserKNNModel(k=30).fit(train, pd.DataFrame({"video_id": [101, 102]}), [1, 2, 3], [101, 102])
    assert model.score(1, [102])[0] == pytest.approx(.8)


def test_item_knn_weighted_prediction():
    train = pd.DataFrame([(1, 101, .8), (1, 102, 0.), (2, 101, .8),
                          (2, 102, .6), (2, 103, .9)], columns=["user_id", "video_id", "score"])
    model = ItemKNNModel(k=30, batch_size=1).fit(train, pd.DataFrame({"video_id": [101, 102, 103]}), [1, 2], [101, 102, 103])
    # Cosinus (A,C) = 1/sqrt(2) ; cosinus (B,C) = 1.
    expected = (.8 / np.sqrt(2)) / (1 + 1 / np.sqrt(2))
    assert model.score(1, [103])[0] == pytest.approx(expected)


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
@pytest.mark.parametrize("model_class", [UserKNNModel, ItemKNNModel])
def test_invalid_k(model_class, k):
    with pytest.raises(ValueError):
        model_class(k=k)


def test_user_knn_zero_and_unknown_with_other_neighbors():
    # U2 observe C avec 0, U3 ne l'observe pas, U4 observe C avec 0.8.
    # Les voisins n'ont pas tous le même poids : le résultat doit être pondéré.
    train = pd.DataFrame([
        (1, 101, 1.), (2, 101, 1.), (2, 102, 0.),
        (3, 101, 1.), (4, 101, .6), (4, 102, .8),
    ], columns=["user_id", "video_id", "score"])
    model = UserKNNModel(k=30).fit(
        train, pd.DataFrame({"video_id": [101, 102]}),
        [1, 2, 3, 4], [101, 102]
    )
    # Similarité U2 = 1 ; U3 est exclu du dénominateur ; U4 = 0.6.
    assert model.score(1, [102])[0] == pytest.approx(.6 * .8 / 1.6)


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
