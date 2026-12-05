
import numpy as np
import pandas as pd
import pytest

from scipy.sparse import csr_matrix

from src.models.user_knn import UserKNNModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel


MODEL_CLASSES = [
    UserKNNModel,
    ItemKNNModel,
    MatrixFactorizationModel,
]

KNN_CLASSES = [
    UserKNNModel,
    ItemKNNModel,
]


# ==========================================
# 1. DONNEES SYNTHETIQUES POUR LES TESTS
# ==========================================

@pytest.fixture
def data():

    train = pd.DataFrame({
        "user_id": [1, 1, 2, 2, 3, 3],
        "video_id": [10, 30, 10, 20, 10, 20],
        "score": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0],
        "timestamp": pd.to_datetime([
            "2020-08-27",
            "2020-08-27",
            "2020-08-28",
            "2020-08-28",
            "2020-08-28",
            "2020-08-28",
        ], utc=True),
    })

    users = np.array([1, 2, 3])

    videos = np.array([10, 20, 30, 40])

    items = pd.DataFrame({
        "video_id": videos
    })

    return train, items, users, videos


@pytest.fixture
def temporal_data():

    train = pd.DataFrame({
        "user_id": [1, 1, 1],
        "video_id": [10, 10, 30],
        "score": [0.0, 1.0, 0.0],
        "timestamp": pd.to_datetime([
            "2020-08-27",
            "2020-08-28",
            "2020-08-27",
        ], utc=True),
    })

    users = np.array([1])

    videos = np.array([10, 30, 40])

    items = pd.DataFrame({
        "video_id": videos
    })

    return train, items, users, videos


# ==========================================
# 2. CREATION DES MODELES
# ==========================================

def make_model(model_class, **params):

    if model_class is MatrixFactorizationModel:

        return model_class(
            n_factors=2,
            n_iters=3,
            random_state=42,
            **params,
        )

    return model_class(
        k=10,
        **params,
    )


# ==========================================
# 3. TEST DU LISSAGE BAYESIEN
# ==========================================

@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_fallback_shrinkage(model_class, data):

    original = make_model(
        model_class,
        fallback_shrinkage=0,
    ).fit(*data)

    improved = make_model(
        model_class,
        fallback_shrinkage=20,
    ).fit(*data)

    # Utilisateur inconnu : utilisation du fallback
    old_score = original.score(999, [30])[0]

    new_score = improved.score(999, [30])[0]

    global_mean = improved.global_mean

    # La vidéo 30 ne possède qu'un score nul
    assert old_score == pytest.approx(0)

    # Le lissage rapproche le score de la moyenne globale
    assert abs(new_score - global_mean) < abs(
        old_score - global_mean
    )

    expected = (
        20 * global_mean
    ) / 21

    assert new_score == pytest.approx(expected)


# ==========================================
# 4. TEST DE REGULARISATION DES VOISINS
# ==========================================

@pytest.mark.parametrize("model_class", KNN_CLASSES)
def test_neighbor_shrinkage(model_class, data):

    original = make_model(
        model_class,
        neighbor_shrinkage=0,
    ).fit(*data)

    improved = make_model(
        model_class,
        neighbor_shrinkage=2,
    ).fit(*data)

    old_score = original.score(1, [20])[0]

    new_score = improved.score(1, [20])[0]

    fallback = improved.score(999, [20])[0]

    # La prédiction régularisée doit être
    # plus proche du fallback.

    assert abs(new_score - fallback) < abs(
        old_score - fallback
    )

    assert min(old_score, fallback) <= new_score

    assert new_score <= max(old_score, fallback)


# ==========================================
# 5. TEST DE LA RECENCE
# ==========================================

@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_temporal_weighting(
    model_class,
    temporal_data,
):

    train, items, users, videos = temporal_data

    original_train = train.copy(deep=True)

    original = make_model(
        model_class,
        recency_half_life_days=None,
    ).fit(*temporal_data)

    recent = make_model(
        model_class,
        recency_half_life_days=1,
    ).fit(*temporal_data)

    old_score = original.score(999, [10])[0]

    new_score = recent.score(999, [10])[0]

    # Moyenne classique : (0 + 1) / 2
    assert old_score == pytest.approx(0.5)

    # Moyenne temporelle :
    # (0 * 0.5 + 1 * 1) / (0.5 + 1)
    assert new_score == pytest.approx(2 / 3)

    # Conservation du masque des interactions
    np.testing.assert_array_equal(
        original.observed.toarray(),
        recent.observed.toarray(),
    )

    # Le zéro observé reste une observation
    assert bool(recent.observed[0, 1])

    # La vidéo 40 n'a jamais été observée
    assert not bool(recent.observed[0, 2])

    # Les vidéos déjà observées restent exclues
    recommended = recent.recommend(1, top_k=3)

    assert list(recommended) == [40]

    # Le DataFrame d'origine n'est pas modifié
    pd.testing.assert_frame_equal(
        train,
        original_train,
    )


# ==========================================
# 6. TEST DE TIMESTAMP MANQUANT
# ==========================================

@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_missing_timestamp(model_class, data):

    train, items, users, videos = data

    train = train.drop(columns=["timestamp"])

    model = make_model(
        model_class,
        recency_half_life_days=1,
    )

    with pytest.raises(
        ValueError,
        match="timestamp",
    ):

        model.fit(
            train,
            items,
            users,
            videos,
        )


# ==========================================
# 7. TEST DES PARAMETRES INVALIDES
# ==========================================

@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_invalid_parameters(model_class):

    for value in [-1, np.nan, np.inf]:

        with pytest.raises(ValueError):

            make_model(
                model_class,
                fallback_shrinkage=value,
            )

    for value in [0, -1, np.nan, np.inf]:

        with pytest.raises(ValueError):

            make_model(
                model_class,
                recency_half_life_days=value,
            )


# ==========================================
# 8. TEST DES MOINDRES CARRES PONDERES ALS
# ==========================================

def test_als_weighted_update():

    model = MatrixFactorizationModel(
        n_factors=1,
        n_iters=1,
        reg=0.1,
    )

    model.global_mean = 0.5

    ratings = csr_matrix(
        (
            np.array([1.0, 0.0], dtype=np.float32),
            ([0, 0], [0, 1]),
        ),
        shape=(1, 2),
    )

    confidence = csr_matrix(
        [[0.5, 1.0]],
        dtype=np.float32,
    )

    fixed = np.array(
        [[1.0], [2.0]],
        dtype=np.float32,
    )

    target = np.zeros(
        (1, 1),
        dtype=np.float32,
    )

    regularizer = np.array(
        [[0.1]],
        dtype=np.float32,
    )

    model._update(
        ratings,
        target,
        fixed,
        regularizer,
        confidence,
    )

    # Solution analytique :
    # A = 0.5 * 1² + 1 * 2² + 0.1
    # b = 0.5 * 1 * 0.5 + 1 * 2 * (-0.5)

    expected = -0.75 / 4.6

    assert target[0, 0] == pytest.approx(
        expected
    )


# ==========================================
# 9. TEST DE SAUVEGARDE ET RECHARGEMENT
# ==========================================

@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_improved_model_save_load(
    model_class,
    data,
    tmp_path,
):

    params = {
        "fallback_shrinkage": 20,
        "recency_half_life_days": 1,
    }

    if model_class in KNN_CLASSES:

        params["neighbor_shrinkage"] = 2

    model = make_model(
        model_class,
        **params,
    ).fit(*data)

    candidates = [10, 20, 30, 40, 999]

    before = model.score(
        1,
        candidates,
    )

    path = tmp_path / "model.joblib"

    model.save(path)

    loaded = model_class.load(path)

    after = loaded.score(
        1,
        candidates,
    )

    np.testing.assert_allclose(
        before,
        after,
    )

    assert np.isfinite(after).all()

    assert np.all(
        (after >= 0) & (after <= 1)
    )

    assert loaded.recency_half_life_days == 1

    assert loaded.fallback_shrinkage == 20
