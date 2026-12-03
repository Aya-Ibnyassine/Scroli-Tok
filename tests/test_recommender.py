"""
ScroliTok - Recommendation Tests
Responsable : Abdelhadi Amiri
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.models.content_based import ContentBasedModel
from src.models.hybrid import HybridModel
from app.recommender import recommend_feed


# ==========================================
# 1. DONNEES UNITAIRES DE TEST
# ==========================================

@pytest.fixture
def offline_data():

    train = pd.DataFrame({
        "user_id": [1, 1, 2, 2],
        "video_id": [10, 11, 20, 21],
        "score": [1.0, 0.9, 1.0, 0.8],
    })

    items = pd.DataFrame({
        "video_id": [10, 11, 12, 20, 21, 22],
        "categories": [
            ["football"],
            ["football"],
            ["football"],
            ["cuisine"],
            ["cuisine"],
            ["cuisine"],
        ],
        "description": [
            "football match",
            "football goals",
            "football training",
            "pizza recipe",
            "pasta recipe",
            "cooking pizza",
        ],
    })

    user_ids = np.array([1, 2])
    video_ids = np.array([10, 11, 12, 20, 21, 22])

    return train, items, user_ids, video_ids


@pytest.fixture
def catalogue():

    return [
        {
            "video_id": "demo_001",
            "category": "football",
            "tags": "sport|football",
            "duration": 30,
        },
        {
            "video_id": "demo_002",
            "category": "football",
            "tags": "sport|football",
            "duration": 30,
        },
        {
            "video_id": "demo_003",
            "category": "cuisine",
            "tags": "food|pizza",
            "duration": 30,
        },
        {
            "video_id": "demo_004",
            "category": "cuisine",
            "tags": "food|recipe",
            "duration": 30,
        },
        {
            "video_id": "demo_005",
            "category": "gaming",
            "tags": "gaming",
            "duration": 30,
        },
        {
            "video_id": "demo_006",
            "category": "comedy",
            "tags": "humor",
            "duration": 30,
        },
    ]


def make_event(video_id, event_type, days=0, **kwargs):

    return {
        "video_id": video_id,
        "event_type": event_type,
        "timestamp": (
            datetime.now(timezone.utc)
            - timedelta(days=days)
        ).isoformat(),
        **kwargs,
    }


def scores_by_id(feed):

    return {
        item["video_id"]: item["score"]
        for item in feed
    }


# ==========================================
# 2. CONTENT-BASED FILTERING
# ==========================================

def test_content_based_fit(offline_data):

    model = ContentBasedModel()
    model.fit(*offline_data)

    assert model.fitted_
    assert model.item_features_.shape[0] == 6
    assert model.user_profiles_.shape[0] == 2


def test_content_based_personalization(offline_data):

    model = ContentBasedModel()
    model.fit(*offline_data)

    scores = model.score(1, [12, 22])

    # Football doit etre prefere a la cuisine.
    assert scores[0] > scores[1]


def test_content_based_cold_start(offline_data):

    model = ContentBasedModel()
    model.fit(*offline_data)

    scores = model.score(999, [10, 20, 22])

    assert len(scores) == 3
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0) & (scores <= 1))


def test_content_based_unknown_video(offline_data):

    model = ContentBasedModel()
    model.fit(*offline_data)

    scores = model.score(1, [9999])

    assert scores[0] == 0.0


def test_content_based_candidate_order(offline_data):

    model = ContentBasedModel()
    model.fit(*offline_data)

    a = model.score(1, [12, 22])
    b = model.score(1, [22, 12])

    np.testing.assert_allclose(a, b[::-1])


def test_content_based_save_load(offline_data, tmp_path):

    model = ContentBasedModel()
    model.fit(*offline_data)

    path = tmp_path / "content_based.joblib"

    model.save(path)
    loaded = ContentBasedModel.load(path)

    np.testing.assert_allclose(
        model.score(1, [12, 22]),
        loaded.score(1, [12, 22]),
    )


# ==========================================
# 3. HYBRID RECOMMENDATION
# ==========================================

class DummyModel:
    """Sous-modele deterministe pour tests unitaires."""

    def __init__(self, scores):

        self.scores = scores

    def score(self, user_id, candidate_ids):

        return np.array([
            self.scores.get(video_id, 0.0)
            for video_id in candidate_ids
        ])


@pytest.fixture
def hybrid(offline_data):

    model = HybridModel(
        models={
            "model_a": DummyModel({
                12: 0.0,
                20: 1.0,
                22: 0.5,
            }),
            "model_b": DummyModel({
                12: 1.0,
                20: 0.0,
                22: 0.5,
            }),
        },
        weights={
            "model_a": 0.7,
            "model_b": 0.3,
        },
    )

    model.fit(*offline_data)

    return model


def test_hybrid_normalization():

    scores = HybridModel._normalize_scores(
        [10, 20, 30]
    )

    np.testing.assert_allclose(
        scores,
        [0.0, 0.5, 1.0],
    )


def test_hybrid_constant_scores():

    scores = HybridModel._normalize_scores(
        [5, 5, 5]
    )

    np.testing.assert_allclose(
        scores,
        [0, 0, 0],
    )


def test_hybrid_combination(hybrid):

    scores = hybrid.score(1, [12, 20, 22])

    np.testing.assert_allclose(
        scores,
        [0.3, 0.7, 0.5],
        atol=1e-6,
    )


def test_hybrid_update_weights(hybrid):

    hybrid.set_weights({
        "model_a": 0.0,
        "model_b": 1.0,
    })

    scores = hybrid.score(1, [12, 20, 22])

    np.testing.assert_allclose(
        scores,
        [1.0, 0.0, 0.5],
    )


def test_hybrid_invalid_weights(hybrid):

    with pytest.raises(ValueError):

        hybrid.set_weights({
            "model_a": -1,
            "model_b": 2,
        })


def test_hybrid_cold_start(hybrid):

    scores = hybrid.score(999, [12, 20, 22])

    assert len(scores) == 3
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0) & (scores <= 1))


def test_hybrid_save_load(hybrid, tmp_path):

    path = tmp_path / "hybrid.joblib"

    hybrid.save(path)

    loaded = HybridModel.load(path)

    np.testing.assert_allclose(
        hybrid.score(1, [12, 20, 22]),
        loaded.score(1, [12, 20, 22]),
    )


# ==========================================
# 4. DYNAMIC RECOMMENDATION ENGINE
# ==========================================

def test_dynamic_cold_start_interests(catalogue):

    feed = recommend_feed(
        1, catalogue, [], ["football"], limit=3
    )

    assert feed[0]["video_id"] in {
        "demo_001",
        "demo_002",
    }


def test_dynamic_cold_start_without_interests(catalogue):

    feed = recommend_feed(
        1, catalogue, [], [], limit=3
    )

    assert len(feed) == 3


def test_dynamic_watch_time(catalogue):

    interactions = [
        make_event(
            "demo_001",
            "view",
            watch_time=30,
            video_duration=30,
        )
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_002"] > scores["demo_003"]


def test_dynamic_like(catalogue):

    interactions = [
        make_event("demo_001", "like")
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_002"] > scores["demo_003"]


def test_dynamic_unlike(catalogue):

    interactions = [
        make_event("demo_001", "like", days=1),
        make_event("demo_001", "unlike"),
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_002"] == 0.5


def test_dynamic_favorite(catalogue):

    interactions = [
        make_event("demo_003", "favorite")
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_004"] > scores["demo_002"]


def test_dynamic_unfavorite(catalogue):

    interactions = [
        make_event("demo_003", "favorite", days=1),
        make_event("demo_003", "unfavorite"),
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_004"] == 0.5


def test_dynamic_skip(catalogue):

    interactions = [
        make_event("demo_001", "skip")
        for _ in range(3)
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_002"] < scores["demo_003"]


def test_dynamic_replay(catalogue):

    interactions = [
        make_event("demo_001", "replay")
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_002"] > scores["demo_003"]


def test_dynamic_recency(catalogue):

    interactions = [
        make_event("demo_001", "like", days=30),
        make_event("demo_003", "like"),
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    scores = scores_by_id(feed)

    assert scores["demo_004"] > scores["demo_002"]


def test_dynamic_change_of_interests(catalogue):

    interactions = [
        make_event("demo_003", "favorite"),
        make_event("demo_003", "like"),
        make_event("demo_004", "replay"),
    ]

    feed = recommend_feed(
        1,
        catalogue,
        interactions,
        ["football"],
        limit=6,
    )

    scores = scores_by_id(feed)

    assert scores["demo_004"] > scores["demo_001"]


def test_dynamic_recent_video_avoidance(catalogue):

    interactions = [
        make_event(
            "demo_001",
            "view",
            watch_time=30,
            video_duration=30,
        )
    ]

    feed = recommend_feed(
        1,
        catalogue,
        interactions,
        ["football"],
        limit=1,
    )

    assert feed[0]["video_id"] != "demo_001"


def test_dynamic_duplicate_events(catalogue):

    event = make_event(
        "demo_001",
        "like",
        event_id="event-001",
    )

    first = recommend_feed(
        1, catalogue, [event], [], limit=6
    )

    second = recommend_feed(
        1, catalogue, [event, event], [], limit=6
    )

    assert first == second


def test_dynamic_other_user_interactions(catalogue):

    interactions = [
        make_event(
            "demo_001",
            "like",
            user_id=999,
        )
    ]

    feed = recommend_feed(
        1, catalogue, interactions, [], limit=6
    )

    assert all(
        item["score"] == 0.5
        for item in feed
    )


def test_dynamic_diversity(catalogue):

    feed = recommend_feed(
        1, catalogue, [], ["football"], limit=5
    )

    categories = {
        video["video_id"]: video["category"]
        for video in catalogue
    }

    recommended_categories = {
        categories[item["video_id"]]
        for item in feed
    }

    assert len(recommended_categories) > 1


def test_dynamic_no_duplicates(catalogue):

    feed = recommend_feed(
        1, catalogue, [], [], limit=20
    )

    ids = [item["video_id"] for item in feed]

    assert len(ids) == len(set(ids))


def test_dynamic_output_format(catalogue):

    feed = recommend_feed(
        1, catalogue, [], [], limit=3
    )

    for item in feed:

        assert set(item.keys()) == {
            "video_id",
            "score",
            "reason",
        }

        assert 0 <= item["score"] <= 1
        assert isinstance(item["reason"], str)


def test_dynamic_limit(catalogue):

    feed = recommend_feed(
        1, catalogue, [], [], limit=2
    )

    assert len(feed) == 2


def test_dynamic_empty_catalogue():

    assert recommend_feed(
        1, [], [], [], limit=20
    ) == []


def test_dynamic_zero_limit(catalogue):

    assert recommend_feed(
        1, catalogue, [], [], limit=0
    ) == []

# ==========================================
# 5. HYBRID ONLINE - CONTRAT COLLABORATIF
# ==========================================


def test_hybrid_online_collaborative_scores(catalogue):
    interactions = [
        make_event(vid, "view", days=1, watch_time=30, video_duration=30)
        for vid in ["demo_001", "demo_002", "demo_003"]
    ]
    # Predictions synthetiques, au format attendu des trois modeles.
    predictions = {
        "user_knn": {"demo_004": 0.1, "demo_005": 0.9},
        "item_knn": {"demo_004": 0.2, "demo_005": 0.8},
        "matrix_factorization": {"demo_004": 0.3, "demo_005": 0.7},
    }
    base = recommend_feed(1, catalogue, interactions, [], limit=6)
    mixed = recommend_feed(
        1, catalogue, interactions, [], limit=6,
        collaborative_scores=predictions,
    )
    base_scores = scores_by_id(base)
    mixed_scores = scores_by_id(mixed)

    assert len(mixed) == 6
    assert set(mixed_scores) == set(base_scores)
    assert all(0 <= score <= 1 for score in mixed_scores.values())
    assert mixed_scores["demo_005"] > base_scores["demo_005"]
    assert mixed_scores["demo_004"] < base_scores["demo_004"]
    # Une prediction absente ne doit pas etre interpretee comme un zero.
    assert mixed_scores["demo_006"] == pytest.approx(
        base_scores["demo_006"], abs=1e-5
    )
    assert any("hybride" in item["reason"].lower() for item in mixed)


def test_hybrid_online_cold_start_fallback(catalogue):
    predictions = {
        "user_knn": {"demo_001": 0.1, "demo_003": 0.9},
    }
    base = recommend_feed(1, catalogue, [], ["football"], limit=6)
    mixed = recommend_feed(
        1, catalogue, [], ["football"], limit=6,
        collaborative_scores=predictions,
    )
    assert base == mixed


def test_hybrid_online_invalid_predictions_fallback(catalogue):
    interactions = [
        make_event(vid, "view", days=1, watch_time=30, video_duration=30)
        for vid in ["demo_001", "demo_002", "demo_003"]
    ]
    predictions = {
        "user_knn": {"demo_004": float("nan"), "demo_005": 0.8},
        "item_knn": {"demo_004": 0.5, "demo_005": 0.5},
        "matrix_factorization": {"unknown_video": 0.9},
    }
    base = recommend_feed(1, catalogue, interactions, [], limit=6)
    mixed = recommend_feed(
        1, catalogue, interactions, [], limit=6,
        collaborative_scores=predictions,
    )
    assert scores_by_id(mixed) == pytest.approx(scores_by_id(base), abs=1e-5)
    assert all("hybride" not in item["reason"].lower() for item in mixed)

def test_hybrid_real_models(offline_data):

    from src.models.user_knn import UserKNNModel
    from src.models.item_knn import ItemKNNModel
    from src.models.matrix_factorization import MatrixFactorizationModel

    models = {
        "content_based": ContentBasedModel(),
        "user_knn": UserKNNModel(),
        "item_knn": ItemKNNModel(),
        "matrix_factorization": MatrixFactorizationModel(),
    }

    # Entrainement des quatre modeles
    for model in models.values():
        model.fit(*offline_data)

    # Initialisation du Hybrid
    hybrid = HybridModel(
        models=models,
        weights={
            "content_based": 0.4,
            "user_knn": 0.2,
            "item_knn": 0.2,
            "matrix_factorization": 0.2,
        }
    )

    hybrid.fit(*offline_data)

    # Prediction
    candidates = [12, 22]
    scores = hybrid.score(1, candidates)

    assert len(scores) == 2
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0) & (scores <= 1))

# ==========================================
# 6. RECENCE, INTERACTIONS POSITIVES, TENDANCES
# ==========================================


def test_content_positive_profiles(offline_data):
    train, items, users, videos = offline_data
    train = train.copy()
    # Utilisateur 1 : une interaction football positive et cuisine negative.
    train.loc[1, "video_id"] = 20
    train["is_positive"] = [True, False, True, True]
    model = ContentBasedModel(positive_only=True).fit(train, items, users, videos)
    control = ContentBasedModel().fit(train, items, users, videos)
    assert model.score(1, [12])[0] > control.score(1, [12])[0]
    assert model.score(1, [22])[0] < control.score(1, [22])[0]


def test_content_recent_profile(offline_data):
    train, items, users, videos = offline_data
    train = train.copy()
    train.loc[1, "video_id"] = 20
    train["score"] = [0.9, 0.9, 1.0, 0.8]
    train["timestamp"] = pd.to_datetime([
        "2024-01-01", "2024-01-15", "2024-01-15", "2024-01-15"
    ], utc=True)
    baseline = ContentBasedModel().fit(train, items, users, videos)
    recent = ContentBasedModel(recency_half_life_days=1).fit(train, items, users, videos)
    assert recent.score(1, [22])[0] > baseline.score(1, [22])[0]
    assert recent.score(1, [12])[0] < baseline.score(1, [12])[0]


def test_content_required_recency_columns(offline_data):
    with pytest.raises(ValueError, match="timestamp"):
        ContentBasedModel(recency_half_life_days=1).fit(*offline_data)
    with pytest.raises(ValueError, match="is_positive"):
        ContentBasedModel(positive_only=True).fit(*offline_data)


def test_hybrid_recent_popularity(offline_data):
    from src.recent_popularity import RecentPopularityModel
    train, items, users, videos = offline_data
    train = train.copy()
    train["timestamp"] = pd.to_datetime([
        "2024-01-01", "2024-01-01", "2024-01-10", "2024-01-10"
    ], utc=True)
    recent = RecentPopularityModel().fit(train)
    hybrid = HybridModel({"recent_popularity": recent}).fit(train, items, users, videos)
    for user in [1, 999]:
        np.testing.assert_allclose(hybrid.score(user, [10, 20, 22]), [0, 1, 0])


def test_online_recent_trends(catalogue):
    baseline = scores_by_id(recommend_feed(1, catalogue, [], [], limit=6))
    trends = {v["video_id"]: 0 for v in catalogue}
    trends["demo_005"] = 20
    feed = recommend_feed(1, catalogue, [], [], limit=6, recent_popularity_scores=trends)
    scores = scores_by_id(feed)
    assert scores["demo_005"] > baseline["demo_005"]
    assert scores["demo_006"] < baseline["demo_006"]
    assert any("tendance" in v["reason"].lower() for v in feed)


def test_online_invalid_trends_fallback(catalogue):
    baseline = recommend_feed(1, catalogue, [], ["football"], limit=6)
    trends = {"demo_001": float("nan"), "demo_002": -1, "unknown": 999}
    assert baseline == recommend_feed(1, catalogue, [], ["football"], limit=6,
                                       recent_popularity_scores=trends)


def test_online_configurable_recency(catalogue):
    events = [make_event("demo_001", "like", days=5), make_event("demo_003", "like")]
    default = scores_by_id(recommend_feed(1, catalogue, events, [], limit=6))
    recent = scores_by_id(recommend_feed(1, catalogue, events, [], limit=6, recency_half_life_days=1))
    assert recent["demo_002"] < default["demo_002"]


def test_hybrid_search_grid():
    from src.optimize_content_hybrid import content_grid, hybrid_grid
    configs = content_grid()
    assert any(p["positive_only"] and p["recency_half_life_days"] for p in configs)
    assert any(not p["positive_only"] and p["recency_half_life_days"] is None for p in configs)
    weights = hybrid_grid()
    assert all(sum(w.values()) == pytest.approx(1) for w in weights)
    assert any(w["recent_popularity"] == 0 for w in weights)
    assert any(w["recent_popularity"] == 1 for w in weights)
