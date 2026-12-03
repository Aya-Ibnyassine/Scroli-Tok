"""Tests d'intégration bout-en-bout pour OnlinePredictor, check_retrain_needed et recommend_feed."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from app.online_predictor import OnlinePredictor
from app.recommender import recommend_feed
from src.online_pipeline import (
    build_snapshot,
    check_retrain_needed,
    train_and_publish,
)


def _create_test_db(db_path: Path) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE users (id INTEGER PRIMARY KEY);
            CREATE TABLE videos (
                id INTEGER PRIMARY KEY,
                video_id TEXT UNIQUE NOT NULL,
                title TEXT,
                description TEXT,
                category TEXT,
                tags TEXT,
                duration_seconds REAL
            );
            CREATE TABLE interaction_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                user_id INTEGER NOT NULL,
                video_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                watch_time REAL NOT NULL,
                video_duration REAL NOT NULL,
                watch_ratio REAL NOT NULL,
                timestamp TEXT NOT NULL,
                received_at TEXT NOT NULL
            );
            """
        )
        conn.executemany("INSERT INTO users (id) VALUES (?)", [(1,), (2,), (3,)])
        conn.executemany(
            """
            INSERT INTO videos (id, video_id, title, description, category, tags, duration_seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (1, "demo_1", "Match", "Resume foot", "sport", json.dumps(["foot"]), 20.0),
                (2, "demo_2", "Recette", "Tarte pommes", "cuisine", json.dumps(["dessert"]), 30.0),
                (3, "demo_3", "Code", "Python tips", "tech", json.dumps(["python"]), 25.0),
                (4, "demo_4", "Course", "Marathon", "sport", json.dumps(["running"]), 40.0),
            ],
        )
        initial_events = [
            (str(uuid4()), 1, 1, "view", 18.0, 20.0, 0.90, now, now),
            (str(uuid4()), 1, 2, "view", 6.0, 30.0, 0.20, now, now),
            (str(uuid4()), 1, 3, "replay", 25.0, 25.0, 1.00, now, now),
            (str(uuid4()), 2, 2, "view", 27.0, 30.0, 0.90, now, now),
            (str(uuid4()), 2, 4, "skip", 4.0, 40.0, 0.10, now, now),
        ]
        conn.executemany(
            """
            INSERT INTO interaction_events
            (event_id, user_id, video_id, event_type, watch_time, video_duration, watch_ratio, timestamp, received_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            initial_events,
        )


def test_retrain_threshold_and_online_predictor_flow(tmp_path: Path):
    db_path = tmp_path / "scrolitok_test.db"
    data_dir = tmp_path / "data_online"
    models_dir = tmp_path / "models_online"
    _create_test_db(db_path)

    predictor = OnlinePredictor(data_dir=data_dir, models_dir=models_dir)
    candidates = ["demo_1", "demo_2", "demo_3", "demo_4"]

    # 1. Démarrage à froid : aucun CURRENT.json -> None
    assert predictor.predict(user_id=1, candidate_video_ids=candidates) is None

    # 2. Premier snapshot : déclenchement autorisé et entraînement des 3 vrais modèles
    snap1 = build_snapshot(db_path)
    decision1 = check_retrain_needed(snap1, data_dir=data_dir, models_dir=models_dir)
    assert decision1["should_retrain"] is True

    published = train_and_publish(
        snap1,
        data_dir=data_dir,
        models_dir=models_dir,
    )
    assert published["status"] == "published"

    # 3. Sans nouvelles interactions : réentraînement ignoré
    decision2 = check_retrain_needed(snap1, data_dir=data_dir, models_dir=models_dir)
    assert decision2["should_retrain"] is False

    # 4. Prédictions Online chargées depuis CURRENT.json
    scores = predictor.predict(user_id=1, candidate_video_ids=candidates + ["demo_999"])
    assert scores is not None
    assert set(scores.keys()) == {"user_knn", "item_knn", "matrix_factorization"}
    assert "demo_999" not in scores["user_knn"]
    assert predictor.info()["generation_id"] == published["generation_id"]

    # 5. Utilisateur inconnu (cold-start) -> None
    assert predictor.predict(user_id=999, candidate_video_ids=candidates) is None

    # 6. Fusion hybride complète avec recommend_feed
    catalogue = snap1.items.to_dict(orient="records")
    feed = recommend_feed(
        user_id=1,
        catalogue=catalogue,
        interactions=[],
        interests=["sport"],
        limit=4,
        collaborative_scores=scores,
    )
    assert len(feed) == 4
    assert all("video_id" in item and "score" in item for item in feed)

    # 7. Ajout de 5 nouvelles interactions -> réentraînement de nouveau autorisé
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO interaction_events
            (event_id, user_id, video_id, event_type, watch_time, video_duration, watch_ratio, timestamp, received_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (str(uuid4()), 3, 1, "view", 15.0, 20.0, 0.75, now, now),
                (str(uuid4()), 3, 2, "view", 20.0, 30.0, 0.66, now, now),
                (str(uuid4()), 3, 3, "view", 10.0, 25.0, 0.40, now, now),
                (str(uuid4()), 3, 4, "replay", 40.0, 40.0, 1.00, now, now),
                (str(uuid4()), 2, 1, "view", 19.0, 20.0, 0.95, now, now),
            ],
        )

    snap2 = build_snapshot(db_path)
    decision3 = check_retrain_needed(snap2, data_dir=data_dir, models_dir=models_dir)
    assert decision3["should_retrain"] is True