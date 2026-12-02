"""Tests de l'extraction et des matrices Online (aucune base réelle)."""
import json
import sqlite3
from contextlib import closing
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr, load_npz

from src.online_pipeline import build_snapshot, build_matrices, save_snapshot


@pytest.fixture
def snapshot(tmp_path):
    db = tmp_path / "test.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE users (id INTEGER PRIMARY KEY);
            CREATE TABLE videos (id INTEGER PRIMARY KEY, video_id TEXT, title TEXT,
                description TEXT, category TEXT, tags TEXT, duration_seconds REAL);
            CREATE TABLE interaction_events (id INTEGER PRIMARY KEY, event_id TEXT,
                user_id INTEGER, video_id INTEGER, event_type TEXT, watch_time REAL,
                video_duration REAL, watch_ratio REAL, timestamp TEXT, received_at TEXT);
            INSERT INTO users VALUES (1), (5), (12);
            INSERT INTO videos VALUES
                (4, 'demo_002', 'A', '', 'Sport', '["sport"]', 30),
                (7, 'demo_005', 'B', '', 'Music', '[]', 30),
                (9, 'demo_010', 'C', '', 'Sport', '[]', 30);
        """)
        events = [(1, 4, "view", 30), (1, 4, "replay", 60),
                  (1, 7, "skip", 0), (5, 7, "view", 30),
                  (12, 9, "like", 0)]
        for user, video, kind, watch in events:
            conn.execute("""INSERT INTO interaction_events VALUES
                (NULL, ?, ?, ?, ?, ?, 30, ?, ?, ?)""",
                (str(uuid4()), user, video, kind, watch, watch / 30,
                 "2026-12-01T12:00:00", "2026-12-01T12:00:00"))
        conn.commit()
    return build_snapshot(db)


def test_csr_scores_and_mask(snapshot):
    matrices = build_matrices(snapshot)
    assert isspmatrix_csr(matrices.scores)
    assert isspmatrix_csr(matrices.observed)
    assert matrices.scores.shape == matrices.observed.shape == (3, 3)
    assert matrices.scores.dtype == np.float32
    assert matrices.observed.dtype == np.bool_
    assert matrices.scores[0, 0] == pytest.approx((0.5 + 2 / 3) / 2)
    assert matrices.scores[0, 1] == matrices.scores[0, 2] == 0
    assert bool(matrices.observed[0, 1]) is True
    assert bool(matrices.observed[0, 2]) is False
    assert matrices.scores.nnz == 2
    assert matrices.observed.nnz == 3
    assert matrices.observed[2].nnz == 0  # like seul : pas de visionnage
    assert matrices.observed[:, 2].nnz == 0  # item non observé
    assert snapshot.user_ids.tolist() == [1, 5, 12]
    assert snapshot.video_ids.tolist() == ["demo_002", "demo_005", "demo_010"]


def test_empty_interactions(snapshot):
    snapshot.interactions = snapshot.interactions.iloc[:0]
    matrices = build_matrices(snapshot)
    assert matrices.scores.shape == matrices.observed.shape == (3, 3)
    assert matrices.scores.nnz == matrices.observed.nnz == 0


def test_empty_catalogue_and_users(snapshot):
    snapshot.interactions = snapshot.interactions.iloc[:0]
    snapshot.items = snapshot.items.iloc[:0]
    snapshot.user_ids = snapshot.user_ids[:0]
    snapshot.video_ids = snapshot.video_ids[:0]
    matrices = build_matrices(snapshot)
    assert matrices.scores.shape == matrices.observed.shape == (0, 0)


def test_unknown_id(snapshot):
    snapshot.interactions.loc[0, "video_id"] = "demo_999"
    with pytest.raises(ValueError, match="absent"):
        build_matrices(snapshot)


def test_duplicate_pair(snapshot):
    snapshot.interactions = pd.concat([snapshot.interactions, snapshot.interactions.iloc[:1]])
    with pytest.raises(ValueError, match="agrégé"):
        build_matrices(snapshot)


@pytest.mark.parametrize("score", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_score(snapshot, score):
    snapshot.interactions.loc[0, "score"] = score
    with pytest.raises(ValueError, match="Scores invalides"):
        build_matrices(snapshot)


def test_generation_roundtrip(snapshot, tmp_path):
    pytest.importorskip("pyarrow")
    root = tmp_path / "online"
    generation = save_snapshot(snapshot, root)
    assert generation.parent == root / "generations"
    assert {p.name for p in generation.iterdir()} == {
        "interactions.parquet", "items.parquet", "user_video_matrix.npz",
        "observed_matrix.npz", "user_ids.npy", "video_ids.npy", "metadata.json"
    }
    scores = load_npz(generation / "user_video_matrix.npz")
    observed = load_npz(generation / "observed_matrix.npz")
    assert scores.shape == observed.shape == (3, 3)
    assert scores.nnz == 2 and observed.nnz == 3
    assert bool(observed[0, 1]) and scores[0, 1] == 0
    assert not bool(observed[0, 2])
    assert np.array_equal(np.load(generation / "user_ids.npy", allow_pickle=False), snapshot.user_ids)
    assert np.array_equal(np.load(generation / "video_ids.npy", allow_pickle=False), snapshot.video_ids)
    assert pd.read_parquet(generation / "interactions.parquet").shape[0] == 3
    assert pd.read_parquet(generation / "items.parquet")["video_id"].tolist() == snapshot.video_ids.tolist()
    metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["generation_id"] == generation.name
    assert metadata["observed_zero_scores"] == 1
    assert metadata["status"] == "data_ready"
    assert not (root / "CURRENT.json").exists()


def test_failed_save_cleans_staging(snapshot, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("Ecriture impossible")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail)
    root = tmp_path / "online"
    with pytest.raises(OSError, match="Ecriture impossible"):
        save_snapshot(snapshot, root)
    assert list((root / "generations").iterdir()) == []


# Étape 3 : tests de l'orchestration, indépendants des algorithmes de Farah.
from src.online_pipeline import (
    MODEL_NAMES, prediction_probe, training_readiness, train_models, train_candidate,
)


class FakeCollaborativeModel:
    """Double de test, jamais utilisé par la commande d'entraînement réelle."""
    def fit(self, train, items, user_ids, video_ids):
        assert train.duplicated(["user_id", "video_id"]).sum() == 0
        assert (train["score"] == 0).any()  # zéro observé transmis à fit
        assert video_ids.dtype.kind == "U"
        assert set(train["user_id"]) <= set(user_ids)
        self.mean = float(train["score"].mean())
        self.video_ids = video_ids.copy()

    def score(self, user_id, candidate_ids):
        return np.full(len(candidate_ids), self.mean, dtype=np.float64)

    def save(self, path):
        # Format de test simple ; les vrais modèles utilisent leur propre save/load.
        from pathlib import Path
        Path(path).write_text(json.dumps({"mean": self.mean}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        from pathlib import Path
        model = cls()
        model.mean = json.loads(Path(path).read_text(encoding="utf-8"))["mean"]
        return model


class InvalidScoresModel(FakeCollaborativeModel):
    def score(self, user_id, candidate_ids):
        return np.full(len(candidate_ids), np.nan)


class InvalidShapeModel(FakeCollaborativeModel):
    def score(self, user_id, candidate_ids):
        return np.zeros((len(candidate_ids), 1))


class BrokenTrainingModel(FakeCollaborativeModel):
    def fit(self, train, items, user_ids, video_ids):
        raise RuntimeError("Entraînement simulé en échec")


class InvalidReloadModel(FakeCollaborativeModel):
    @classmethod
    def load(cls, path):
        model = super().load(path)
        model.mean += 0.5
        return model


@pytest.fixture
def trainable_snapshot(snapshot):
    # Quatrième couple observé, uniquement dans le fixture de test.
    row = snapshot.interactions.iloc[[0]].copy()
    row["user_id"] = 5
    snapshot.interactions = pd.concat([snapshot.interactions, row], ignore_index=True)
    return snapshot


@pytest.fixture
def model_classes():
    return {name: FakeCollaborativeModel for name in MODEL_NAMES}


def test_training_insufficient_data(snapshot, tmp_path):
    result = train_candidate(snapshot, tmp_path / "data", tmp_path / "models")
    assert result["status"] == "insufficient_data"
    assert result["observed_pairs"] == 3
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "models").exists()


def test_training_readiness(trainable_snapshot):
    assert training_readiness(trainable_snapshot)["ready"] is True
    trainable_snapshot.interactions["score"] = 0.0
    result = training_readiness(trainable_snapshot)
    assert not result["ready"]
    assert result["positive_pairs"] == 0


def test_train_models_candidate(trainable_snapshot, tmp_path, model_classes):
    generation_id = "20261202T120000Z-" + uuid4().hex
    root = tmp_path / "models"
    root.mkdir()
    (root / "CURRENT.json").write_text("previous-generation", encoding="utf-8")
    generation = train_models(trainable_snapshot, generation_id, root, model_classes)
    assert generation.name == generation_id
    metadata = json.loads((generation / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "candidate_ready"
    assert metadata["matrix_shape"] == [3, 3]
    assert set(metadata["models"]) == set(MODEL_NAMES)
    for name in MODEL_NAMES:
        assert (generation / f"{name}.joblib").is_file()
    assert (root / "CURRENT.json").read_text(encoding="utf-8") == "previous-generation"


@pytest.mark.parametrize("bad_model,expected_error", [
    (BrokenTrainingModel, RuntimeError),
    (InvalidScoresModel, ValueError),
    (InvalidShapeModel, ValueError),
    (InvalidReloadModel, ValueError),
])
def test_failed_training_keeps_previous_generation(trainable_snapshot, tmp_path,
                                                    model_classes, bad_model, expected_error):
    root = tmp_path / "models"
    root.mkdir()
    current = root / "CURRENT.json"
    current.write_text("previous-generation", encoding="utf-8")
    model_classes["matrix_factorization"] = bad_model
    generation_id = "20261202T120000Z-" + uuid4().hex
    with pytest.raises(expected_error):
        train_models(trainable_snapshot, generation_id, root, model_classes)
    assert current.read_text(encoding="utf-8") == "previous-generation"
    assert list((root / "generations").iterdir()) == []


def test_candidate_data_and_model_alignment(trainable_snapshot, tmp_path, model_classes):
    pytest.importorskip("pyarrow")
    result = train_candidate(trainable_snapshot, tmp_path / "data", tmp_path / "models", model_classes)
    from pathlib import Path
    data_dir = Path(result["data_generation"])
    models_dir = Path(result["model_generation"])
    assert data_dir.name == models_dir.name == result["generation_id"]
    assert result["active"] is False
    data_meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    model_meta = json.loads((models_dir / "metadata.json").read_text(encoding="utf-8"))
    assert model_meta["data_generation_id"] == data_meta["generation_id"]
    assert model_meta["matrix_shape"] == data_meta["matrix_shape"]
    assert not (tmp_path / "models" / "CURRENT.json").exists()
