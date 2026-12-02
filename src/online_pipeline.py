"""ScroliTok — étape 2 : préparation Online et sauvegarde des matrices (sans entraînement)."""

import argparse
import shutil
import tempfile
from datetime import datetime, timezone
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from dotenv import load_dotenv
from sqlalchemy.engine import make_url
import os

ROOT = Path(__file__).resolve().parents[1]
WATCH_EVENTS = ("view", "skip", "replay")


@dataclass
class OnlineSnapshot:
    interactions: pd.DataFrame
    items: pd.DataFrame
    user_ids: np.ndarray
    video_ids: np.ndarray
    metadata: dict


def database_path() -> Path:
    """Même DATABASE_URL que FastAPI ; chemin relatif à la racine du dépôt."""
    load_dotenv(ROOT / ".env")
    url = make_url(os.getenv("DATABASE_URL", "sqlite:///./scrolitok.db"))
    if (url.get_backend_name() != "sqlite" or not url.database
            or url.database == ":memory:" or url.query):
        raise ValueError("Le pipeline exige une base SQLite locale sur disque")
    path = Path(url.database)
    return (ROOT / path).resolve()


def read_snapshot(path: Path):
    """Une transaction de lecture cohérente, fermée avant le preprocessing."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Base SQLite introuvable : {path}")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as conn:
        conn.execute("BEGIN")
        try:
            user_ids = [row[0] for row in conn.execute(
                "SELECT id FROM users ORDER BY id"
            )]
            items = pd.read_sql_query("""
                SELECT video_id, title, description, category, tags, duration_seconds
                FROM videos ORDER BY video_id
            """, conn)
            events = pd.read_sql_query("""
                SELECT e.id AS event_row_id, e.event_id, e.user_id,
                       v.video_id AS video_id, e.event_type,
                       e.watch_time, e.video_duration, e.watch_ratio AS stored_ratio,
                       e.timestamp, e.received_at
                FROM interaction_events AS e
                LEFT JOIN videos AS v ON e.video_id = v.id
                WHERE e.event_type IN (?, ?, ?)
                ORDER BY e.id
            """, conn, params=WATCH_EVENTS)
        finally:
            conn.rollback()  # termine la transaction de lecture
    return user_ids, items, events


def valid_public_id(value):
    return isinstance(value, str) and len(value) <= 50 and re.fullmatch(r"demo_\d+", value) is not None


def valid_uuid(value):
    try:
        return isinstance(value, str) and str(UUID(value)) == value.lower()
    except (ValueError, TypeError, AttributeError):
        return False


def prepare_items(items: pd.DataFrame) -> pd.DataFrame:
    items = items.copy()
    durations = pd.to_numeric(items["duration_seconds"], errors="coerce")
    if (not items["video_id"].map(valid_public_id).all()
            or items["video_id"].duplicated().any()
            or not (np.isfinite(durations) & (durations > 0)).all()
            or not items["category"].map(lambda x: isinstance(x, str) and bool(x.strip())).all()):
        raise ValueError("Catalogue incompatible : identifiant, categorie ou duree invalide")
    items["duration_seconds"] = durations.astype("float64")
    items["description"] = items["description"].fillna("").astype(str)
    items["categories"] = items["category"].map(lambda x: [x])

    def parse_tags(value):
        tags = json.loads(value) if isinstance(value, str) else value
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError("Tags invalides dans le catalogue")
        return tags

    items["tags"] = items["tags"].map(parse_tags)
    return items


def prepare_interactions(events: pd.DataFrame, user_ids, video_ids):
    """Un score par couple observé ; les événements invalides sont comptés."""
    events = events.copy()
    for col in ("watch_time", "video_duration", "stored_ratio"):
        events[col] = pd.to_numeric(events[col], errors="coerce").astype("float64")
    # SQLite contient des datetimes UTC naïfs ; pandas les localise en UTC.
    events["timestamp"] = pd.to_datetime(events["timestamp"].map(
        lambda x: pd.to_datetime(x, utc=True, errors="coerce")
    ), utc=True, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = events["watch_time"] / events["video_duration"]
    valid = (
        events["user_id"].isin(user_ids)
        & events["video_id"].isin(video_ids)
        & events["event_id"].map(valid_uuid)
        & ~events["event_id"].duplicated(keep=False)
        & events["event_type"].isin(WATCH_EVENTS)
        & np.isfinite(events["watch_time"])
        & events["watch_time"].between(0, 86400)
        & np.isfinite(events["video_duration"])
        & (events["video_duration"] > 0)
        & np.isfinite(ratio)
        & events["timestamp"].notna()
    ).astype(bool)
    clean = events.loc[valid].copy()
    clean["watch_ratio"] = ratio.loc[valid]
    # On recalcule le ratio avec la durée historique, et non le catalogue actuel.
    mismatch_count = int((~np.isclose(
        clean["watch_ratio"], clean["stored_ratio"], rtol=1e-6, atol=1e-8
    )).sum())
    clean["score"] = clean["watch_ratio"] / (1 + clean["watch_ratio"])
    clean["user_id"] = clean["user_id"].astype("int64")
    clean["video_id"] = clean["video_id"].astype(str)
    interactions = clean.groupby(["user_id", "video_id"], as_index=False, sort=True).agg(
        score=("score", "mean"),
        watch_ratio=("watch_ratio", "mean"),
        watch_time_total_seconds=("watch_time", "sum"),
        n_events=("event_row_id", "size"),
        timestamp=("timestamp", "max"),
    )
    stats = {
        "watch_events_total": len(events),
        "valid_watch_events": len(clean),
        "invalid_watch_events": len(events) - len(clean),
        "stored_ratio_mismatches": mismatch_count,
        "observed_pairs": len(interactions),
        "active_users": int(interactions["user_id"].nunique()),
        "observed_videos": int(interactions["video_id"].nunique()),
    }
    return interactions, stats


def build_snapshot(path: Path) -> OnlineSnapshot:
    user_ids, items, events = read_snapshot(path)
    if not all(isinstance(uid, int) and uid > 0 for uid in user_ids):
        raise ValueError("Identifiant utilisateur SQLite invalide")
    user_ids = np.asarray(user_ids, dtype=np.int64)
    items = prepare_items(items)
    # Unicode NumPy (pas de dtype object/pickle), ordre lexicographique stable.
    video_ids = items["video_id"].to_numpy(dtype=str)
    interactions, stats = prepare_interactions(events, user_ids, video_ids)
    stats.update({
        "total_users": len(user_ids),
        "total_videos": len(video_ids),
        "last_watch_event_id": int(events["event_row_id"].max()) if len(events) else 0,
        "aggregation": "mean_of_event_scores",
        "duration_unit": "seconds",
    })
    return OnlineSnapshot(interactions, items, user_ids, video_ids, stats)



@dataclass
class OnlineMatrices:
    scores: csr_matrix
    observed: csr_matrix


def build_matrices(snapshot: OnlineSnapshot) -> OnlineMatrices:
    """Construire deux CSR alignées sur les identifiants, sans matrice dense."""
    user_ids = snapshot.user_ids
    video_ids = snapshot.video_ids
    if user_ids.ndim != 1 or video_ids.ndim != 1:
        raise ValueError("Les tableaux d'identifiants doivent être unidimensionnels")
    if user_ids.dtype.kind not in "iu" or (user_ids <= 0).any():
        raise ValueError("Identifiants utilisateur invalides")
    if video_ids.dtype.kind != "U" or not all(map(valid_public_id, video_ids)):
        raise ValueError("Identifiants vidéo invalides : Unicode demo_XXX attendu")
    users = pd.Index(user_ids)
    videos = pd.Index(video_ids)
    if not users.is_unique or not videos.is_unique:
        raise ValueError("Identifiants dupliqués")

    train = snapshot.interactions
    if train.duplicated(["user_id", "video_id"]).any():
        raise ValueError("Un seul score agrégé par couple utilisateur-vidéo")
    rows = users.get_indexer(train["user_id"])
    cols = videos.get_indexer(train["video_id"])
    if (rows < 0).any() or (cols < 0).any():
        raise ValueError("Interaction avec identifiant absent des mappings")
    values = train["score"].to_numpy(dtype=np.float64)
    if not (np.isfinite(values) & (values >= 0) & (values <= 1)).all():
        raise ValueError("Scores invalides : nombres finis dans [0, 1] attendus")

    shape = (len(user_ids), len(video_ids))
    scores = csr_matrix((values.astype(np.float32), (rows, cols)), shape=shape)
    observed = csr_matrix((np.ones(len(values), dtype=np.bool_), (rows, cols)), shape=shape)
    # Les zéros observés sont conservés par le masque, pas par le stockage des scores.
    scores.eliminate_zeros()
    scores.sort_indices()
    observed.sort_indices()
    if observed.nnz != len(train):
        raise RuntimeError("Nombre de couples observés incohérent")
    return OnlineMatrices(scores=scores, observed=observed)


def save_snapshot(snapshot: OnlineSnapshot, data_dir: Path | None = None) -> Path:
    """Sauvegarder un snapshot complet, sans publier de modèle actif.

    La génération est immuable après écriture. Le futur pipeline d'entraînement
    publiera CURRENT.json uniquement après validation de tous les modèles.
    """
    matrices = build_matrices(snapshot)
    if snapshot.items["video_id"].tolist() != snapshot.video_ids.tolist():
        raise ValueError("Ordre des items incompatible avec video_ids")
    root = Path(data_dir) if data_dir is not None else ROOT / "data" / "online"
    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    generation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex
    final_dir = generations / generation_id
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=generations))
    n_users, n_videos = matrices.scores.shape
    metadata = {
        **snapshot.metadata,
        "schema_version": 1,
        "generation_id": generation_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "data_ready",
        "matrix_shape": [n_users, n_videos],
        "score_dtype": str(matrices.scores.dtype),
        "observed_dtype": str(matrices.observed.dtype),
        "nonzero_scores": int(matrices.scores.nnz),
        "observed_pairs": int(matrices.observed.nnz),
        "observed_zero_scores": int(matrices.observed.nnz - matrices.scores.nnz),
        "observed_density": float(matrices.observed.nnz / (n_users * n_videos)) if n_users and n_videos else 0.0,
    }
    try:
        snapshot.interactions.to_parquet(staging / "interactions.parquet", index=False, engine="pyarrow")
        snapshot.items.to_parquet(staging / "items.parquet", index=False, engine="pyarrow")
        save_npz(staging / "user_video_matrix.npz", matrices.scores, compressed=True)
        save_npz(staging / "observed_matrix.npz", matrices.observed, compressed=True)
        np.save(staging / "user_ids.npy", snapshot.user_ids, allow_pickle=False)
        np.save(staging / "video_ids.npy", snapshot.video_ids, allow_pickle=False)
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        # Renommage sur le même système de fichiers : le dossier final n'apparaît
        # qu'une fois tous les fichiers écrits. Aucun CURRENT.json n'est modifié.
        staging.rename(final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final_dir


def main():
    parser = argparse.ArgumentParser(description="Préparation des données Online ScroliTok")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--inspect", action="store_true", help="Inspecter sans écrire")
    modes.add_argument("--build-matrices", action="store_true", help="Créer une génération de données")
    parser.add_argument("--db", type=Path, help="Base SQLite alternative, pour les tests")
    args = parser.parse_args()
    snapshot = build_snapshot(args.db if args.db is not None else database_path())
    if args.inspect:
        print(json.dumps(snapshot.metadata, indent=2, ensure_ascii=False))
    else:
        generation = save_snapshot(snapshot)
        print(f"Generation de donnees creee : {generation}")
        print((generation / "metadata.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
