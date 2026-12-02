"""ScroliTok — étape 1 : lecture SQLite et préparation Online, sans écriture."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pandas as pd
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


def main():
    parser = argparse.ArgumentParser(description="Inspection des données Online ScroliTok")
    parser.add_argument("--inspect", action="store_true", required=True)
    parser.add_argument("--db", type=Path, help="Base SQLite alternative, pour les tests")
    args = parser.parse_args()
    snapshot = build_snapshot(args.db if args.db is not None else database_path())
    # Afficher uniquement les statistiques, pas les identifiants ni l'historique.
    print(json.dumps(snapshot.metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
