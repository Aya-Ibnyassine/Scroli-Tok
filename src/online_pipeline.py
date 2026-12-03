"""ScroliTok — préparation, entraînement et publication atomique Online."""

import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy.sparse import csr_matrix, load_npz, save_npz
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
WATCH_EVENTS = ("view", "skip", "replay")
ONLINE_CONFIG_PATH = ROOT / "artifacts" / "config" / "recommendation_config.json"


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

    La génération est immuable après écriture. Le pipeline d'entraînement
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


MIN_ACTIVE_USERS = 2
MIN_OBSERVED_VIDEOS = 2
MIN_OBSERVED_PAIRS = 4
MIN_NEW_WATCH_EVENTS = 5
MODEL_NAMES = ("user_knn", "item_knn", "matrix_factorization")


def training_readiness(snapshot: OnlineSnapshot) -> dict:
    """Seuils absolus de démonstration avant tout entraînement."""
    matrices = build_matrices(snapshot)
    train = snapshot.interactions
    counts = {
        "active_users": int(train["user_id"].nunique()),
        "observed_videos": int(train["video_id"].nunique()),
        "observed_pairs": int(matrices.observed.nnz),
        "positive_pairs": int(matrices.scores.nnz),
    }
    reasons = []
    for key, minimum in (("active_users", MIN_ACTIVE_USERS),
                         ("observed_videos", MIN_OBSERVED_VIDEOS),
                         ("observed_pairs", MIN_OBSERVED_PAIRS),
                         ("positive_pairs", 1)):
        if counts[key] < minimum:
            reasons.append(f"{key}: {counts[key]} < {minimum}")
    return {**counts, "ready": not reasons, "reasons": reasons}


def check_retrain_needed(
    snapshot: OnlineSnapshot,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    min_new_events: int = MIN_NEW_WATCH_EVENTS,
) -> dict:
    """Vérifie si suffisamment de nouvelles interactions existent depuis CURRENT.json."""
    readiness = training_readiness(snapshot)
    if not readiness["ready"]:
        return {"should_retrain": False, "reason": "insufficient_data", **readiness}

    try:
        active = current_status(data_dir, models_dir)
    except Exception:
        return {"should_retrain": True, "reason": "no_valid_active_generation", **readiness}

    if active.get("status") != "active":
        return {"should_retrain": True, "reason": "first_publication", **readiness}

    prev_valid = int(active.get("valid_watch_events", 0))
    prev_last_id = int(active.get("last_watch_event_id", 0))
    curr_valid = int(snapshot.metadata.get("valid_watch_events", 0))
    curr_last_id = int(snapshot.metadata.get("last_watch_event_id", 0))

    new_events = max(0, curr_valid - prev_valid)
    if curr_last_id <= prev_last_id or new_events < min_new_events:
        return {
            "should_retrain": False,
            "reason": f"insufficient_new_events ({new_events} < {min_new_events})",
            "new_valid_events": new_events,
            "active_generation_id": active.get("generation_id"),
            **readiness,
        }

    return {
        "should_retrain": True,
        "reason": "new_events_threshold_reached",
        "new_valid_events": new_events,
        "active_generation_id": active.get("generation_id"),
        **readiness,
    }


def load_online_model_params(
    config_path: Path | None = None,
) -> tuple[dict[str, dict], dict]:
    """Charge les hyperparamètres validés depuis recommendation_config.json.

    Retourne des dictionnaires vides (constructeurs par défaut) si le fichier
    est absent, encore en brouillon (ready_for_online=false) ou non autorisé.
    """
    default_params = {name: {} for name in MODEL_NAMES}
    path = Path(config_path) if config_path is not None else ONLINE_CONFIG_PATH

    if not path.is_file():
        return default_params, {
            "hyperparameter_policy": "model_constructor_defaults",
            "config_status": "not_found",
        }

    cfg = read_metadata(path)
    policy = cfg.get("online_policy") or {}
    forbidden_offline_reuse = any(
        policy.get(flag) is True
        for flag in (
            "reuse_offline_user_ids",
            "reuse_offline_video_ids",
            "reuse_offline_matrices",
            "reuse_offline_latent_factors",
        )
    )
    if forbidden_offline_reuse:
        raise ValueError("Configuration rejetée : réutilisation d'artefacts KuaiRec interdite")

    if cfg.get("ready_for_online") is not True or policy.get("reuse_offline_parameters") is not True:
        return default_params, {
            "hyperparameter_policy": "model_constructor_defaults",
            "config_status": "not_ready",
        }

    models_cfg = cfg.get("models") or {}
    extracted: dict[str, dict] = {}
    for name in MODEL_NAMES:
        entry = models_cfg.get(name) or {}
        params = entry.get("parameters")
        if entry.get("evaluated") is True and isinstance(params, dict):
            extracted[name] = dict(params)
        else:
            extracted[name] = {}

    return extracted, {
        "hyperparameter_policy": "offline_config",
        "config_status": "applied",
        "config_sha256": sha256_file(path),
    }


def _filter_init_params(cls, raw_params: dict) -> dict:
    """Ne conserve que les arguments acceptés par cls.__init__."""
    if not raw_params:
        return {}
    sig = inspect.signature(cls.__init__)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_kwargs:
        return dict(raw_params)
    valid_names = {
        name for name, p in sig.parameters.items()
        if name != "self" and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    return {k: v for k, v in raw_params.items() if k in valid_names}


def load_model_classes():
    """Imports différés : --inspect et --build-matrices restent autonomes."""
    from src.models.user_knn import UserKNNModel
    from src.models.item_knn import ItemKNNModel
    from src.models.matrix_factorization import MatrixFactorizationModel
    return {
        "user_knn": UserKNNModel,
        "item_knn": ItemKNNModel,
        "matrix_factorization": MatrixFactorizationModel,
    }


def prediction_probe(model, snapshot: OnlineSnapshot) -> list[np.ndarray]:
    """Contrôle technique borné, pas une mesure de qualité ML."""
    train = snapshot.interactions
    observed_items = train["video_id"].drop_duplicates().tolist()[:5]
    candidate_list = list(dict.fromkeys(observed_items + snapshot.video_ids[:5].tolist()))
    known_items = set(snapshot.video_ids.tolist())
    i = 0
    while f"demo_{i}" in known_items:
        i += 1
    candidate_list.append(f"demo_{i}")
    candidate_ids = np.asarray(candidate_list, dtype=str)
    users = train["user_id"].drop_duplicates().tolist()[:2]
    known_active = set(train["user_id"].tolist())
    cold_user = next((int(u) for u in snapshot.user_ids if u not in known_active), None)
    if cold_user is not None:
        users.append(cold_user)
    users.append(0)
    outputs = []
    for uid in users:
        values = model.score(int(uid), candidate_ids.copy())
        if not isinstance(values, np.ndarray) or values.shape != (len(candidate_ids),):
            raise ValueError("score() doit retourner un ndarray 1D aligné sur candidate_ids")
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError("score() a retourné des scores non numériques ou non finis")
        outputs.append(values.astype(np.float64, copy=True))
    return outputs


def train_models(snapshot: OnlineSnapshot, generation_id: str,
                 models_dir: Path | None = None, model_classes=None, *,
                 data_generation: Path | None = None,
                 config_path: Path | None = None) -> Path:
    """Entraîner/sauvegarder les 3 candidats. Ne modifie JAMAIS CURRENT.json."""
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{32}", generation_id):
        raise ValueError("Identifiant de génération invalide")
    readiness = training_readiness(snapshot)
    if not readiness["ready"]:
        raise ValueError("Données insuffisantes : " + "; ".join(readiness["reasons"]))
    classes = load_model_classes() if model_classes is None else model_classes
    if set(classes) != set(MODEL_NAMES):
        raise ValueError("Les trois modèles collaboratifs sont obligatoires")
    model_params_map, config_info = load_online_model_params(config_path)
    data_files = None
    if data_generation is not None:
        data_generation = Path(data_generation)
        if data_generation.name != generation_id:
            raise ValueError("Identifiant de génération des données incompatible")
        data_files = file_manifest(data_generation, DATA_FILES)
    from threadpoolctl import threadpool_limits
    root = Path(models_dir) if models_dir is not None else ROOT / "artifacts" / "models" / "online"
    generations = root / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    final_dir = generations / generation_id
    if final_dir.exists():
        raise FileExistsError(f"Génération déjà existante : {generation_id}")
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=generations))
    records = {}
    try:
        with threadpool_limits(limits=1):
            for name in MODEL_NAMES:
                cls = classes[name]
                applied_params = _filter_init_params(cls, model_params_map.get(name, {}))
                print(f"Entraînement : {name}", flush=True)
                model = cls(**applied_params)
                started = perf_counter()
                model.fit(snapshot.interactions.copy(deep=True), snapshot.items.copy(deep=True),
                          snapshot.user_ids.copy(), snapshot.video_ids.copy())
                training_seconds = perf_counter() - started
                before = prediction_probe(model, snapshot)
                path = staging / f"{name}.joblib"
                model.save(str(path))
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Artefact manquant ou vide : {name}")
                loaded = cls.load(str(path))
                if not isinstance(loaded, cls):
                    raise TypeError(f"load() doit restituer une instance de {cls.__name__}")
                after = prediction_probe(loaded, snapshot)
                for left, right in zip(before, after):
                    if not np.allclose(left, right, rtol=1e-6, atol=1e-8):
                        raise ValueError(f"Scores différents après rechargement : {name}")
                records[name] = {
                    "file": path.name, "class": cls.__name__,
                    "parameters": applied_params,
                    "training_seconds": round(training_seconds, 6),
                    "size_bytes": path.stat().st_size,
                    "validation": "finite_scores_and_reload_ok",
                }
                del model, loaded, before, after
        metadata = {
            "schema_version": 1, "generation_id": generation_id,
            "data_generation_id": generation_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "candidate_ready", "training_scope": "online",
            "matrix_shape": [len(snapshot.user_ids), len(snapshot.video_ids)],
            "aggregation": snapshot.metadata.get("aggregation", "mean_of_event_scores"),
            "readiness": readiness, "models": records,
            "hyperparameter_policy": config_info["hyperparameter_policy"],
            "config_info": config_info,
        }
        if data_files is not None:
            verify_manifest(data_generation, data_files, DATA_FILES)
            metadata.update({"publication_schema_version": 1, "data_files": data_files,
                             "model_files": file_manifest(staging, MODEL_FILES)})
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(final_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final_dir


def train_candidate(snapshot: OnlineSnapshot, data_dir: Path | None = None,
                    models_dir: Path | None = None, model_classes=None, *,
                    config_path: Path | None = None):
    """Générer données et modèles associés. Pas de publication active à cette étape."""
    readiness = training_readiness(snapshot)
    if not readiness["ready"]:
        return {"status": "insufficient_data", **readiness}
    classes = load_model_classes() if model_classes is None else model_classes
    data_generation = save_snapshot(snapshot, data_dir)
    model_generation = train_models(snapshot, data_generation.name, models_dir, classes,
                                    data_generation=data_generation,
                                    config_path=config_path)
    return {
        "status": "candidate_ready", "generation_id": data_generation.name,
        "data_generation": str(data_generation), "model_generation": str(model_generation),
        "active": False,
    }


DATA_FILES = ("interactions.parquet", "items.parquet", "user_video_matrix.npz",
              "observed_matrix.npz", "user_ids.npy", "video_ids.npy", "metadata.json")
MODEL_FILES = tuple(f"{name}.joblib" for name in MODEL_NAMES)
GENERATION_PATTERN = r"\d{8}T\d{6}Z-[0-9a-f]{32}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(directory: Path, names) -> dict:
    result = {}
    for name in names:
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Artefact absent, vide ou lien symbolique : {path}")
        result[name] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def verify_manifest(directory: Path, expected: dict, names):
    if not isinstance(expected, dict) or set(expected) != set(names):
        raise ValueError("Manifest incomplet ou incompatible (recréer une génération avec l'étape 4)")
    if file_manifest(directory, names) != expected:
        raise ValueError(f"Intégrité des artefacts invalide : {directory}")


def read_metadata(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Lien symbolique non autorisé : {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Métadonnées invalides : {path}")
    return value


def generation_paths(generation_id, data_dir=None, models_dir=None):
    if not isinstance(generation_id, str) or not re.fullmatch(GENERATION_PATTERN, generation_id):
        raise ValueError("Identifiant de génération invalide")
    data_root = Path(data_dir) if data_dir is not None else ROOT / "data" / "online"
    model_root = Path(models_dir) if models_dir is not None else ROOT / "artifacts" / "models" / "online"
    data = data_root / "generations" / generation_id
    models = model_root / "generations" / generation_id
    for directory in (data, models):
        if directory.is_symlink() or directory.parent.is_symlink() or not directory.is_dir():
            raise ValueError(f"Dossier de génération invalide : {directory}")
    return data, models, model_root


def validate_generation(generation_id: str, data_dir=None, models_dir=None) -> dict:
    """Vérifier une génération locale candidate, sans désérialiser les Joblib."""
    data, models, _ = generation_paths(generation_id, data_dir, models_dir)
    dm = read_metadata(data / "metadata.json")
    mm = read_metadata(models / "metadata.json")
    if (dm.get("schema_version") != 1 or mm.get("schema_version") != 1
            or mm.get("publication_schema_version") != 1
            or dm.get("generation_id") != generation_id
            or mm.get("generation_id") != generation_id
            or mm.get("data_generation_id") != generation_id
            or dm.get("status") != "data_ready" or mm.get("status") != "candidate_ready"
            or mm.get("training_scope") != "online"):
        raise ValueError("Génération incompatible : réentraîner avec --train-publish")
    verify_manifest(data, mm.get("data_files"), DATA_FILES)
    verify_manifest(models, mm.get("model_files"), MODEL_FILES)
    records = mm.get("models", {})
    if set(records) != set(MODEL_NAMES):
        raise ValueError("Les trois modèles sont obligatoires")
    for name in MODEL_NAMES:
        record = records[name]
        filename = f"{name}.joblib"
        if (record.get("file") != filename
                or record.get("validation") != "finite_scores_and_reload_ok"
                or record.get("size_bytes") != mm["model_files"][filename]["size_bytes"]):
            raise ValueError(f"Modèle non validé : {name}")
    if mm.get("readiness", {}).get("ready") is not True:
        raise ValueError("Données insuffisantes pour la publication")

    users = np.load(data / "user_ids.npy", allow_pickle=False)
    videos = np.load(data / "video_ids.npy", allow_pickle=False)
    scores = load_npz(data / "user_video_matrix.npz")
    observed = load_npz(data / "observed_matrix.npz")
    if (users.ndim != 1 or videos.ndim != 1 or users.dtype.kind not in "iu"
            or (users <= 0).any() or videos.dtype.kind != "U"
            or not all(map(valid_public_id, videos))
            or len(np.unique(users)) != len(users) or len(np.unique(videos)) != len(videos)):
        raise ValueError("Mappings incompatibles")
    shape = (len(users), len(videos))
    if (not isinstance(scores, csr_matrix) or not isinstance(observed, csr_matrix)
            or scores.shape != shape or observed.shape != shape
            or dm.get("matrix_shape") != list(shape) or mm.get("matrix_shape") != list(shape)
            or scores.dtype != np.float32 or observed.dtype != np.bool_
            or not scores.has_canonical_format or not observed.has_canonical_format
            or not np.isfinite(scores.data).all()
            or not ((scores.data > 0) & (scores.data <= 1)).all()
            or not observed.data.all()
            or scores.nnz != dm.get("nonzero_scores")
            or observed.nnz != dm.get("observed_pairs")
            or observed.nnz - scores.nnz != dm.get("observed_zero_scores")
            or mm["readiness"].get("observed_pairs") != observed.nnz
            or mm["readiness"].get("positive_pairs") != scores.nnz):
        raise ValueError("Matrices ou dimensions incompatibles")
    if (scores - scores.multiply(observed)).nnz:
        raise ValueError("Score hors masque d'observation")
    return {
        "schema_version": 1, "generation_id": generation_id,
        "training_scope": "online", "matrix_shape": list(shape),
        "data_metadata_sha256": sha256_file(data / "metadata.json"),
        "model_metadata_sha256": sha256_file(models / "metadata.json"),
        "last_watch_event_id": dm["last_watch_event_id"],
        "valid_watch_events": dm["valid_watch_events"],
    }


def atomic_write_json(path: Path, payload: dict):
    """Écrire dans le même dossier puis remplacer le pointeur en une opération."""
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".CURRENT-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_generation(generation_id: str, data_dir=None, models_dir=None) -> dict:
    """Ne modifier CURRENT.json qu'après succès de tous les contrôles."""
    pointer = validate_generation(generation_id, data_dir, models_dir)
    _, _, root = generation_paths(generation_id, data_dir, models_dir)
    pointer["published_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(root / "CURRENT.json", pointer)
    return pointer


def current_status(data_dir=None, models_dir=None) -> dict:
    root = Path(models_dir) if models_dir is not None else ROOT / "artifacts" / "models" / "online"
    path = root / "CURRENT.json"
    if not path.exists():
        return {"status": "no_active_generation"}
    pointer = read_metadata(path)
    verified = validate_generation(pointer.get("generation_id"), data_dir, models_dir)
    if any(pointer.get(key) != value for key, value in verified.items()):
        raise ValueError("CURRENT.json incompatible avec la génération référencée")
    return {**pointer, "status": "active", "integrity": "verified"}


def train_and_publish(snapshot: OnlineSnapshot, data_dir=None, models_dir=None, model_classes=None, *,
                      config_path: Path | None = None):
    result = train_candidate(snapshot, data_dir, models_dir, model_classes,
                             config_path=config_path)
    if result["status"] != "candidate_ready":
        return result
    pointer = publish_generation(result["generation_id"], data_dir, models_dir)
    return {**result, "status": "published", "active": True, "current": pointer}


def main():
    parser = argparse.ArgumentParser(description="Préparation et entraînement Online ScroliTok")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--inspect", action="store_true", help="Inspecter sans écrire")
    modes.add_argument("--build-matrices", action="store_true", help="Créer une génération de données")
    modes.add_argument("--train-models", action="store_true", help="Entraîner une génération candidate, sans l'activer")
    modes.add_argument("--train-publish", action="store_true", help="Entraîner, valider et publier une génération")
    modes.add_argument("--status", action="store_true", help="Vérifier la génération active sans entraînement")
    parser.add_argument("--db", type=Path, help="Base SQLite alternative, pour les tests")
    parser.add_argument("--data-dir", type=Path, help="Dossier de sortie des données")
    parser.add_argument("--models-dir", type=Path, help="Dossier de sortie des modèles")
    parser.add_argument("--config", type=Path, help="Fichier recommendation_config.json alternatif")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(current_status(args.data_dir, args.models_dir), indent=2, ensure_ascii=False))
        return
    if args.db is not None and not args.inspect and args.data_dir is None:
        parser.error("Avec --db et une écriture, fournir --data-dir pour isoler les données")
    if args.db is not None and (args.train_models or args.train_publish) and args.models_dir is None:
        parser.error("Avec --db et un entraînement, fournir --models-dir pour isoler les modèles")
    snapshot = build_snapshot(args.db if args.db is not None else database_path())
    if args.inspect:
        print(json.dumps({**snapshot.metadata, "training_readiness": training_readiness(snapshot)},
                         indent=2, ensure_ascii=False))
    elif args.build_matrices:
        generation = save_snapshot(snapshot, args.data_dir)
        print(f"Generation de donnees creee : {generation}")
        print((generation / "metadata.json").read_text(encoding="utf-8"))
    elif args.train_publish:
        print(json.dumps(train_and_publish(snapshot, args.data_dir, args.models_dir,
                                           config_path=args.config),
                         indent=2, ensure_ascii=False))
    else:
        print(json.dumps(train_candidate(snapshot, args.data_dir, args.models_dir,
                                         config_path=args.config),
                         indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()