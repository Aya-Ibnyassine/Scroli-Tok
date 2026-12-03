"""
ScroliTok - Online Collaborative Predictor
Responsable : Abderrahmane

Charge de manière sécurisée et thread-safe la génération active des modèles
collaboratifs Online (User-KNN, Item-KNN, Matrix Factorization) depuis
CURRENT.json et génère le dictionnaire `collaborative_scores` attendu par
`app.recommender.recommend_feed`.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.online_pipeline import (
    MODEL_NAMES,
    ROOT,
    current_status,
    load_model_classes,
)

logger = logging.getLogger("scrolitok.online_predictor")


@dataclass(frozen=True)
class _ActiveGenerationBundle:
    """État immuable d'une génération chargée en mémoire."""

    generation_id: str
    models: dict[str, object]
    known_user_ids: frozenset[int]
    known_video_ids: frozenset[str]


class OnlinePredictor:
    """Prédicteur collaboratif Online avec cache mémoire et bascule atomique."""

    def __init__(
        self,
        data_dir: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self._data_dir = (
            Path(data_dir) if data_dir is not None else ROOT / "data" / "online"
        )
        self._models_dir = (
            Path(models_dir)
            if models_dir is not None
            else ROOT / "artifacts" / "models" / "online"
        )
        self._lock = threading.Lock()
        self._bundle: _ActiveGenerationBundle | None = None

    def _load_bundle(self, generation_id: str) -> _ActiveGenerationBundle:
        """Charge les mappings et les 3 modèles d'une génération validée."""
        data_gen = self._data_dir / "generations" / generation_id
        model_gen = self._models_dir / "generations" / generation_id

        user_ids = np.load(data_gen / "user_ids.npy", allow_pickle=False)
        video_ids = np.load(data_gen / "video_ids.npy", allow_pickle=False)

        classes = load_model_classes()
        loaded_models: dict[str, object] = {}
        for name in MODEL_NAMES:
            model_path = model_gen / f"{name}.joblib"
            loaded_models[name] = classes[name].load(str(model_path))

        return _ActiveGenerationBundle(
            generation_id=generation_id,
            models=loaded_models,
            known_user_ids=frozenset(int(uid) for uid in user_ids.tolist()),
            known_video_ids=frozenset(str(vid) for vid in video_ids.tolist()),
        )

    def get_active_bundle(self) -> _ActiveGenerationBundle | None:
        """Retourne la génération active en cache ou la recharge si CURRENT.json a évolué."""
        try:
            status = current_status(self._data_dir, self._models_dir)
        except Exception as exc:
            logger.warning(
                "Vérification de CURRENT.json échouée (%s) ; conservation du cache actif.",
                exc,
            )
            with self._lock:
                return self._bundle

        if status.get("status") != "active":
            with self._lock:
                self._bundle = None
            return None

        generation_id = str(status["generation_id"])

        with self._lock:
            if (
                self._bundle is not None
                and self._bundle.generation_id == generation_id
            ):
                return self._bundle

        # Chargement disque hors du verrou pour ne pas bloquer les requêtes HTTP en cours.
        try:
            new_bundle = self._load_bundle(generation_id)
        except Exception:
            logger.exception(
                "Impossible de charger la génération Online %s ; conservation du modèle précédent.",
                generation_id,
            )
            with self._lock:
                return self._bundle

        with self._lock:
            self._bundle = new_bundle
            logger.info(
                "Génération Online chargée en mémoire : %s (%d utilisateurs, %d vidéos)",
                generation_id,
                len(new_bundle.known_user_ids),
                len(new_bundle.known_video_ids),
            )
            return self._bundle

    def warmup(self) -> bool:
        """Précharge la génération active (optionnel au démarrage de FastAPI)."""
        return self.get_active_bundle() is not None

    def info(self) -> dict[str, object]:
        """État courant du prédicteur pour diagnostic ou soutenance."""
        with self._lock:
            bundle = self._bundle
        if bundle is None:
            return {"loaded": False, "generation_id": None}
        return {
            "loaded": True,
            "generation_id": bundle.generation_id,
            "known_users": len(bundle.known_user_ids),
            "known_videos": len(bundle.known_video_ids),
            "models": list(bundle.models.keys()),
        }

    def predict(
        self,
        user_id: int | str,
        candidate_video_ids: Sequence[str],
    ) -> dict[str, dict[str, float]] | None:
        """Calcule `collaborative_scores` pour `recommend_feed()`.

        Retourne `None` si aucune génération active n'est disponible, si
        l'utilisateur est inconnu de la génération, ou s'il y a moins de
        2 vidéos candidates connues.
        """
        try:
            uid = int(user_id)
        except (TypeError, ValueError):
            return None

        bundle = self.get_active_bundle()
        if bundle is None or uid not in bundle.known_user_ids:
            return None

        # Omettre les vidéos absentes de la génération active (nouveaux ajouts catalogue).
        seen: set[str] = set()
        valid_candidates: list[str] = []
        for raw_id in candidate_video_ids:
            vid = str(raw_id or "").strip()
            if vid and vid not in seen and vid in bundle.known_video_ids:
                seen.add(vid)
                valid_candidates.append(vid)

        # `_combine_collaborative_scores` exige au moins 2 vidéos par modèle (Min-Max).
        if len(valid_candidates) < 2:
            return None

        candidate_arr = np.asarray(valid_candidates, dtype=str)
        collaborative_scores: dict[str, dict[str, float]] = {}

        for name, model in bundle.models.items():
            try:
                raw_scores = model.score(uid, candidate_arr.copy())
                scores_arr = np.asarray(raw_scores, dtype=np.float64)
                if scores_arr.shape != (len(valid_candidates),):
                    logger.warning(
                        "Shape invalide retournée par %s : %s",
                        name,
                        scores_arr.shape,
                    )
                    continue

                model_predictions = {
                    vid: float(score)
                    for vid, score in zip(valid_candidates, scores_arr.tolist())
                    if math.isfinite(score)
                }
                if len(model_predictions) >= 2:
                    collaborative_scores[name] = model_predictions
            except Exception:
                logger.exception(
                    "Erreur lors de l'inférence du modèle %s (génération %s)",
                    name,
                    bundle.generation_id,
                )

        return collaborative_scores or None


# Instance partagée utilisée par les routes FastAPI.
online_predictor = OnlinePredictor()


def get_collaborative_scores(
    user_id: int | str,
    candidate_video_ids: Sequence[str],
) -> dict[str, dict[str, float]] | None:
    """Point d'entrée simplifié pour l'endpoint du feed."""
    return online_predictor.predict(user_id, candidate_video_ids)