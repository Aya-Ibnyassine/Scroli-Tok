"""
ScroliTok - Hybrid Recommendation
Responsable : Abdelhadi Amiri

Combinaison des modeles collaboratifs et Content-Based.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class HybridModel:

    def __init__(self, models, weights=None):

        if not models:
            raise ValueError("Aucun modele fourni.")

        self.models = dict(models)

        if weights is None:
            weights = {
                name: 1.0 / len(self.models)
                for name in self.models
            }

        self.set_weights(weights)

        self.fitted_ = False

    # ==========================================
    # 1. CONFIGURATION DES PONDERATIONS
    # ==========================================

    def set_weights(self, weights):

        if set(weights) != set(self.models):
            raise ValueError(
                "Les poids doivent correspondre aux modeles."
            )

        values = np.asarray(
            list(weights.values()),
            dtype=np.float64,
        )

        if (
            not np.all(np.isfinite(values))
            or np.any(values < 0)
            or values.sum() <= 0
        ):
            raise ValueError("Ponderations invalides.")

        total = float(values.sum())

        self.weights = {
            name: float(weight) / total
            for name, weight in weights.items()
        }

        return self

    # ==========================================
    # 2. NORMALISATION MIN-MAX
    # ==========================================

    @staticmethod
    def _normalize_scores(scores):

        scores = np.asarray(
            scores,
            dtype=np.float64,
        )

        if scores.size == 0:
            return scores

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                "Un modele a retourne des scores non finis."
            )

        minimum = scores.min()
        maximum = scores.max()

        if maximum - minimum <= 1e-12:
            return np.zeros_like(scores)

        return (
            (scores - minimum)
            / (maximum - minimum)
        )

    # ==========================================
    # 3. INITIALISATION DU MODELE HYBRIDE
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        self.fitted_ = False

        required = {
            "user_id",
            "video_id",
            "score",
        }

        if not required.issubset(train.columns):
            raise ValueError(
                "Colonnes train manquantes."
            )

        self.user_ids_ = np.asarray(user_ids)
        self.video_ids_ = np.asarray(video_ids)

        self.user_index_ = pd.Index(self.user_ids_)
        self.video_index_ = pd.Index(self.video_ids_)

        if not self.user_index_.is_unique:
            raise ValueError("user_ids contient des doublons.")

        if not self.video_index_.is_unique:
            raise ValueError("video_ids contient des doublons.")

        rows = self.user_index_.get_indexer(
            train["user_id"]
        )

        cols = self.video_index_.get_indexer(
            train["video_id"]
        )

        scores = train["score"].to_numpy(
            dtype=np.float32
        )

        if np.any(rows < 0) or np.any(cols < 0):
            raise ValueError(
                "Identifiants inconnus dans le train."
            )

        if (
            not np.all(np.isfinite(scores))
            or np.any(scores < 0)
            or np.any(scores > 1)
        ):
            raise ValueError(
                "Scores train invalides."
            )

        # Utilisateurs possedant un signal positif.
        self.active_users_ = set(
            train.loc[
                scores > 0,
                "user_id",
            ].unique()
        )

        # --------------------------------------
        # Fallback pour le cold start
        # --------------------------------------

        n_items = len(self.video_ids_)

        item_sums = np.bincount(
            cols,
            weights=scores,
            minlength=n_items,
        )

        item_counts = np.bincount(
            cols,
            minlength=n_items,
        )

        global_mean = (
            float(scores.mean())
            if len(scores) > 0
            else 0.0
        )

        smoothing = 5.0

        self.popularity_scores_ = (
            (item_sums + smoothing * global_mean)
            / (item_counts + smoothing)
        ).astype(np.float32)

        # Les sous-modeles sont deja entraines.
        # Aucun reentrainement ici.

        self.fitted_ = True

        return self

    # ==========================================
    # 4. CALCUL DES SCORES HYBRIDES
    # ==========================================

    def score(self, user_id, candidate_ids):

        if not self.fitted_:
            raise RuntimeError(
                "Le modele hybride doit etre initialise."
            )

        candidate_ids = np.asarray(
            list(candidate_ids)
        )

        result = np.zeros(
            len(candidate_ids),
            dtype=np.float32,
        )

        if len(candidate_ids) == 0:
            return result

        candidate_indices = (
            self.video_index_.get_indexer(
                candidate_ids
            )
        )

        valid = candidate_indices >= 0

        if not np.any(valid):
            return result

        valid_ids = candidate_ids[valid]

        # --------------------------------------
        # A. Cold start utilisateur
        # --------------------------------------

        if user_id not in self.active_users_:

            # Recent Popularity est independant de l'identite utilisateur.
            # Si active et discriminante, elle sert aussi au cold start.
            recent = self.models.get("recent_popularity")
            if recent is not None and self.weights.get("recent_popularity", 0) > 0:
                raw = np.asarray(recent.score(user_id, valid_ids), dtype=np.float64)
                if raw.shape != (len(valid_ids),):
                    raise ValueError("Format Recent Popularity invalide.")
                normalized = self._normalize_scores(raw)
                if np.any(normalized > 0):
                    result[valid] = normalized.astype(np.float32)
                    return result

            result[valid] = (
                self.popularity_scores_[
                    candidate_indices[valid]
                ]
            )

            return result

        # --------------------------------------
        # B. Combinaison des modeles
        # --------------------------------------

        hybrid_scores = np.zeros(
            len(valid_ids),
            dtype=np.float64,
        )

        for name, model in self.models.items():

            weight = self.weights[name]

            if weight == 0:
                continue

            raw_scores = np.asarray(
                model.score(user_id, valid_ids),
                dtype=np.float64,
            )

            if raw_scores.shape != (len(valid_ids),):

                raise ValueError(
                    f"Format de scores invalide : {name}"
                )

            normalized_scores = (
                self._normalize_scores(raw_scores)
            )

            hybrid_scores += (
                weight * normalized_scores
            )

        result[valid] = np.clip(
            hybrid_scores,
            0.0,
            1.0,
        ).astype(np.float32)

        return result

    # ==========================================
    # 5. SAUVEGARDE
    # ==========================================

    def save(self, path):

        if not self.fitted_:
            raise RuntimeError(
                "Modele hybride non initialise."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            self,
            path,
            compress=3,
        )

    # ==========================================
    # 6. CHARGEMENT
    # ==========================================

    @classmethod
    def load(cls, path):

        model = joblib.load(path)

        if not isinstance(model, cls):
            raise TypeError(
                "Le fichier ne contient pas un HybridModel."
            )

        return model
