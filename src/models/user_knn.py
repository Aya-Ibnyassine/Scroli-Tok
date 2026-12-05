
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class UserKNNModel:

    def __init__(
        self,
        k=30,
        fallback_shrinkage=0.0,
        neighbor_shrinkage=0.0,
        recency_half_life_days=None,
    ):

        # Validation du nombre de voisins
        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise ValueError(
                "k doit être un entier positif"
            )

        # Validation des paramètres de régularisation
        for name, value in (
            ("fallback_shrinkage", fallback_shrinkage),
            ("neighbor_shrinkage", neighbor_shrinkage),
        ):

            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(
                    value,
                    (int, float, np.integer, np.floating)
                )
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} doit être positif ou nul"
                )

        # Validation de la demi-vie temporelle
        if recency_half_life_days is not None:

            if (
                isinstance(
                    recency_half_life_days,
                    (bool, np.bool_)
                )
                or not isinstance(
                    recency_half_life_days,
                    (int, float, np.integer, np.floating)
                )
                or not np.isfinite(recency_half_life_days)
                or recency_half_life_days <= 0
            ):
                raise ValueError(
                    "recency_half_life_days doit être positif"
                )

        self.k = int(k)

        self.fallback_shrinkage = float(
            fallback_shrinkage
        )

        self.neighbor_shrinkage = float(
            neighbor_shrinkage
        )

        self.recency_half_life_days = (
            recency_half_life_days
        )

    # ==========================================
    # 1. PONDÉRATION TEMPORELLE
    # ==========================================

    def _compute_temporal_weights(self, train):

        # Comportement original si récence désactivée
        if self.recency_half_life_days is None:

            return np.ones(
                len(train),
                dtype=np.float32
            )

        if "timestamp" not in train.columns:

            raise ValueError(
                "La colonne timestamp est obligatoire "
                "pour la pondération temporelle"
            )

        timestamps = pd.to_datetime(
            train["timestamp"],
            utc=True,
            errors="coerce"
        )

        if timestamps.isna().any():

            raise ValueError(
                "Timestamps invalides"
            )

        if len(timestamps) == 0:

            return np.empty(
                0,
                dtype=np.float32
            )

        # Référence temporelle : dernière interaction Train
        reference = timestamps.max()

        ages_days = (
            reference - timestamps
        ).dt.total_seconds().to_numpy() / 86400.0

        # Décroissance exponentielle
        weights = np.exp2(
            -ages_days / self.recency_half_life_days
        )

        # Éviter les poids exactement nuls.
        # Les anciennes interactions restent conservées.
        weights = np.clip(
            weights,
            1e-8,
            1.0
        )

        return weights.astype(np.float32)

    # ==========================================
    # 2. ENTRAÎNEMENT
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        # Identifiants numériques et textuels
        self.user_ids = np.asarray(
            user_ids,
            dtype=object
        )

        self.video_ids = np.asarray(
            video_ids,
            dtype=object
        )

        # Mappings
        self.user_index = {
            uid: i
            for i, uid in enumerate(self.user_ids)
        }

        self.video_index = {
            vid: i
            for i, vid in enumerate(self.video_ids)
        }

        if (
            len(self.user_index) != len(self.user_ids)
            or len(self.video_index) != len(self.video_ids)
        ):
            raise ValueError(
                "Identifiants dupliqués"
            )

        # Conversion des identifiants en indices
        rows = train["user_id"].map(
            self.user_index
        )

        cols = train["video_id"].map(
            self.video_index
        )

        if rows.isna().any() or cols.isna().any():

            raise ValueError(
                "Identifiants absents des mappings"
            )

        rows = rows.to_numpy(
            dtype=np.int32
        )

        cols = cols.to_numpy(
            dtype=np.int32
        )

        # Scores normalisés
        values = train["score"].to_numpy(
            dtype=np.float32
        )

        if (
            not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
        ):
            raise ValueError(
                "Scores invalides"
            )

        shape = (
            len(self.user_ids),
            len(self.video_ids)
        )

        # Nombre réel d'interactions par paire
        self.observed = csr_matrix(
            (
                np.ones(
                    len(values),
                    dtype=np.float32
                ),
                (rows, cols)
            ),
            shape=shape
        )

        # ======================================
        # Construction des matrices
        # ======================================

        if self.recency_half_life_days is None:

            # Moyenne classique des interactions répétées
            self.matrix = csr_matrix(
                (values, (rows, cols)),
                shape=shape
            )

            self.matrix.data /= self.observed.data

            # Masque binaire d'observation
            self.observed.data.fill(1)

            self.matrix.eliminate_zeros()

            # Sans récence, toute paire observée
            # possède une confiance égale à 1.
            self.confidence = self.observed
            self.weighted_matrix = self.matrix

        else:

            temporal_weights = (
                self._compute_temporal_weights(train)
            )

            # Somme des scores pondérés
            self.matrix = csr_matrix(
                (
                    values * temporal_weights,
                    (rows, cols)
                ),
                shape=shape
            )

            # Somme des poids temporels par paire
            self.confidence = csr_matrix(
                (
                    temporal_weights,
                    (rows, cols)
                ),
                shape=shape
            )

            # Moyenne pondérée des scores répétés
            self.matrix.data /= self.confidence.data

            # Confiance temporelle moyenne de chaque paire
            # bornée entre 0 et 1.
            self.confidence.data /= self.observed.data

            # Conservation de toutes les paires observées
            self.observed.data.fill(1)

            self.matrix.eliminate_zeros()

            # Matrice utilisée pour les similarités
            # et les prédictions pondérées.
            self.weighted_matrix = (
                self.matrix.multiply(
                    self.confidence
                ).tocsr()
            )

            self.weighted_matrix.eliminate_zeros()

        # ======================================
        # 3. FALLBACK RÉGULARISÉ
        # ======================================

        totals = np.asarray(
            self.weighted_matrix.sum(axis=0)
        ).ravel().astype(np.float64)

        counts = np.asarray(
            self.confidence.sum(axis=0)
        ).ravel().astype(np.float64)

        # Moyenne globale
        self.global_mean = (
            float(totals.sum() / counts.sum())
            if counts.sum() > 0
            else 0.5
        )

        self.video_means = np.full(
            shape[1],
            self.global_mean,
            dtype=np.float32
        )

        # Lissage bayésien :
        #
        # moyenne = (somme + lambda * moyenne_globale)
        #           / (nombre + lambda)
        #
        # Une vidéo peu observée est ramenée
        # vers la moyenne globale.

        numerator = (
            totals
            + self.fallback_shrinkage * self.global_mean
        )

        denominator = (
            counts
            + self.fallback_shrinkage
        )

        np.divide(
            numerator,
            denominator,
            out=self.video_means,
            where=denominator > 0
        )

        # ======================================
        # 4. NORMALISATION L2
        # ======================================

        if min(shape) > 0:

            self.normalized = normalize(
                self.weighted_matrix,
                norm="l2",
                axis=1
            )

        else:

            self.normalized = (
                self.weighted_matrix.copy()
            )

        self.normalized_t = (
            self.normalized.T.tocsr()
        )

        return self

    # ==========================================
    # 5. RECHERCHE DES K VOISINS
    # ==========================================

    def _get_neighbors(self, user_idx):

        # Similarité cosinus avec les autres utilisateurs
        similarities = (
            self.normalized[user_idx]
            @ self.normalized_t
        ).toarray().ravel()

        # Exclusion de l'utilisateur lui-même
        similarities[user_idx] = 0

        # Conserver les similarités positives
        indices = np.flatnonzero(
            similarities > 0
        )

        # Tri déterministe
        order = np.lexsort(
            (
                indices,
                -similarities[indices]
            )
        )

        neighbors = indices[
            order[:self.k]
        ]

        return (
            neighbors,
            similarities[neighbors]
        )

    # ==========================================
    # 6. PRÉDICTION DES SCORES
    # ==========================================

    def score(self, user_id, candidate_ids):

        indices = np.array(
            [
                self.video_index.get(vid, -1)
                for vid in candidate_ids
            ],
            dtype=np.int64
        )

        known = indices >= 0

        # Fallback pour les vidéos inconnues
        scores = np.full(
            len(indices),
            self.global_mean,
            dtype=np.float32
        )

        # Fallback régularisé des vidéos connues
        scores[known] = self.video_means[
            indices[known]
        ]

        user_idx = self.user_index.get(
            user_id
        )

        if user_idx is None or not known.any():

            return scores

        # Recherche des voisins
        neighbors, weights = self._get_neighbors(
            user_idx
        )

        if not len(neighbors):

            return scores

        columns = indices[known]

        # Compatibilité avec les anciens artefacts.
        weighted_matrix = getattr(
            self,
            "weighted_matrix",
            self.matrix
        )

        confidence = getattr(
            self,
            "confidence",
            self.observed
        )

        shrinkage = getattr(
            self,
            "neighbor_shrinkage",
            0.0
        )

        # Somme pondérée des scores des voisins
        numerator = np.asarray(
            weights
            @ weighted_matrix[neighbors][:, columns]
        ).ravel()

        # Somme des similarités pondérées
        # pour les interactions réellement observées
        denominator = np.asarray(
            weights
            @ confidence[neighbors][:, columns]
        ).ravel()

        # Score de secours
        fallback = scores[known].copy()

        predicted = fallback.copy()

        # Régularisation des prédictions :
        #
        # prediction = (numerator + alpha * fallback)
        #              / (denominator + alpha)
        #
        # Si la confiance dans les voisins est faible,
        # la prédiction se rapproche du fallback.

        if shrinkage > 0:

            numerator = (
                numerator
                + shrinkage * fallback
            )

            denominator = (
                denominator
                + shrinkage
            )

        np.divide(
            numerator,
            denominator,
            out=predicted,
            where=denominator > 0
        )

        scores[known] = predicted

        return np.clip(
            scores,
            0,
            1
        )

    # ==========================================
    # 7. RECOMMANDATIONS TOP-K
    # ==========================================

    def recommend(self, user_id, top_k=10):

        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(
                top_k,
                (int, np.integer)
            )
            or top_k < 1
        ):
            raise ValueError(
                "top_k doit être un entier positif"
            )

        candidates = np.ones(
            len(self.video_ids),
            dtype=bool
        )

        user_idx = self.user_index.get(
            user_id
        )

        # Exclusion des vidéos déjà observées
        if user_idx is not None:

            seen = self.observed[user_idx].indices

            candidates[seen] = False

        ids = self.video_ids[candidates]

        scores = self.score(
            user_id,
            ids
        )

        order = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        return ids[order]

    # ==========================================
    # 8. SAUVEGARDE
    # ==========================================

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self,
            path
        )

    # ==========================================
    # 9. CHARGEMENT
    # ==========================================

    @classmethod
    def load(cls, path):

        model = joblib.load(path)

        if not isinstance(model, cls):

            raise TypeError(
                "Le fichier ne contient pas un UserKNNModel"
            )

        return model
