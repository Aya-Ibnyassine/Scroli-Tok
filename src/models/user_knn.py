from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class UserKNNModel:

    def __init__(self, k=30):

        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or k < 1
        ):
            raise ValueError("k doit être un entier positif")

        self.k = k

    # ==========================================
    # Entraînement du modèle
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        # Conserver les identifiants numériques et textuels
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.video_ids = np.asarray(video_ids, dtype=object)

        # Correspondance entre identifiants et indices
        self.user_index = {
            uid: i for i, uid in enumerate(self.user_ids)
        }

        self.video_index = {
            vid: i for i, vid in enumerate(self.video_ids)
        }

        if (
            len(self.user_index) != len(self.user_ids)
            or len(self.video_index) != len(self.video_ids)
        ):
            raise ValueError("Identifiants dupliqués")

        # Conversion des identifiants en indices matriciels
        rows = train["user_id"].map(self.user_index)
        cols = train["video_id"].map(self.video_index)

        if rows.isna().any() or cols.isna().any():
            raise ValueError("Identifiants absents des mappings")

        rows = rows.to_numpy(dtype=np.int32)
        cols = cols.to_numpy(dtype=np.int32)

        values = train["score"].to_numpy(dtype=np.float32)

        if (
            not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
        ):
            raise ValueError("Scores invalides")

        # Dimensions dynamiques
        shape = (
            len(self.user_ids),
            len(self.video_ids)
        )

        # Matrice creuse des scores
        self.matrix = csr_matrix(
            (values, (rows, cols)),
            shape=shape
        )

        # Matrice des interactions observées
        self.observed = csr_matrix(
            (
                np.ones(len(values), dtype=np.float32),
                (rows, cols)
            ),
            shape=shape
        )

        # Moyenne des scores en cas d'interactions répétées
        self.matrix.data /= self.observed.data

        self.observed.data.fill(1)

        self.matrix.eliminate_zeros()

        # Calcul des moyennes des vidéos
        totals = np.asarray(
            self.matrix.sum(axis=0)
        ).ravel()

        counts = np.asarray(
            self.observed.sum(axis=0)
        ).ravel()

        # Moyenne globale
        # Fallback neutre si aucune interaction n'existe
        self.global_mean = (
            float(totals.sum() / counts.sum())
            if counts.sum()
            else 0.5
        )

        self.video_means = np.full(
            shape[1],
            self.global_mean,
            dtype=np.float32
        )

        np.divide(
            totals,
            counts,
            out=self.video_means,
            where=counts > 0
        )

        # Normalisation L2 pour la similarité cosinus
        # Gestion des matrices de dimensions nulles
        if min(shape) > 0:

            self.normalized = normalize(
                self.matrix,
                norm="l2",
                axis=1
            )

        else:
            self.normalized = self.matrix.copy()

        self.normalized_t = (
            self.normalized.T.tocsr()
        )

        return self

    # ==========================================
    # Recherche des K utilisateurs similaires
    # ==========================================

    def _get_neighbors(self, user_idx):

        # Similarité cosinus avec les autres utilisateurs
        similarities = (
            self.normalized[user_idx]
            @ self.normalized_t
        ).toarray().ravel()

        # Exclure l'utilisateur lui-même
        similarities[user_idx] = 0

        # Conserver les similarités positives
        indices = np.flatnonzero(
            similarities > 0
        )

        # Trier par similarité décroissante
        order = np.lexsort(
            (indices, -similarities[indices])
        )

        # Sélectionner jusqu'à K voisins
        neighbors = indices[order[:self.k]]

        return neighbors, similarities[neighbors]

    # ==========================================
    # Prédiction des scores
    # ==========================================

    def score(self, user_id, candidate_ids):

        # Récupérer les indices des vidéos candidates
        indices = np.array(
            [
                self.video_index.get(vid, -1)
                for vid in candidate_ids
            ],
            dtype=np.int64
        )

        known = indices >= 0

        # Fallback : moyenne globale pour les vidéos inconnues
        scores = np.full(
            len(indices),
            self.global_mean,
            dtype=np.float32
        )

        # Fallback : moyenne par vidéo pour les vidéos connues
        scores[known] = self.video_means[
            indices[known]
        ]

        user_idx = self.user_index.get(user_id)

        # Utilisateur inconnu ou aucun candidat connu
        if user_idx is None or not known.any():
            return scores

        # Recherche des voisins
        neighbors, weights = self._get_neighbors(
            user_idx
        )

        # Aucun voisin similaire
        if not len(neighbors):
            return scores

        columns = indices[known]

        # Somme pondérée des scores observés
        numerator = np.asarray(
            weights @ self.matrix[neighbors][:, columns]
        ).ravel()

        # Somme des similarités des voisins
        # ayant réellement observé chaque vidéo
        denominator = np.asarray(
            weights @ self.observed[neighbors][:, columns]
        ).ravel()

        predicted = scores[known].copy()

        # Moyenne pondérée
        np.divide(
            numerator,
            denominator,
            out=predicted,
            where=denominator > 0
        )

        scores[known] = predicted

        return np.clip(scores, 0, 1)

    # ==========================================
    # Recommandations Top-K
    # ==========================================

    def recommend(self, user_id, top_k=10):

        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or top_k < 1
        ):
            raise ValueError(
                "top_k doit être un entier positif"
            )

        candidates = np.ones(
            len(self.video_ids),
            dtype=bool
        )

        user_idx = self.user_index.get(user_id)

        # Exclure les vidéos déjà observées
        if user_idx is not None:

            seen = self.observed[user_idx].indices

            candidates[seen] = False

        ids = self.video_ids[candidates]

        # Calculer les scores des vidéos candidates
        scores = self.score(user_id, ids)

        # Trier par score décroissant
        order = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        return ids[order]

    # ==========================================
    # Sauvegarde du modèle
    # ==========================================

    def save(self, path):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(self, path)

    # ==========================================
    # Chargement du modèle
    # ==========================================

    @classmethod
    def load(cls, path):

        # Charger uniquement des fichiers de confiance
        model = joblib.load(path)

        if not isinstance(model, cls):
            raise TypeError(
                "Le fichier ne contient pas un UserKNNModel"
            )

        return model
   