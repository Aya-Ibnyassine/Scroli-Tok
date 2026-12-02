from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class ItemKNNModel:

    def __init__(self, k=30, batch_size=128):

        for name, value in [
            ("k", k),
            ("batch_size", batch_size)
        ]:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(
                    f"{name} doit être un entier positif"
                )

        self.k = k
        self.batch_size = batch_size

    # ==========================================
    # Entraînement du modèle
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        # Identifiants numériques ou textuels
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.video_ids = np.asarray(video_ids, dtype=object)

        # Correspondance entre identifiants et indices
        self.user_index = {
            uid: i for i, uid in enumerate(self.user_ids)
        }

        self.video_index = {
            vid: i for i, vid in enumerate(self.video_ids)
        }

        # Dimensions dynamiques
        shape = (
            len(self.user_ids),
            len(self.video_ids)
        )

        if (
            len(self.user_index) != shape[0]
            or len(self.video_index) != shape[1]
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

        # Matrice creuse des scores
        self.matrix = csr_matrix(
            (values, (rows, cols)),
            shape=shape
        )

        # Matrice des interactions réellement observées
        self.observed = csr_matrix(
            (
                np.ones(len(values), dtype=np.float32),
                (rows, cols)
            ),
            shape=shape
        )

        # Moyenne des interactions répétées
        self.matrix.data /= self.observed.data

        self.observed.data.fill(1)

        self.matrix.eliminate_zeros()

        # Calcul des moyennes par vidéo
        totals = np.asarray(
            self.matrix.sum(axis=0)
        ).ravel()

        counts = np.asarray(
            self.observed.sum(axis=0)
        ).ravel()

        # Moyenne globale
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

        # Transposition : une ligne par vidéo
        self.item_vectors = self.matrix.T.tocsr()

        # Normalisation L2 pour la similarité cosinus
        # Gestion des matrices vides
        if min(shape) > 0:

            self.item_vectors = normalize(
                self.item_vectors,
                norm="l2",
                axis=1
            )

        return self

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

        # Fallback pour les vidéos inconnues
        scores = np.full(
            len(indices),
            self.global_mean,
            dtype=np.float32
        )

        # Fallback pour les vidéos connues
        scores[known] = self.video_means[
            indices[known]
        ]

        user_idx = self.user_index.get(user_id)

        # Nouvel utilisateur ou aucun candidat connu
        if user_idx is None or not known.any():
            return scores

        # Historique des vidéos réellement observées
        history = self.observed[user_idx].indices

        # Utilisateur sans historique
        if history.size == 0:
            return scores

        # Scores attribués aux vidéos de l'historique
        ratings = (
            self.matrix[user_idx][:, history]
            .toarray()
            .ravel()
        )

        # Vecteurs des vidéos de l'historique
        history_vectors = (
            self.item_vectors[history].T.tocsr()
        )

        positions = np.flatnonzero(known)

        # Calcul des similarités par blocs
        for start in range(
            0, len(positions), self.batch_size
        ):

            batch = positions[
                start:start + self.batch_size
            ]

            sims = (
                self.item_vectors[indices[batch]]
                @ history_vectors
            ).tocsr()

            for row, pos in enumerate(batch):

                lo, hi = sims.indptr[row:row + 2]

                neighbors = sims.indices[lo:hi]
                weights = sims.data[lo:hi]

                # Similarités positives
                # Exclure la vidéo candidate elle-même
                valid = (
                    (weights > 0)
                    & (history[neighbors] != indices[pos])
                )

                neighbors = neighbors[valid]
                weights = weights[valid]

                # Aucune vidéo similaire
                if not len(neighbors):
                    continue

                # Sélectionner jusqu'à K vidéos voisines
                order = np.lexsort(
                    (history[neighbors], -weights)
                )[:self.k]

                neighbors = neighbors[order]
                weights = weights[order]

                # Prédiction par moyenne pondérée
                scores[pos] = (
                    np.dot(weights, ratings[neighbors])
                    / weights.sum()
                )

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

            candidates[
                self.observed[user_idx].indices
            ] = False

        ids = self.video_ids[candidates]

        # Calcul des scores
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
                "Le fichier ne contient pas un ItemKNNModel"
            )

        return model