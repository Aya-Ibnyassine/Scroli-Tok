from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


class MatrixFactorizationModel:

    def __init__(
        self,
        n_factors=32,
        n_iters=10,
        reg=0.1,
        random_state=42
    ):

        for name, value in [
            ("n_factors", n_factors),
            ("n_iters", n_iters)
        ]:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(
                    f"{name} doit être un entier positif"
                )

        if not np.isfinite(reg) or reg <= 0:
            raise ValueError(
                "reg doit être strictement positif et fini"
            )

        self.n_factors = n_factors
        self.n_iters = n_iters
        self.reg = reg
        self.random_state = random_state

    # ==========================================
    # Entraînement du modèle
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        # Identifiants numériques et textuels
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.video_ids = np.asarray(video_ids, dtype=object)

        if self.user_ids.ndim != 1 or self.video_ids.ndim != 1:
            raise ValueError(
                "Les identifiants doivent former des tableaux 1D"
            )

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
            raise ValueError(
                "Identifiants absents des mappings"
            )

        rows = rows.to_numpy(dtype=np.int32)
        cols = cols.to_numpy(dtype=np.int32)

        values = train["score"].to_numpy(dtype=np.float32)

        if (
            not np.isfinite(values).all()
            or np.any((values < 0) | (values > 1))
        ):
            raise ValueError("Scores invalides")

        # Matrice creuse des scores observés
        ratings = csr_matrix(
            (values, (rows, cols)),
            shape=shape
        )

        # Nombre d'interactions observées
        counts = csr_matrix(
            (
                np.ones(len(values), dtype=np.float32),
                (rows, cols)
            ),
            shape=shape
        )

        # Moyenne des interactions répétées
        ratings.data /= counts.data

        # Conserver les interactions réellement observées
        self.observed = counts.astype(bool)

        del counts

        # Moyenne globale du train
        # Fallback de 0.5 en l'absence d'interactions
        self.global_mean = (
            float(ratings.data.mean())
            if ratings.nnz
            else 0.5
        )

        # Nombre d'observations par vidéo
        item_counts = np.asarray(
            self.observed.sum(axis=0)
        ).ravel()

        # Scores moyens des vidéos pour le Cold Start
        self.video_means = np.full(
            shape[1],
            self.global_mean,
            dtype=np.float32
        )

        np.divide(
            np.asarray(ratings.sum(axis=0)).ravel(),
            item_counts,
            out=self.video_means,
            where=item_counts > 0
        )

        # Identifier les utilisateurs et vidéos actifs
        self.active_users = (
            np.diff(ratings.indptr) > 0
        )

        self.active_items = item_counts > 0

        # ======================================
        # Initialisation des facteurs latents
        # ======================================

        rng = np.random.default_rng(
            self.random_state
        )

        # Facteurs latents des utilisateurs
        self.P = np.zeros(
            (shape[0], self.n_factors),
            dtype=np.float32
        )

        # Facteurs latents des vidéos
        self.Q = rng.normal(
            0,
            0.1,
            (shape[1], self.n_factors)
        ).astype(np.float32)

        # Annuler les facteurs des vidéos sans interactions
        self.Q[~self.active_items] = 0

        # Aucun apprentissage possible sans observations
        if ratings.nnz == 0:
            return self

        # Transposition pour optimiser les vidéos
        item_ratings = ratings.T.tocsr()

        # Matrice de régularisation
        regularizer = self.reg * np.eye(
            self.n_factors,
            dtype=np.float32
        )

        # ======================================
        # Apprentissage ALS
        # ======================================

        with threadpool_limits(
            limits=1,
            user_api="blas"
        ):

            for _ in range(self.n_iters):

                # Fixer Q et optimiser P
                self._update(
                    ratings,
                    self.P,
                    self.Q,
                    regularizer
                )

                # Fixer P et optimiser Q
                self._update(
                    item_ratings,
                    self.Q,
                    self.P,
                    regularizer
                )

        return self

    # ==========================================
    # Mise à jour des facteurs latents
    # ==========================================

    def _update(
        self,
        ratings,
        target,
        fixed,
        regularizer
    ):

        for i in range(ratings.shape[0]):

            lo, hi = ratings.indptr[i:i + 2]

            # Aucune interaction observée
            if lo == hi:
                target[i] = 0
                continue

            # Facteurs des entités réellement observées
            X = fixed[
                ratings.indices[lo:hi]
            ]

            # Scores observés centrés
            y = (
                ratings.data[lo:hi]
                - self.global_mean
            )

            # Moindres carrés régularisés
            A = X.T @ X + regularizer

            b = X.T @ y

            # Résolution du système linéaire
            target[i] = np.linalg.solve(A, b)

    # ==========================================
    # Prédiction des scores
    # ==========================================

    def score(self, user_id, candidate_ids):

        # Récupérer les indices des vidéos candidates
        indices = np.array(
            [
                self.video_index.get(v, -1)
                for v in candidate_ids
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

        u = self.user_index.get(user_id)

        # Nouvel utilisateur ou utilisateur sans historique
        if u is None or not self.active_users[u]:
            return scores

        # Sélectionner les vidéos actives
        positions = np.flatnonzero(known)

        positions = positions[
            self.active_items[indices[positions]]
        ]

        # Produit scalaire des facteurs latents
        scores[positions] = (
            self.global_mean
            + self.Q[indices[positions]] @ self.P[u]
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

        mask = np.ones(
            len(self.video_ids),
            dtype=bool
        )

        u = self.user_index.get(user_id)

        # Exclure les vidéos déjà observées
        if u is not None:

            mask[
                self.observed[u].indices
            ] = False

        ids = self.video_ids[mask]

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
                "Le fichier ne contient pas un "
                "MatrixFactorizationModel"
            )

        return model