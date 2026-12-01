"""
collaborative.py
=================
Filtrage collaboratif par factorisation matricielle (SVD / NMF) enrichi
par un prior de popularité implicite pour le classement Top-K.
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.decomposition import NMF

from src import config

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("collaborative")


class CollaborativeRecommender:
    """Recommandeur collaboratif par factorisation matricielle (SVD ou NMF)."""

    def __init__(self, method: str | None = None, n_factors: int | None = None):
        self.method: str = method or config.COLLAB_METHOD
        self.n_factors: int = n_factors or config.COLLAB_N_FACTORS

        self.user_id_map: dict[int, int] = {}
        self.item_id_map: dict[int, int] = {}
        self.inv_user_id_map: dict[int, int] = {}
        self.inv_item_id_map: dict[int, int] = {}

        self.global_mean: float = 0.0
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.user_biases: np.ndarray | None = None
        self.item_popularity_prior: np.ndarray | None = None

        self._is_fitted: bool = False

    def _build_sparse_matrix(self, interactions_df: pd.DataFrame) -> csr_matrix:
        user_ids = sorted(interactions_df["user_id"].unique())
        item_ids = sorted(interactions_df["recipe_id"].unique())

        self.user_id_map = {uid: idx for idx, uid in enumerate(user_ids)}
        self.item_id_map = {iid: idx for idx, iid in enumerate(item_ids)}
        self.inv_user_id_map = {idx: uid for uid, idx in self.user_id_map.items()}
        self.inv_item_id_map = {idx: iid for iid, idx in self.item_id_map.items()}

        rows = interactions_df["user_id"].map(self.user_id_map).to_numpy()
        cols = interactions_df["recipe_id"].map(self.item_id_map).to_numpy()
        values = interactions_df["rating"].to_numpy(dtype=float)

        return csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(item_ids)))

    def fit(self, interactions_df: pd.DataFrame) -> "CollaborativeRecommender":
        logger.info(
            "Entraînement du modèle collaboratif (%s, n_factors=%d) sur %d interactions...",
            self.method, self.n_factors, len(interactions_df),
        )
        matrix = self._build_sparse_matrix(interactions_df)
        self.global_mean = float(interactions_df["rating"].mean())

        n_users, n_items = matrix.shape
        # Calcul du prior de popularité log-normalisé [0, 1] par item
        item_counts = np.asarray(matrix.getnnz(axis=0), dtype=np.float32)
        log_pop = np.log1p(item_counts)
        self.item_popularity_prior = log_pop / max(float(log_pop.max()), 1e-9)

        k = min(self.n_factors, min(n_users, n_items) - 1)
        k = max(k, 1)

        if self.method == "svd":
            user_sums = np.asarray(matrix.sum(axis=1)).flatten()
            user_counts = np.diff(matrix.tocsr().indptr)
            user_counts[user_counts == 0] = 1
            self.user_biases = user_sums / user_counts

            coo = matrix.tocoo()
            centered_vals = coo.data - self.user_biases[coo.row]
            matrix_centered = csr_matrix((centered_vals, (coo.row, coo.col)), shape=matrix.shape)

            u, sigma, vt = svds(matrix_centered.asfptype(), k=k)
            order = np.argsort(-sigma)
            sigma, u, vt = sigma[order], u[:, order], vt[order, :]

            self.user_factors = u * np.sqrt(sigma)
            self.item_factors = vt.T * np.sqrt(sigma)

        elif self.method == "nmf":
            model = NMF(
                n_components=k,
                init="nndsvda",
                max_iter=config.COLLAB_NMF_MAX_ITER,
                random_state=config.RANDOM_SEED,
            )
            self.user_factors = model.fit_transform(matrix)
            self.item_factors = model.components_.T
            self.user_biases = np.zeros(n_users)
        else:
            raise ValueError(f"Méthode collaborative inconnue : {self.method!r}")

        self._is_fitted = True
        logger.info("Modèle collaboratif entraîné : %d utilisateurs, %d items, %d facteurs latents.", n_users, n_items, k)
        return self

    def predict(self, user_id: int, recipe_id: int) -> float | None:
        """Prédiction de note pure (pour RMSE / MAE / Binary Accuracy)."""
        if not self._is_fitted:
            raise RuntimeError("Le modèle collaboratif doit être entraîné via .fit() avant utilisation.")
        if user_id not in self.user_id_map or recipe_id not in self.item_id_map:
            return None

        u_idx = self.user_id_map[user_id]
        i_idx = self.item_id_map[recipe_id]
        pred = float(np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))

        if self.method == "svd":
            pred += self.user_biases[u_idx]

        return float(np.clip(pred, 1.0, 5.0))

    def recommend(
        self, user_id: int, candidate_recipe_ids: list[int] | None = None, top_k: int = 10
    ) -> pd.DataFrame:
        """Classement Top-K combinant note prédite et popularité implicite."""
        if not self._is_fitted:
            raise RuntimeError("Le modèle collaboratif doit être entraîné via .fit() avant utilisation.")
        if user_id not in self.user_id_map:
            return pd.DataFrame(columns=["recipe_id", "predicted_rating", "ranking_score"])

        u_idx = self.user_id_map[user_id]
        if candidate_recipe_ids is None:
            candidate_items = list(self.item_id_map.keys())
        else:
            candidate_items = [rid for rid in candidate_recipe_ids if rid in self.item_id_map]

        if not candidate_items:
            return pd.DataFrame(columns=["recipe_id", "predicted_rating", "ranking_score"])

        item_indices = np.array([self.item_id_map[rid] for rid in candidate_items], dtype=np.int32)
        preds = self.user_factors[u_idx] @ self.item_factors[item_indices].T
        if self.method == "svd":
            preds = preds + self.user_biases[u_idx]
        preds = np.clip(preds, 1.0, 5.0)

        # Score de classement : départage les ex-aequo 4.9/5 grâce au prior implicite
        if hasattr(self, "item_popularity_prior") and self.item_popularity_prior is not None:
            pop_prior = self.item_popularity_prior[item_indices]
            rank_score = 0.75 * ((preds - 1.0) / 4.0) + 0.25 * pop_prior
        else:
            rank_score = (preds - 1.0) / 4.0

        result = pd.DataFrame({
            "recipe_id": candidate_items,
            "predicted_rating": preds,
            "ranking_score": rank_score,
        })
        return result.sort_values("ranking_score", ascending=False).head(top_k).reset_index(drop=True)

    def is_known_user(self, user_id: int) -> bool:
        return user_id in self.user_id_map

    def save(self, path=None) -> None:
        path = path or config.COLLAB_MODEL_PATH
        joblib.dump(self, path)
        logger.info("Modèle collaboratif sauvegardé dans %s", path)

    @staticmethod
    def load(path=None) -> "CollaborativeRecommender":
        path = path or config.COLLAB_MODEL_PATH
        return joblib.load(path)


if __name__ == "__main__":
    from src.collaborative import CollaborativeRecommender

    train_df = pd.read_parquet(config.TRAIN_INTERACTIONS_PATH)
    model = CollaborativeRecommender().fit(train_df)
    model.save()