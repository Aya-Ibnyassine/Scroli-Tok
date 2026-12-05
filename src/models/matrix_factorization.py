from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


class MatrixFactorizationModel:
    """ALS régularisé sur les scores observés, avec récence optionnelle."""

    def __init__(
        self,
        n_factors=32,
        n_iters=10,
        reg=0.1,
        random_state=42,
        fallback_shrinkage=0.0,
        recency_half_life_days=None,
    ):
        for name, value in [("n_factors", n_factors), ("n_iters", n_iters)]:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{name} doit être un entier positif")

        for name, value, minimum in [
            ("reg", reg, 0),
            ("fallback_shrinkage", fallback_shrinkage, 0),
        ]:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < minimum
                or (name == "reg" and value == 0)
            ):
                raise ValueError(f"{name} invalide")

        if recency_half_life_days is not None and (
            isinstance(recency_half_life_days, (bool, np.bool_))
            or not isinstance(recency_half_life_days, (int, float, np.integer, np.floating))
            or not np.isfinite(recency_half_life_days)
            or recency_half_life_days <= 0
        ):
            raise ValueError("recency_half_life_days doit être positif et fini")

        self.n_factors = int(n_factors)
        self.n_iters = int(n_iters)
        self.reg = float(reg)
        self.random_state = random_state
        self.fallback_shrinkage = float(fallback_shrinkage)
        self.recency_half_life_days = recency_half_life_days

    # 1. Pondération temporelle
    def _compute_temporal_weights(self, train):
        if "timestamp" not in train.columns:
            raise ValueError("La colonne timestamp est obligatoire pour la récence")

        timestamps = pd.to_datetime(train["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("Timestamps invalides")
        if timestamps.empty:
            return np.empty(0, dtype=np.float32)

        ages_days = (timestamps.max() - timestamps).dt.total_seconds().to_numpy() / 86400.0
        weights = np.exp2(-ages_days / self.recency_half_life_days)
        return np.clip(weights, 1e-8, 1.0).astype(np.float32)

    # 2. Entraînement
    def fit(self, train, items, user_ids, video_ids):
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.video_ids = np.asarray(video_ids, dtype=object)

        if self.user_ids.ndim != 1 or self.video_ids.ndim != 1:
            raise ValueError("Les identifiants doivent former des tableaux 1D")

        self.user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self.video_index = {vid: i for i, vid in enumerate(self.video_ids)}
        shape = (len(self.user_ids), len(self.video_ids))

        if len(self.user_index) != shape[0] or len(self.video_index) != shape[1]:
            raise ValueError("Identifiants dupliqués")

        rows = train["user_id"].map(self.user_index)
        cols = train["video_id"].map(self.video_index)
        if rows.isna().any() or cols.isna().any():
            raise ValueError("Identifiants absents des mappings")

        rows = rows.to_numpy(dtype=np.int32)
        cols = cols.to_numpy(dtype=np.int32)
        values = train["score"].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Scores invalides")

        counts = csr_matrix(
            (np.ones(len(values), dtype=np.float32), (rows, cols)), shape=shape
        )
        self.observed = counts.astype(bool)

        confidence = None
        if self.recency_half_life_days is None:
            ratings = csr_matrix((values, (rows, cols)), shape=shape)
            ratings.data /= counts.data
        else:
            weights = self._compute_temporal_weights(train)
            ratings = csr_matrix((values * weights, (rows, cols)), shape=shape)
            confidence = csr_matrix((weights, (rows, cols)), shape=shape)

            # Moyenne pondérée des répétitions, puis confiance moyenne par paire.
            ratings.data /= confidence.data
            confidence.data /= counts.data

        del counts
        # Ne pas éliminer les zéros : un score zéro observé est une observation.
        item_counts = np.asarray(self.observed.sum(axis=0)).ravel()
        self.active_users = np.diff(self.observed.indptr) > 0
        self.active_items = item_counts > 0

        # 3. Moyennes de secours (cold start)
        if confidence is None:
            self.global_mean = float(ratings.data.mean()) if ratings.nnz else 0.5
            totals = np.asarray(ratings.sum(axis=0)).ravel()
            support = item_counts
        else:
            totals = np.asarray(ratings.multiply(confidence).sum(axis=0)).ravel().astype(np.float64)
            support = np.asarray(confidence.sum(axis=0)).ravel().astype(np.float64)
            self.global_mean = float(totals.sum() / support.sum()) if support.sum() else 0.5

        self.video_means = np.full(shape[1], self.global_mean, dtype=np.float32)
        lam = self.fallback_shrinkage
        np.divide(
            totals + lam * self.global_mean,
            support + lam,
            out=self.video_means,
            where=(support + lam) > 0,
        )

        # 4. Initialisation des facteurs latents
        rng = np.random.default_rng(self.random_state)
        self.P = np.zeros((shape[0], self.n_factors), dtype=np.float32)
        self.Q = rng.normal(0, 0.1, (shape[1], self.n_factors)).astype(np.float32)
        self.Q[~self.active_items] = 0
        if ratings.nnz == 0:
            return self

        item_ratings = ratings.T.tocsr()
        item_confidence = confidence.T.tocsr() if confidence is not None else None
        regularizer = self.reg * np.eye(self.n_factors, dtype=np.float32)

        # 5. Alternating Least Squares
        with threadpool_limits(limits=1, user_api="blas"):
            for _ in range(self.n_iters):
                self._update(ratings, self.P, self.Q, regularizer, confidence)
                self._update(item_ratings, self.Q, self.P, regularizer, item_confidence)
        return self

    # 6. Moindres carrés pondérés
    def _update(self, ratings, target, fixed, regularizer, confidence=None):
        for i in range(ratings.shape[0]):
            lo, hi = ratings.indptr[i:i + 2]
            if lo == hi:
                target[i] = 0
                continue

            X = fixed[ratings.indices[lo:hi]]
            y = ratings.data[lo:hi] - self.global_mean

            if confidence is None:
                A = X.T @ X + regularizer
                b = X.T @ y
            else:
                # Les matrices CSR partagent le même support, zéros inclus.
                w = confidence.data[lo:hi]
                A = X.T @ (w[:, None] * X) + regularizer
                b = X.T @ (w * y)

            target[i] = np.linalg.solve(A, b)

    # 7. Prédiction des scores normalisés
    def score(self, user_id, candidate_ids):
        indices = np.array([self.video_index.get(v, -1) for v in candidate_ids], dtype=np.int64)
        known = indices >= 0
        scores = np.full(len(indices), self.global_mean, dtype=np.float32)
        scores[known] = self.video_means[indices[known]]

        u = self.user_index.get(user_id)
        if u is None or not self.active_users[u]:
            return scores

        positions = np.flatnonzero(known)
        positions = positions[self.active_items[indices[positions]]]
        scores[positions] = self.global_mean + self.Q[indices[positions]] @ self.P[u]
        return np.clip(scores, 0, 1)

    # 8. Recommandations Top-K
    def recommend(self, user_id, top_k=10):
        if (
            isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer))
            or top_k < 1
        ):
            raise ValueError("top_k doit être un entier positif")

        mask = np.ones(len(self.video_ids), dtype=bool)
        u = self.user_index.get(user_id)
        if u is not None:
            mask[self.observed[u].indices] = False
        ids = self.video_ids[mask]
        scores = self.score(user_id, ids)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return ids[order]

    # 9. Sauvegarde et chargement
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("Le fichier ne contient pas un MatrixFactorizationModel")
        return model
