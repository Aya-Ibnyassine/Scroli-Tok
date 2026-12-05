from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class ItemKNNModel:
    # Limite de memoire du cache dense (384 Mio).
    MAX_CACHE_BYTES = 384 * 1024**2
    # Limite du nombre de cellules traitees dans un bloc de prediction.
    MAX_SCORE_CELLS = 2_000_000

    def __init__(self, k=30, batch_size=128, fallback_shrinkage=0.0,
                 neighbor_shrinkage=0.0, recency_half_life_days=None):
        for name, value in [("k", k), ("batch_size", batch_size)]:
            if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < 1):
                raise ValueError(f"{name} doit être un entier positif")
        for name, value in [("fallback_shrinkage", fallback_shrinkage),
                            ("neighbor_shrinkage", neighbor_shrinkage)]:
            if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} doit être positif ou nul")
        if recency_half_life_days is not None:
            value = recency_half_life_days
            if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or value <= 0):
                raise ValueError("recency_half_life_days doit être positif")
        self.k = int(k)
        self.batch_size = int(batch_size)
        self.fallback_shrinkage = float(fallback_shrinkage)
        self.neighbor_shrinkage = float(neighbor_shrinkage)
        self.recency_half_life_days = recency_half_life_days
        self._similarity_cache = None
        self._cache_checked = False

    def _compute_temporal_weights(self, train):
        if self.recency_half_life_days is None:
            return np.ones(len(train), dtype=np.float32)
        if "timestamp" not in train.columns:
            raise ValueError("La colonne timestamp est obligatoire pour la pondération temporelle")
        timestamps = pd.to_datetime(train["timestamp"], utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("Timestamps invalides")
        if len(timestamps) == 0:
            return np.empty(0, dtype=np.float32)
        ages = (timestamps.max() - timestamps).dt.total_seconds().to_numpy() / 86400.0
        return np.clip(np.exp2(-ages / self.recency_half_life_days), 1e-8, 1.0).astype(np.float32)

    def fit(self, train, items, user_ids, video_ids):
        self._similarity_cache = None
        self._cache_checked = False
        self.user_ids = np.asarray(user_ids, dtype=object)
        self.video_ids = np.asarray(video_ids, dtype=object)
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

        self.observed = csr_matrix((np.ones(len(values), dtype=np.float32),
                                    (rows, cols)), shape=shape)
        if self.recency_half_life_days is None:
            self.matrix = csr_matrix((values, (rows, cols)), shape=shape)
            self.matrix.data /= self.observed.data
            self.observed.data.fill(1)
            self.matrix.eliminate_zeros()
            self.confidence = self.observed
            self.weighted_matrix = self.matrix
        else:
            weights = self._compute_temporal_weights(train)
            self.matrix = csr_matrix((values * weights, (rows, cols)), shape=shape)
            self.confidence = csr_matrix((weights, (rows, cols)), shape=shape)
            self.matrix.data /= self.confidence.data
            self.confidence.data /= self.observed.data
            self.observed.data.fill(1)
            self.matrix.eliminate_zeros()
            self.weighted_matrix = self.matrix.multiply(self.confidence).tocsr()
            self.weighted_matrix.eliminate_zeros()

        totals = np.asarray(self.weighted_matrix.sum(axis=0)).ravel().astype(np.float64)
        counts = np.asarray(self.confidence.sum(axis=0)).ravel().astype(np.float64)
        self.global_mean = float(totals.sum() / counts.sum()) if counts.sum() > 0 else 0.5
        self.video_means = np.full(shape[1], self.global_mean, dtype=np.float32)
        numerator = totals + self.fallback_shrinkage * self.global_mean
        denominator = counts + self.fallback_shrinkage
        np.divide(numerator, denominator, out=self.video_means, where=denominator > 0)
        self.item_vectors = self.weighted_matrix.T.tocsr()
        if min(shape) > 0:
            self.item_vectors = normalize(self.item_vectors, norm="l2", axis=1)
        return self

    def _get_similarity_cache(self):
        # Construit une seule fois par modele, uniquement si necessaire.
        if getattr(self, "_cache_checked", False):
            return getattr(self, "_similarity_cache", None)
        self._similarity_cache = None
        n = len(self.video_ids)
        if n * n * np.dtype(np.float32).itemsize > self.MAX_CACHE_BYTES:
            self._cache_checked = True
            return None
        # Produit sparse par blocs : pas de matrice dense user-item.
        try:
            cache = np.empty((n, n), dtype=np.float32)
            transposed = self.item_vectors.T.tocsr()
            block = max(1, min(256, self.batch_size))
            for start in range(0, n, block):
                stop = min(n, start + block)
                cache[start:stop] = (self.item_vectors[start:stop] @ transposed).toarray()
        except MemoryError:
            # Repli exact, sans cache dense.
            self._cache_checked = True
            return None
        self._similarity_cache = cache
        self._cache_checked = True
        return cache

    @staticmethod
    def _keep_top_k(weights, k):
        # Historique trie par indice croissant. Les egalites sont donc
        # resolues exactement comme lexsort((history, -weights)).
        if weights.shape[1] <= k:
            return
        kth = weights.shape[1] - k
        threshold = np.partition(weights, kth, axis=1)[:, kth]
        keep = weights > threshold[:, None]
        # Si seuil nul, seuls les voisins strictement positifs comptent.
        positive_rows = np.flatnonzero(threshold > 0)
        if positive_rows.size:
            equal = weights[positive_rows] == threshold[positive_rows, None]
            remaining = k - keep[positive_rows].sum(axis=1)
            # Prendre les premiers ex-aequo dans l'ordre des indices.
            keep[positive_rows] |= equal & (np.cumsum(equal, axis=1) <= remaining[:, None])
        weights[~keep] = 0

    def score(self, user_id, candidate_ids):
        indices = np.array([self.video_index.get(v, -1) for v in candidate_ids], dtype=np.int64)
        known = indices >= 0
        scores = np.full(len(indices), self.global_mean, dtype=np.float32)
        scores[known] = self.video_means[indices[known]]
        user_idx = self.user_index.get(user_id)
        if user_idx is None or not known.any():
            return scores
        history = np.sort(self.observed[user_idx].indices)
        if history.size == 0:
            return scores
        ratings = self.matrix[user_idx][:, history].toarray().ravel()
        confidence = getattr(self, "confidence", self.observed)
        shrinkage = getattr(self, "neighbor_shrinkage", 0.0)
        history_confidence = confidence[user_idx][:, history].toarray().ravel()
        cache = self._get_similarity_cache()
        history_vectors = None if cache is not None else self.item_vectors[history].T.tocsr()
        positions = np.flatnonzero(known)
        # Blocs vectorises, bornes en memoire.
        block = max(1, min(max(self.batch_size, 1024), self.MAX_SCORE_CELLS // history.size))
        for start in range(0, len(positions), block):
            batch = positions[start:start + block]
            candidates = indices[batch]
            if cache is not None:
                weights = cache[np.ix_(candidates, history)]
            else:
                weights = (self.item_vectors[candidates] @ history_vectors).toarray()
            # Similarite positive et confiance temporelle, comme avant.
            np.maximum(weights, 0, out=weights)
            weights *= history_confidence[None, :]
            # Exclure la candidate elle-meme, y compris lors de l'evaluation
            # des erreurs de prediction sur des paires deja observees.
            locations = np.searchsorted(history, candidates)
            valid = locations < history.size
            rr = np.flatnonzero(valid)
            rr = rr[history[locations[rr]] == candidates[rr]]
            weights[rr, locations[rr]] = 0
            self._keep_top_k(weights, self.k)
            numerator = np.sum(weights * ratings[None, :], axis=1, dtype=np.float64)
            denominator = np.sum(weights, axis=1, dtype=np.float64)
            fallback = scores[batch].astype(np.float64)
            if shrinkage > 0:
                numerator += shrinkage * fallback
                denominator += shrinkage
            np.divide(numerator, denominator, out=fallback, where=denominator > 0)
            scores[batch] = fallback
        return np.clip(scores, 0, 1)

    def recommend(self, user_id, top_k=10):
        if (isinstance(top_k, (bool, np.bool_))
            or not isinstance(top_k, (int, np.integer)) or top_k < 1):
            raise ValueError("top_k doit être un entier positif")
        candidates = np.ones(len(self.video_ids), dtype=bool)
        user_idx = self.user_index.get(user_id)
        if user_idx is not None:
            candidates[self.observed[user_idx].indices] = False
        ids = self.video_ids[candidates]
        order = np.argsort(-self.score(user_id, ids), kind="stable")[:top_k]
        return ids[order]

    def __getstate__(self):
        # Cache derive et reconstructible : ne pas l'enregistrer dans joblib.
        state = self.__dict__.copy()
        state.pop("_similarity_cache", None)
        state["_cache_checked"] = False
        return state

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("Le fichier ne contient pas un ItemKNNModel")
        return model
