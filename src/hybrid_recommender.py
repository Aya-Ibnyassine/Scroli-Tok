"""
hybrid_recommender.py
======================
Moteur hybride optimisé : fusionne content-based, collaboratif et popularité
bayésienne avec contraintes strictes pré-indexées.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src import config
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("hybrid_recommender")


def _min_max_normalize(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr
    min_v, max_v = float(np.min(arr)), float(np.max(arr))
    if np.isnan(min_v) or np.isnan(max_v) or (max_v - min_v) < 1e-9:
        return np.full(len(arr), 0.5, dtype=np.float32)
    return ((arr - min_v) / (max_v - min_v)).astype(np.float32)


class HybridRecommender:
    """Moteur de recommandation hybride pondéré, rapide et sans goulot d'étranglement."""

    def __init__(
        self,
        content_model: ContentBasedRecommender,
        collab_model: CollaborativeRecommender,
        recipes_df: pd.DataFrame,
        popularity_df: pd.DataFrame,
        train_interactions_df: pd.DataFrame,
    ):
        self.content_model = content_model
        self.collab_model = collab_model
        self.recipes_df = recipes_df.reset_index(drop=True)

        # Dictionnaire O(1) pour les scores de popularité bayésienne
        pop_indexed = popularity_df.set_index("recipe_id")
        self._default_popularity = (
            float(pop_indexed["bayesian_score"].mean()) if len(pop_indexed) else 3.0
        )
        self._pop_dict: dict[int, float] = pop_indexed["bayesian_score"].to_dict()

        # Pré-calcul du masque Halal une seule fois au démarrage
        def _is_halal(ingredients: list[str]) -> bool:
            joined = " | ".join(ing.lower() for ing in ingredients)
            return not any(bad in joined for bad in config.HALAL_BLACKLIST)

        self._halal_mask: np.ndarray = self.recipes_df["ingredients"].apply(_is_halal).to_numpy()
        self._minutes_arr: np.ndarray = self.recipes_df["minutes"].to_numpy()
        self._recipe_ids_arr: np.ndarray = self.recipes_df["recipe_id"].to_numpy()

        # Comptage interactions train par utilisateur
        self._user_interaction_counts: dict[int, int] = (
            train_interactions_df.groupby("user_id").size().to_dict()
        )

    def _n_user_interactions(self, user_id: int) -> int:
        return int(self._user_interaction_counts.get(user_id, 0))

    def _is_cold_start(self, user_id: int) -> bool:
        return self._n_user_interactions(user_id) < config.COLD_START_MIN_INTERACTIONS

    def _get_weights(self, is_cold_start: bool, collab_available: bool) -> tuple[float, float, float]:
        if is_cold_start or not collab_available:
            w_content = config.HYBRID_COLD_START_WEIGHT_CONTENT
            w_collab = 0.0
            w_pop = config.HYBRID_COLD_START_WEIGHT_POPULARITY
            if not collab_available and not is_cold_start:
                w_content = config.HYBRID_WEIGHT_CONTENT + config.HYBRID_WEIGHT_COLLABORATIVE
                w_pop = config.HYBRID_WEIGHT_POPULARITY
        else:
            w_content = config.HYBRID_WEIGHT_CONTENT
            w_collab = config.HYBRID_WEIGHT_COLLABORATIVE
            w_pop = config.HYBRID_WEIGHT_POPULARITY

        total = w_content + w_collab + w_pop
        return w_content / total, w_collab / total, w_pop / total

    def _filter_hard_constraints(
        self,
        max_time: int | None,
        halal_only: bool,
        required_tags: list[str] | None,
    ) -> list[int] | None:
        """Retourne les `recipe_id` respectant les contraintes dures (None = tout le catalogue)."""
        if max_time is None and not halal_only and not required_tags:
            return None

        mask = np.ones(len(self.recipes_df), dtype=bool)
        if max_time is not None:
            mask &= (self._minutes_arr <= max_time)
        if halal_only:
            mask &= self._halal_mask

        if required_tags:
            wanted = {t.lower() for t in required_tags}
            sub_tags = self.recipes_df.loc[mask, "tags"]
            tag_ok = sub_tags.apply(
                lambda tags: wanted.issubset({t.lower() for t in tags}) if isinstance(tags, list) else False
            ).to_numpy()
            valid_indices = np.where(mask)[0][tag_ok]
            return self._recipe_ids_arr[valid_indices].tolist()

        return self._recipe_ids_arr[mask].tolist()

    def recommend(
        self,
        user_id: int,
        user_ingredients: list[str],
        max_time: int | None = None,
        preference_text: str = "",
        halal_only: bool = False,
        required_tags: list[str] | None = None,
        max_missing_ingredients: int | None = None,
        top_k: int | None = None,
    ) -> pd.DataFrame:
        top_k = top_k or config.DEFAULT_TOP_K
        max_missing_ingredients = (
            max_missing_ingredients
            if max_missing_ingredients is not None
            else config.DEFAULT_MAX_MISSING_INGREDIENTS
        )

        # 1) Contraintes dures
        candidate_ids = self._filter_hard_constraints(max_time, halal_only, required_tags)
        if candidate_ids is not None and len(candidate_ids) == 0:
            return pd.DataFrame()

        # 2) Score content-based
        content_scores = self.content_model.score_recipes(
            user_ingredients=user_ingredients,
            preference_text=preference_text,
            candidate_recipe_ids=candidate_ids,
        )

        # 3) Filtrage sur le nombre maximum d'ingrédients manquants
        content_scores = content_scores[
            content_scores["n_missing_ingredients"] <= max_missing_ingredients
        ].reset_index(drop=True)
        if content_scores.empty:
            return pd.DataFrame()

        # Pré-filtrage rapide sur le top-500 content-based pour éviter de scorer 40 000 items inutilement
        pool_size = max(500, top_k * 20)
        content_scores = content_scores.head(pool_size).reset_index(drop=True)

        # 4) Poids hybrides
        is_cold = self._is_cold_start(user_id)
        collab_available = (not is_cold) and self.collab_model.is_known_user(user_id)
        w_content, w_collab, w_pop = self._get_weights(is_cold, collab_available)

        remaining_ids = content_scores["recipe_id"].tolist()

        # 5) Score collaboratif
        if collab_available:
            collab_df = self.collab_model.recommend(user_id, candidate_recipe_ids=remaining_ids, top_k=len(remaining_ids))
            collab_map = dict(zip(collab_df["recipe_id"], collab_df["predicted_rating"]))
            default_r = self.global_mean_rating()
            preds = np.array([collab_map.get(rid, default_r) for rid in remaining_ids], dtype=np.float32)
            collab_scores = (preds - 1.0) / 4.0
        else:
            collab_scores = np.zeros(len(remaining_ids), dtype=np.float32)

        # 6) Score de popularité bayésienne
        pop_raw = np.array([self._pop_dict.get(rid, self._default_popularity) for rid in remaining_ids], dtype=np.float32)
        pop_norm = _min_max_normalize(pop_raw)

        # 7) Fusion finale
        hybrid_score = (
            w_content * content_scores["content_score"].to_numpy()
            + w_collab * collab_scores
            + w_pop * pop_norm
        )

        content_scores["collaborative_score"] = collab_scores
        content_scores["popularity_score"] = pop_norm
        content_scores["hybrid_score"] = hybrid_score
        content_scores["is_cold_start"] = is_cold
        content_scores["weights_used"] = [{"content": w_content, "collaborative": w_collab, "popularity": w_pop}] * len(content_scores)

        top_df = content_scores.sort_values("hybrid_score", ascending=False).head(top_k).reset_index(drop=True)
        meta_cols = ["recipe_id", "name", "minutes", "tags"]
        return top_df.merge(self.recipes_df[meta_cols], on="recipe_id", how="left")

    def global_mean_rating(self) -> float:
        return float(getattr(self.collab_model, "global_mean", 3.0) or 3.0)