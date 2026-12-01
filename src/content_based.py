"""
content_based.py
=================
Filtrage basé sur le contenu (Content-Based Filtering) optimisé.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("content_based")


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_ingredient(raw: str) -> str:
    text = _strip_accents(raw.lower().strip())
    text = re.sub(r"[^a-z0-9\s'-]", " ", text)
    return " ".join(text.split())


def translate_ingredients_to_english(user_ingredients: list[str]) -> set[str]:
    translated = set()
    for raw in user_ingredients:
        normalized = normalize_ingredient(raw)
        if not normalized:
            continue
        if normalized in config.FR_TO_EN_INGREDIENTS:
            translated.add(config.FR_TO_EN_INGREDIENTS[normalized])
            continue
        matched_any = False
        for fr_term, en_term in config.FR_TO_EN_INGREDIENTS.items():
            if fr_term in normalized:
                translated.add(en_term)
                matched_any = True
        if not matched_any:
            translated.add(normalized)
    return translated


def is_basic_ingredient(ingredient: str) -> bool:
    normalized = normalize_ingredient(ingredient)
    return any(basic in normalized for basic in config.BASIC_INGREDIENTS)


@dataclass
class CoverageResult:
    coverage_score: float
    n_required: int
    n_matched: int
    missing_ingredients: list[str] = field(default_factory=list)


class ContentBasedRecommender:
    """Recommandeur Content-Based avec index pré-normalisé en mémoire."""

    def __init__(self, method: str | None = None):
        self.method: str = method or config.CONTENT_VECTORIZATION_METHOD
        self.vectorizer: TfidfVectorizer | None = None
        self.doc_matrix = None
        self.embedding_model = None
        self.recipes_df: pd.DataFrame | None = None

        # Pré-calculs rapides en mémoire (listes alignées sur self.recipes_df)
        self._recipe_id_to_idx: dict[int, int] = {}
        self._req_raw_list: list[list[str]] = []
        self._req_norm_list: list[list[str]] = []
        self._is_fitted: bool = False

    def _build_corpus(self, recipes_df: pd.DataFrame) -> list[str]:
        def _row_to_text(row) -> str:
            tags = " ".join(row["tags"]) if isinstance(row["tags"], list) else ""
            ingredients = " ".join(row["ingredients"]) if isinstance(row["ingredients"], list) else ""
            return f"{row['name']} {tags} {ingredients} {row.get('description', '')}"

        return recipes_df.apply(_row_to_text, axis=1).tolist()

    def _precompute_ingredients(self) -> None:
        """Pré-normalise une seule fois tous les ingrédients non basiques."""
        self._recipe_id_to_idx = {
            int(rid): idx for idx, rid in enumerate(self.recipes_df["recipe_id"].tolist())
        }
        self._req_raw_list = []
        self._req_norm_list = []
        for ings in self.recipes_df["ingredients"].tolist():
            req_raw = [ing for ing in ings if not is_basic_ingredient(ing)]
            req_norm = [normalize_ingredient(ing) for ing in req_raw]
            self._req_raw_list.append(req_raw)
            self._req_norm_list.append(req_norm)

    def fit(self, recipes_df: pd.DataFrame) -> "ContentBasedRecommender":
        logger.info("Entraînement du modèle content-based (méthode=%s) sur %d recettes...", self.method, len(recipes_df))
        self.recipes_df = recipes_df.reset_index(drop=True)
        self._precompute_ingredients()
        corpus = self._build_corpus(self.recipes_df)

        if self.method == "embeddings":
            try:
                from sentence_transformers import SentenceTransformer

                self.embedding_model = SentenceTransformer(config.SENTENCE_TRANSFORMER_MODEL)
                self.doc_matrix = self.embedding_model.encode(
                    corpus, show_progress_bar=True, batch_size=64, normalize_embeddings=True
                )
            except ImportError:
                logger.warning("`sentence-transformers` absent : bascule sur TF-IDF.")
                self.method = "tfidf"

        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(
                max_features=config.TFIDF_MAX_FEATURES,
                ngram_range=config.TFIDF_NGRAM_RANGE,
                min_df=config.TFIDF_MIN_DF,
                stop_words="english",
            )
            self.doc_matrix = self.vectorizer.fit_transform(corpus)

        self._is_fitted = True
        logger.info("Modèle content-based entraîné (matrice shape=%s).", getattr(self.doc_matrix, "shape", None))
        return self

    def _semantic_scores_for_query(self, query_text: str) -> np.ndarray:
        if not query_text or not query_text.strip():
            return np.zeros(self.doc_matrix.shape[0], dtype=np.float32)

        if self.method == "embeddings" and self.embedding_model is not None:
            query_vec = self.embedding_model.encode([query_text], normalize_embeddings=True)
            sims = cosine_similarity(query_vec, self.doc_matrix)[0]
        else:
            query_vec = self.vectorizer.transform([query_text])
            sims = cosine_similarity(query_vec, self.doc_matrix)[0]

        min_s, max_s = sims.min(), sims.max()
        if max_s - min_s < 1e-9:
            return np.zeros_like(sims)
        return (sims - min_s) / (max_s - min_s)

    def score_recipes(
        self,
        user_ingredients: list[str],
        preference_text: str = "",
        candidate_recipe_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Le modèle content-based doit être entraîné via .fit() avant utilisation.")

        # Compatibilité avec d'anciens modèles chargés depuis le disque
        if not hasattr(self, "_req_norm_list") or not self._req_norm_list:
            self._precompute_ingredients()

        if candidate_recipe_ids is not None:
            indices = [self._recipe_id_to_idx[int(rid)] for rid in candidate_recipe_ids if int(rid) in self._recipe_id_to_idx]
        else:
            indices = list(range(len(self.recipes_df)))

        user_ingredients_en = list(translate_ingredients_to_english(user_ingredients))
        n_user_ings = max(1, len(user_ingredients_en))

        # Si aucune préférence textuelle n'est donnée, on utilise les ingrédients comme requête TF-IDF secondaire
        effective_query = preference_text.strip() if preference_text and preference_text.strip() else " ".join(user_ingredients_en)
        semantic_scores_full = self._semantic_scores_for_query(effective_query)

        recipe_ids_col = self.recipes_df["recipe_id"].to_numpy()
        out_rids = np.empty(len(indices), dtype=np.int64)
        out_content = np.empty(len(indices), dtype=np.float32)
        out_cov = np.empty(len(indices), dtype=np.float32)
        out_sem = np.empty(len(indices), dtype=np.float32)
        out_n_miss = np.empty(len(indices), dtype=np.int32)
        out_miss_list: list[list[str]] = []

        for pos, idx in enumerate(indices):
            req_raw = self._req_raw_list[idx]
            req_norm = self._req_norm_list[idx]
            n_req = len(req_norm)

            if n_req == 0:
                recipe_cov = 1.0
                fridge_util = 0.0
                missing = []
            else:
                missing = []
                n_matched = 0
                used_user_ings = set()
                for r_raw, r_norm in zip(req_raw, req_norm):
                    matched_u = None
                    for u_ing in user_ingredients_en:
                        if (u_ing in r_norm) or (r_norm in u_ing):
                            matched_u = u_ing
                            break
                    if matched_u is not None:
                        n_matched += 1
                        used_user_ings.add(matched_u)
                    else:
                        missing.append(r_raw)

                # Faisabilité (part des ingrédients de la recette possédés)
                recipe_cov = n_matched / n_req
                # Utilisation du frigo (part des ingrédients du frigo exploités)
                fridge_util = len(used_user_ings) / n_user_ings

            # Score combiné : évite que les recettes à 2 ingrédients écrasent les recettes complètes
            combined_ing_score = 0.65 * recipe_cov + 0.35 * fridge_util
            sem_score = float(semantic_scores_full[idx])

            w_cov = max(config.CONTENT_COVERAGE_WEIGHT, 0.80)
            w_sem = 1.0 - w_cov
            final_score = w_cov * combined_ing_score + w_sem * sem_score

            out_rids[pos] = recipe_ids_col[idx]
            out_content[pos] = final_score
            out_cov[pos] = recipe_cov
            out_sem[pos] = sem_score
            out_n_miss[pos] = len(missing)
            out_miss_list.append(missing)

        result = pd.DataFrame({
            "recipe_id": out_rids,
            "content_score": out_content,
            "coverage_score": out_cov,
            "semantic_score": out_sem,
            "n_missing_ingredients": out_n_miss,
            "missing_ingredients": out_miss_list,
        })
        return result.sort_values("content_score", ascending=False).reset_index(drop=True)

    def get_similar_recipes(self, recipe_id: int, top_k: int = 10) -> pd.DataFrame:
        if not self._is_fitted:
            raise RuntimeError("Le modèle content-based doit être entraîné via .fit() avant utilisation.")
        if recipe_id not in self._recipe_id_to_idx:
            raise KeyError(f"recipe_id={recipe_id} introuvable dans le corpus entraîné.")
        idx = self._recipe_id_to_idx[recipe_id]

        if self.method == "embeddings":
            sims = cosine_similarity(self.doc_matrix[idx : idx + 1], self.doc_matrix)[0]
        else:
            sims = cosine_similarity(self.doc_matrix[idx], self.doc_matrix)[0]

        order = np.argsort(-sims)
        order = order[order != idx][:top_k]
        out = self.recipes_df.iloc[order][["recipe_id", "name"]].copy()
        out["similarity"] = sims[order]
        return out.reset_index(drop=True)

    def save(self, path=None) -> None:
        path = path or config.CONTENT_MODEL_PATH
        joblib.dump(self, path)
        logger.info("Modèle content-based sauvegardé dans %s", path)

    @staticmethod
    def load(path=None) -> "ContentBasedRecommender":
        path = path or config.CONTENT_MODEL_PATH
        return joblib.load(path)


if __name__ == "__main__":
    from src.content_based import ContentBasedRecommender

    recipes = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    model = ContentBasedRecommender().fit(recipes)
    model.save()