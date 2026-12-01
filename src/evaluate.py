"""
evaluate.py
===========
Évaluation complète et rapide :
1. Prédiction de note (RMSE, MAE, Binary Accuracy)
2. Protocole académique 1-vs-99 (Precision@K, Recall@K, NDCG@K, HitRate@K)
3. Simulation métier Frigo (HitRate@K, Couverture moyenne des ingrédients@5, Ingrédients manquants moyens@5)
"""

from __future__ import annotations

import logging
import random
import time

import numpy as np
import pandas as pd

from src import config
from src.content_based import is_basic_ingredient

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("evaluate")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def binary_accuracy(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = None) -> float:
    threshold = threshold if threshold is not None else config.BINARY_RATING_THRESHOLD
    y_true_bin = (np.asarray(y_true, dtype=float) >= threshold).astype(int)
    y_pred_bin = (np.asarray(y_pred, dtype=float) >= threshold).astype(int)
    return float(np.mean(y_true_bin == y_pred_bin))


def evaluate_rating_prediction(collab_model, test_df: pd.DataFrame) -> dict:
    y_true, y_pred = [], []
    n_skipped = 0

    for row in test_df.itertuples(index=False):
        pred = collab_model.predict(row.user_id, row.recipe_id)
        if pred is None:
            n_skipped += 1
            continue
        y_true.append(row.rating)
        y_pred.append(pred)

    coverage = 1.0 - (n_skipped / len(test_df)) if len(test_df) else 0.0
    if not y_true:
        return {"rmse": None, "mae": None, "binary_accuracy": None, "coverage": coverage, "n_evaluated": 0}

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "binary_accuracy": binary_accuracy(y_true, y_pred),
        "coverage": coverage,
        "n_evaluated": len(y_true),
    }


def precision_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for rid in ranked_ids[:k] if rid in relevant_ids) / k


def recall_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    if not relevant_ids:
        return 0.0
    return sum(1 for rid in ranked_ids[:k] if rid in relevant_ids) / len(relevant_ids)


def ndcg_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, rid in enumerate(ranked_ids[:k]) if rid in relevant_ids)
    n_ideal = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def hit_rate_at_k(ranked_ids: list, relevant_ids: set, k: int) -> float:
    return 1.0 if any(rid in relevant_ids for rid in ranked_ids[:k]) else 0.0


def evaluate_ranking_1_vs_99(
    collab_model,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    all_recipe_ids: list,
    k_list: list[int] = None,
    n_negatives: int = None,
    seed: int = None,
    max_eval_samples: int = 2000,
) -> dict:
    k_list = k_list or config.EVAL_TOP_K_LIST
    n_negatives = n_negatives or config.N_NEGATIVES_1_VS_99
    rng = random.Random(seed if seed is not None else config.RANDOM_SEED)

    pos_test = test_df[test_df["rating"] >= config.BINARY_RATING_THRESHOLD]
    if len(pos_test) > max_eval_samples:
        pos_test = pos_test.sample(n=max_eval_samples, random_state=seed if seed is not None else config.RANDOM_SEED)

    user_seen = train_df.groupby("user_id")["recipe_id"].apply(set).to_dict()
    n_total_recipes = len(all_recipe_ids)

    metrics = {k: {"precision": [], "recall": [], "ndcg": [], "hit_rate": []} for k in k_list}
    n_evaluated = 0

    for row in pos_test.itertuples(index=False):
        user_id, positive_item = row.user_id, row.recipe_id
        if not collab_model.is_known_user(user_id):
            continue

        seen = user_seen.get(user_id, set()) | {positive_item}
        negatives = set()
        while len(negatives) < n_negatives:
            cand = all_recipe_ids[rng.randrange(n_total_recipes)]
            if cand not in seen:
                negatives.add(cand)

        candidates = list(negatives) + [positive_item]
        scored = collab_model.recommend(user_id, candidate_recipe_ids=candidates, top_k=len(candidates))
        if scored.empty:
            continue

        ranked_ids = scored["recipe_id"].tolist()
        relevant = {positive_item}

        n_evaluated += 1
        for k in k_list:
            metrics[k]["precision"].append(precision_at_k(ranked_ids, relevant, k))
            metrics[k]["recall"].append(recall_at_k(ranked_ids, relevant, k))
            metrics[k]["ndcg"].append(ndcg_at_k(ranked_ids, relevant, k))
            metrics[k]["hit_rate"].append(hit_rate_at_k(ranked_ids, relevant, k))

    report = {"n_evaluated": n_evaluated, "n_negatives": n_negatives}
    for k in k_list:
        report[f"precision@{k}"] = float(np.mean(metrics[k]["precision"])) if metrics[k]["precision"] else None
        report[f"recall@{k}"] = float(np.mean(metrics[k]["recall"])) if metrics[k]["recall"] else None
        report[f"ndcg@{k}"] = float(np.mean(metrics[k]["ndcg"])) if metrics[k]["ndcg"] else None
        report[f"hit_rate@{k}"] = float(np.mean(metrics[k]["hit_rate"])) if metrics[k]["hit_rate"] else None
    return report


def _simulate_fridge_ingredients(recipe_ingredients: list[str], rng: random.Random) -> list[str]:
    non_basic = [ing for ing in recipe_ingredients if not is_basic_ingredient(ing)]
    if not non_basic:
        return []
    ratio = rng.uniform(0.70, 0.95)
    n_known = max(1, int(round(len(non_basic) * ratio)))
    return rng.sample(non_basic, min(n_known, len(non_basic)))


def evaluate_frigo_simulation(
    hybrid_model,
    recipes_df: pd.DataFrame,
    k_list: list[int] = None,
    n_samples: int = 200,
    seed: int = None,
) -> dict:
    t0 = time.time()
    k_list = k_list or config.EVAL_TOP_K_LIST
    rng = random.Random(seed if seed is not None else config.RANDOM_SEED)

    eligible = recipes_df[
        recipes_df["ingredients"].apply(lambda lst: len([i for i in lst if not is_basic_ingredient(i)]) >= 2)
    ]
    n_samples = min(n_samples, len(eligible))
    sample_recipes = eligible.sample(n=n_samples, random_state=seed if seed is not None else config.RANDOM_SEED)

    fake_user_id = -1
    metrics = {k: {"recall": [], "ndcg": [], "hit_rate": []} for k in k_list}
    top5_coverages, top5_missing = [], []
    max_k = max(k_list)
    n_simulated = 0

    for row in sample_recipes.itertuples(index=False):
        fridge = _simulate_fridge_ingredients(row.ingredients, rng)
        if not fridge:
            continue

        recs = hybrid_model.recommend(
            user_id=fake_user_id,
            user_ingredients=fridge,
            max_time=None,
            top_k=max_k,
            max_missing_ingredients=max(config.DEFAULT_MAX_MISSING_INGREDIENTS, len(row.ingredients)),
        )
        ranked_ids = [] if recs.empty else recs["recipe_id"].tolist()
        relevant = {row.recipe_id}

        if not recs.empty:
            top5_coverages.append(float(recs["coverage_score"].head(5).mean()))
            top5_missing.append(float(recs["n_missing_ingredients"].head(5).mean()))

        n_simulated += 1
        for k in k_list:
            metrics[k]["recall"].append(recall_at_k(ranked_ids, relevant, k))
            metrics[k]["ndcg"].append(ndcg_at_k(ranked_ids, relevant, k))
            metrics[k]["hit_rate"].append(hit_rate_at_k(ranked_ids, relevant, k))

    elapsed = time.time() - t0
    report = {
        "n_simulated": n_simulated,
        "elapsed_seconds": round(elapsed, 2),
        "avg_coverage@5": float(np.mean(top5_coverages)) if top5_coverages else 0.0,
        "avg_missing_ings@5": float(np.mean(top5_missing)) if top5_missing else 0.0,
    }
    for k in k_list:
        report[f"recall@{k}"] = float(np.mean(metrics[k]["recall"])) if metrics[k]["recall"] else None
        report[f"ndcg@{k}"] = float(np.mean(metrics[k]["ndcg"])) if metrics[k]["ndcg"] else None
        report[f"hit_rate@{k}"] = float(np.mean(metrics[k]["hit_rate"])) if metrics[k]["hit_rate"] else None
    return report


def print_report(title: str, report: dict) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    for key, value in report.items():
        if isinstance(value, float):
            print(f"  {key:<22} : {value:.4f}", flush=True)
        else:
            print(f"  {key:<22} : {value}", flush=True)


def run_full_evaluation() -> None:
    import joblib

    from src.collaborative import CollaborativeRecommender
    from src.content_based import ContentBasedRecommender
    from src.hybrid_recommender import HybridRecommender

    recipes_df = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    train_df = pd.read_parquet(config.TRAIN_INTERACTIONS_PATH)
    test_df = pd.read_parquet(config.TEST_INTERACTIONS_PATH)
    popularity_df = joblib.load(config.POPULARITY_SCORES_PATH)

    collab_model = CollaborativeRecommender.load()
    content_model = ContentBasedRecommender.load()
    hybrid_model = HybridRecommender(content_model, collab_model, recipes_df, popularity_df, train_df)

    rating_report = evaluate_rating_prediction(collab_model, test_df)
    print_report("PREDICTION DE NOTE (Collaborative Filtering)", rating_report)

    ranking_report = evaluate_ranking_1_vs_99(
        collab_model, train_df, test_df, all_recipe_ids=recipes_df["recipe_id"].tolist()
    )
    print_report("PROTOCOLE DE RANKING 1-VS-99 (Collaborative + Popularité)", ranking_report)

    frigo_report = evaluate_frigo_simulation(hybrid_model, recipes_df, n_samples=10)
    print_report("SIMULATION FRIGO (Moteur Hybride, bout-en-bout)", frigo_report)


if __name__ == "__main__":
    run_full_evaluation()