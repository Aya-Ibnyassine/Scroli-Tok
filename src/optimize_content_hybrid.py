"""Optimisation Offline Content-Based et Hybrid, exclusivement sur Validation.

Usage: python -m src.optimize_content_hybrid --stage content|hybrid|all
Les artefacts selectionnes sont ecrits aux chemins standards du projet.
"""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from src.config import (
    TRAIN_PATH, VALIDATION_PATH, ITEMS_PATH, TRAIN_OBSERVED_PATH,
    USER_IDS_PATH, VIDEO_IDS_PATH, METRICS_DIR, CONTENT_MODEL_PATH,
    HYBRID_MODEL_PATH, create_directories,
)
from src.models.content_based import ContentBasedModel
from src.models.hybrid import HybridModel
from src.recent_popularity import RecentPopularityModel

METRIC = "NDCG@10"
CF_NAMES = ("user_knn", "item_knn", "matrix_factorization")


def content_grid():
    # Grille ciblee, non exhaustive. Baseline + ablations + variantes.
    return [dict(category_weight=c, description_weight=1-c,
                 positive_only=p, recency_half_life_days=h)
            for c, p, h in [(0.6,False,None), (0.6,True,None),
                            (0.6,False,7), (0.6,True,7),
                            (0.3,True,7), (0.9,True,7),
                            (0.6,True,1), (0.6,True,30)]]


def hybrid_grid():
    # CF = poids total des trois modeles; parts egales a l'interieur de CF.
    # Inclut des paires avec/sans popularite recente et un temoin recent seul.
    groups = [(0.75,0.25,0), (0.5,0.5,0), (0.25,0.75,0),
              (0.375,0.125,0.5), (0.25,0.25,0.5), (0.125,0.375,0.5),
              (0.15,0.05,0.8), (0.05,0.15,0.8), (0,0,1)]
    return [{**{name: cf/3 for name in CF_NAMES},
             "content_based": cb, "recent_popularity": rp}
            for cf, cb, rp in groups]


def load_data():
    train = pd.read_parquet(TRAIN_PATH, columns=["user_id", "video_id", "score", "timestamp", "is_positive"])
    validation = pd.read_parquet(VALIDATION_PATH, columns=["user_id", "video_id", "score", "is_positive"])
    items = pd.read_parquet(ITEMS_PATH)
    observed = load_npz(TRAIN_OBSERVED_PATH).tocsr()
    users = np.load(USER_IDS_PATH, allow_pickle=False)
    videos = np.load(VIDEO_IDS_PATH, allow_pickle=False)
    if train.empty or validation.empty or observed.shape != (len(users), len(videos)):
        raise ValueError("Donnees Train/Validation ou masque invalides.")
    return train, validation, items, observed, users, videos


def save_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save_model(model, path):
    temp = path.with_suffix(".tmp.joblib")
    try:
        model.save(temp)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def metric(trial):
    value = trial["metrics"][METRIC]
    return float(value) if value is not None and np.isfinite(value) else -np.inf


def best_of(trials):
    eligible = [trial for trial in trials if np.isfinite(metric(trial))]
    return max(eligible, key=metric) if eligible else None


def result_record(name, trials, best, comparisons):
    return dict(model=name, split="validation", selection_metric=METRIC,
                best_params=best["params"], best_metrics=best["metrics"],
                comparisons=comparisons, trials=trials)


def publish(name, model, path, result, best):
    from src.train import save_training_result
    save_model(model, path)
    save_json(METRICS_DIR / f"optimization_{name}.json", result)
    save_training_result(name, dict(model=name, status="trained", split="train",
        parameters=best["params"], parameters_source="validation_optimization",
        training_time_seconds=best["training_time_seconds"],
        model_size_mb=path.stat().st_size / 1024**2, artifact=path.name))
    print("Meilleurs parametres:", best["params"], "| NDCG@10:", metric(best), flush=True)


def optimize_content(data):
    from src.evaluation import evaluate_model
    train, val, items, observed, users, videos = data
    trials, best, best_model = [], None, None
    for params in content_grid():
        start = perf_counter()
        model = ContentBasedModel(**params).fit(train, items, users, videos)
        elapsed = perf_counter() - start
        metrics = evaluate_model(model, val, observed, users, videos)
        trial = dict(params=params, metrics=metrics, training_time_seconds=elapsed)
        trials.append(trial)
        if np.isfinite(metric(trial)) and (best is None or metric(trial) > metric(best)):
            best, best_model = trial, model
        print("Content-Based:", params, "| NDCG@10:", metric(trial), flush=True)
        del model
        gc.collect()
    if best is None:
        raise RuntimeError("Aucune configuration Content-Based evaluable.")
    comparisons = {"original": trials[0],
                   "best_without_recency": best_of([t for t in trials if t["params"]["recency_half_life_days"] is None]),
                   "best_with_recency": best_of([t for t in trials if t["params"]["recency_half_life_days"] is not None])}
    result = result_record("content_based", trials, best, comparisons)
    publish("content_based", best_model, CONTENT_MODEL_PATH, result, best)
    return best_model


def optimize_hybrid(data, content_model=None):
    from src.train import load_model_class
    from src.evaluation import evaluate_model
    train, val, items, observed, users, videos = data
    if content_model is None:
        if not CONTENT_MODEL_PATH.exists():
            raise FileNotFoundError("Entrainer Content-Based avant Hybrid (--stage content).")
        content_model = ContentBasedModel.load(CONTENT_MODEL_PATH)
    models = {"content_based": content_model,
              "recent_popularity": RecentPopularityModel(window_days=1).fit(train)}
    for name in CF_NAMES:
        cls, path = load_model_class(name)
        if not path.exists():
            raise FileNotFoundError(f"Modele collaboratif non entraine: {path}")
        models[name] = cls.load(path)
    # Les artefacts CF doivent provenir du meme Train Offline.
    # Les mappings seuls ne permettent pas de prouver la provenance.
    start = perf_counter()
    model = HybridModel(models).fit(train, items, users, videos)
    init_seconds = perf_counter() - start
    trials = []
    for weights in hybrid_grid():
        start = perf_counter()
        model.set_weights(weights)
        elapsed = perf_counter() - start
        metrics = evaluate_model(model, val, observed, users, videos)
        trial = dict(params={"weights": weights}, metrics=metrics, training_time_seconds=init_seconds + elapsed)
        trials.append(trial)
        print("Hybrid:", weights, "| NDCG@10:", metric(trial), flush=True)
    best = best_of(trials)
    if best is None:
        raise RuntimeError("Aucune configuration Hybrid evaluable.")
    comparisons = {"best_without_recent_popularity": best_of([t for t in trials if t["params"]["weights"]["recent_popularity"] == 0]),
                   "best_with_recent_popularity": best_of([t for t in trials if 0 < t["params"]["weights"]["recent_popularity"] < 1]),
                   "recent_popularity_only": trials[-1]}
    model.set_weights(best["params"]["weights"])
    # Temps d'initialisation hybride, hors sous-modeles deja entraines.
    result = result_record("hybrid", trials, best, comparisons)
    publish("hybrid", model, HYBRID_MODEL_PATH, result, best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["content", "hybrid", "all"], default="all")
    args = parser.parse_args()
    create_directories()
    data = load_data()
    content = optimize_content(data) if args.stage in ("content", "all") else None
    if args.stage in ("hybrid", "all"):
        optimize_hybrid(data, content)


if __name__ == "__main__":
    main()
