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


def evaluate_hybrid_grid(model, weight_grid, heldout, observed, user_ids, video_ids):
    """Meme classement que evaluate_model, avec cache local a chaque utilisateur.

    Une prediction et une normalisation par sous-modele utile et par utilisateur.
    Les sommes, le float32 final et le fallback reproduisent HybridModel.score.
    Aucune prediction de Validation n'est utilisee pour entrainer les modeles.
    """
    from src.evaluation import K_VALUES, predict_scores, ranking_metrics
    from tqdm import tqdm

    user_ids = np.asarray(user_ids)
    video_ids = np.asarray(video_ids)
    if (not model.fitted_ or not np.array_equal(model.user_ids_, user_ids)
            or not np.array_equal(model.video_ids_, video_ids)):
        raise ValueError("Mappings incompatibles avec HybridModel.")
    if observed.shape != (len(user_ids), len(video_ids)):
        raise ValueError("Dimensions du masque incompatibles.")
    if not weight_grid:
        raise ValueError("Grille hybride vide.")

    # Normaliser les poids exactement comme HybridModel.set_weights.
    normalized_weights = []
    previous_weights = dict(model.weights)
    try:
        for weights in weight_grid:
            model.set_weights(weights)
            normalized_weights.append(dict(model.weights))
    finally:
        model.weights = previous_weights

    names = list(model.models)  # conserver l'ordre des additions flottantes
    needed = [name for name in names
              if any(w[name] > 0 for w in normalized_weights)]
    stats = [dict(
        metrics={k: {m: [] for m in ("precision", "recall", "ndcg", "f1")}
                 for k in K_VALUES},
        coverage={k: set() for k in K_VALUES},
        times=[],
    ) for _ in weight_grid]

    user_index = {user: i for i, user in enumerate(user_ids)}
    known_videos = set(video_ids)
    positives = heldout.loc[heldout["is_positive"], ["user_id", "video_id"]].drop_duplicates()
    relevant_by_user = positives.groupby("user_id")["video_id"].agg(set)
    evaluated = excluded = eligible_pairs = 0
    prediction_calls = {name: 0 for name in names}
    start_grid = perf_counter()

    for user_id, relevant in tqdm(relevant_by_user.items(), total=len(relevant_by_user),
                                  desc=f"Hybrid - {len(weight_grid)} poids (cache par utilisateur)"):
        if user_id not in user_index:
            excluded += 1
            continue
        row = user_index[user_id]
        seen = observed.indices[observed.indptr[row]:observed.indptr[row + 1]]
        relevant = relevant.intersection(known_videos) - set(video_ids[seen])
        if not relevant:
            excluded += 1
            continue
        mask = np.ones(len(video_ids), dtype=bool)
        mask[seen] = False
        candidates = video_ids[mask]
        if not len(candidates):
            excluded += 1
            continue

        active = user_id in model.active_users_
        # Pour un utilisateur inactif, le Hybrid original n'utilise que
        # Recent Popularity (si active et discriminante) ou le fallback.
        requested = needed if active else [n for n in needed if n == "recent_popularity"]
        cached = {}
        component_times = {}
        for name in requested:
            t0 = perf_counter()
            raw = predict_scores(model.models[name], user_id, candidates)
            cached[name] = model._normalize_scores(raw)
            component_times[name] = perf_counter() - t0
            prediction_calls[name] += 1
        fallback = model.popularity_scores_[mask] if not active else None

        for weights, stat in zip(normalized_weights, stats):
            t0 = perf_counter()
            if active:
                combined = np.zeros(len(candidates), dtype=np.float64)
                for name in names:
                    if weights[name] > 0:
                        combined += weights[name] * cached[name]
                scores = np.clip(combined, 0.0, 1.0).astype(np.float32)
            else:
                recent = cached.get("recent_popularity")
                if (weights.get("recent_popularity", 0) > 0 and recent is not None
                        and np.any(recent > 0)):
                    scores = recent.astype(np.float32)
                else:
                    scores = fallback
            # Estimation du cout d'inference par configuration si elle etait
            # seule: cout des composantes actives + combinaison/classement.
            # Ce n'est PAS une mesure directe d'un appel HybridModel.score.
            order = np.lexsort((candidates, -scores))
            recommended = candidates[order[:max(K_VALUES)]]
            stat["times"].append(perf_counter() - t0 + sum(
                component_times[n] for n in requested if weights[n] > 0))
            for k in K_VALUES:
                values = ranking_metrics(recommended, relevant, k)
                for name, value in values.items():
                    stat["metrics"][k][name].append(value)
                stat["coverage"][k].update(recommended[:k].tolist())
        evaluated += 1
        eligible_pairs += len(relevant)
        # Le cache est local a cette iteration, pas de matrice globale U x I.

    results = []
    for stat in stats:
        result = {}
        for k in K_VALUES:
            for name in ("precision", "recall", "ndcg", "f1"):
                values = stat["metrics"][k][name]
                result[f"{name.upper()}@{k}"] = float(np.mean(values)) if values else None
            result[f"Coverage@{k}"] = len(stat["coverage"][k]) / len(video_ids) if evaluated else None
        result.update(evaluated_users=evaluated, excluded_users=excluded,
                      total_positive_pairs=len(positives), eligible_positive_pairs=eligible_pairs,
                      candidate_catalogue_size=len(video_ids),
                      inference_time_ms_per_user=(float(np.mean(stat["times"]) * 1000)
                                                  if stat["times"] else None),
                      MAE=None, RMSE=None, prediction_pairs=None)
        results.append(result)
    info = dict(strategy="per_user_normalized_score_cache",
                elapsed_seconds=perf_counter() - start_grid,
                submodel_score_calls=prediction_calls,
                inference_time_method="estimated_single_configuration_component_and_ranking_time")
    return results, info


def optimize_hybrid(data, content_model=None):
    from src.train import load_model_class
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
    grid = hybrid_grid()
    # Mesurer le cout de configuration separement du classement mutualise.
    setup_times = []
    for weights in grid:
        start = perf_counter()
        model.set_weights(weights)
        setup_times.append(init_seconds + perf_counter() - start)
    metrics_grid, optimization_info = evaluate_hybrid_grid(model, grid, val, observed, users, videos)
    trials = []
    for weights, metrics, elapsed in zip(grid, metrics_grid, setup_times):
        trial = dict(params={"weights": weights}, metrics=metrics, training_time_seconds=elapsed)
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
    result["optimization"] = optimization_info
    print("Appels aux sous-modeles:", optimization_info["submodel_score_calls"], flush=True)
    print("Temps optimisation hybride (s):", optimization_info["elapsed_seconds"], flush=True)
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
