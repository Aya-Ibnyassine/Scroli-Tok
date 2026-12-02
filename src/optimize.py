import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.model_selection import ParameterGrid

from src.config import (
    TRAIN_PATH, VALIDATION_PATH, ITEMS_PATH,
    TRAIN_OBSERVED_PATH, USER_IDS_PATH, VIDEO_IDS_PATH,
    METRICS_DIR, RANDOM_STATE,
)
from src.evaluation import evaluate_model
from src.models.user_knn import UserKNNModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import MatrixFactorizationModel


# 1. Modèles et grilles d'hyperparamètres
MODELS = {
    "user_knn": (UserKNNModel, {"k": [10, 30, 50]}),
    "item_knn": (ItemKNNModel, {"k": [10, 30, 50]}),
    "matrix_factorization": (
        MatrixFactorizationModel,
        {
            "n_factors": [16, 32],
            "n_iters": [5, 10],
            "reg": [0.01, 0.1],
            "random_state": [RANDOM_STATE],
        },
    ),
}

METRIC = "NDCG@10"


# 2. Chargement des données Offline (jamais le Test)
def load_data():
    train = pd.read_parquet(
        TRAIN_PATH, columns=["user_id", "video_id", "score"]
    )
    validation = pd.read_parquet(
        VALIDATION_PATH,
        columns=["user_id", "video_id", "score", "is_positive"],
    )
    items = pd.read_parquet(ITEMS_PATH)
    observed = load_npz(TRAIN_OBSERVED_PATH).tocsr()
    user_ids = np.load(USER_IDS_PATH, allow_pickle=False)
    video_ids = np.load(VIDEO_IDS_PATH, allow_pickle=False)

    if train.empty or validation.empty:
        raise ValueError("Train ou Validation vide")
    if observed.shape != (len(user_ids), len(video_ids)):
        raise ValueError("Masque d'observation et mappings incompatibles")

    return train, validation, items, observed, user_ids, video_ids


# 3. Optimisation d'un modèle
# Les DataFrames peuvent aussi provenir d'un pipeline Online chronologique.
def optimize_model(name, train, validation, items, observed,
                   user_ids, video_ids):
    model_class, grid = MODELS[name]
    trials = []
    best = None

    for params in ParameterGrid(grid):
        print(f"\n{name} : {params}", flush=True)

        # Entraîner uniquement sur Train
        model = model_class(**params)
        start = perf_counter()
        model.fit(train, items, user_ids, video_ids)
        training_time = perf_counter() - start

        # Même protocole d'évaluation pour tous les modèles
        metrics = evaluate_model(
            model, validation, observed, user_ids, video_ids,
            comparable_scores=False,
        )
        value = metrics[METRIC]

        trial = {
            "params": params,
            "metrics": metrics,
            "training_time_seconds": training_time,
        }
        trials.append(trial)

        # Ne sélectionner que des métriques réellement disponibles
        if value is not None and np.isfinite(value):
            if best is None or value > best["metrics"][METRIC]:
                best = trial

        print(f"{METRIC} = {value} | fit = {training_time:.2f} s", flush=True)

        # Libérer le modèle avant la prochaine configuration
        del model

    return {
        "model": name,
        "split": "validation",
        "selection_metric": METRIC,
        "best_params": None if best is None else best["params"],
        "best_metrics": None if best is None else best["metrics"],
        "trials": trials,
    }


# 4. Sauvegarder sans écraser les résultats de Douae
def save_results(result):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / f"optimization_{result['model']}.json"
    with path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=4, ensure_ascii=False, allow_nan=False)
    print(f"Résultats : {path}")


# 5. Programme principal
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    args = parser.parse_args()

    data = load_data()
    names = list(MODELS) if args.model == "all" else [args.model]

    for name in names:
        result = optimize_model(name, *data)
        save_results(result)
        print("Meilleurs paramètres :", result["best_params"])
        if result["best_params"] is None:
            print("Aucune configuration sélectionnable sur Validation.")


if __name__ == "__main__":
    main()
