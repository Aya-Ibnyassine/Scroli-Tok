import argparse
import importlib
import json
import gc

from time import perf_counter

import numpy as np
import pandas as pd

from src.config import (
    TRAIN_PATH,
    ITEMS_PATH,
    USER_IDS_PATH,
    VIDEO_IDS_PATH,
    BASELINE_MODEL_PATH,
    USER_KNN_MODEL_PATH,
    ITEM_KNN_MODEL_PATH,
    FACTORIZATION_MODEL_PATH,
    CONTENT_MODEL_PATH,
    METRICS_DIR,
    create_directories,
)


# 1. Configuration des modeles
MODELS = {
    "baseline": (
        "src.models.baseline",
        "PopularityModel",
        BASELINE_MODEL_PATH,
    ),

    "user_knn": (
        "src.models.user_knn",
        "UserKNNModel",
        USER_KNN_MODEL_PATH,
    ),

    "item_knn": (
        "src.models.item_knn",
        "ItemKNNModel",
        ITEM_KNN_MODEL_PATH,
    ),

    "matrix_factorization": (
        "src.models.matrix_factorization",
        "MatrixFactorizationModel",
        FACTORIZATION_MODEL_PATH,
    ),

    "content_based": (
        "src.models.content_based",
        "ContentBasedModel",
        CONTENT_MODEL_PATH,
    ),
}


# 2. Chargement des donnees
def load_data():

    print("Chargement des donnees...")

    train = pd.read_parquet(TRAIN_PATH)

    items = pd.read_parquet(ITEMS_PATH)

    user_ids = np.load(USER_IDS_PATH)

    video_ids = np.load(VIDEO_IDS_PATH)

    print("Interactions :", len(train))
    print("Utilisateurs :", len(user_ids))
    print("Videos du Train :", len(video_ids))

    return train, items, user_ids, video_ids


# 3. Chargement de la classe du modele
def load_model_class(name):

    module_name, class_name, path = MODELS[name]

    module = importlib.import_module(module_name)

    model_class = getattr(
        module,
        class_name,
        None,
    )

    return model_class, path


# 4. Entrainement d'un modele
def train_model(
    name,
    train,
    items,
    user_ids,
    video_ids,
):

    model_class, path = load_model_class(name)

    # Cas d'un fichier encore vide
    if model_class is None:

        print(f"\n[IGNORE] {name} : classe indisponible")

        return None

    print("\n" + "=" * 50)
    print("MODELE :", name)
    print("=" * 50)

    model = model_class()

    # Mesure du temps d'entrainement
    start_time = perf_counter()

    model.fit(
        train,
        items,
        user_ids,
        video_ids,
    )

    training_time = perf_counter() - start_time

    # Sauvegarde temporaire puis remplacement
    temp_path = path.with_suffix(".tmp.joblib")

    model.save(temp_path)

    temp_path.replace(path)

    # Verification du rechargement
    loaded_model = model_class.load(path)

    candidates = video_ids[:10]

    predictions = np.asarray(
        loaded_model.score(
            int(user_ids[0]),
            candidates,
        )
    )

    if predictions.shape != (len(candidates),):
        raise ValueError("Dimensions des scores invalides")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions non finies")

    result = {
        "model": name,
        "status": "trained",
        "training_time_seconds": training_time,
        "model_size_mb": path.stat().st_size / (1024 ** 2),
        "artifact": path.name,
    }

    print("Entrainement termine")
    print(f"Temps : {training_time:.2f} secondes")
    print("Modele sauvegarde :", path)
    print("Verification du chargement : OK")

    del model
    del loaded_model

    gc.collect()

    return result


# 5. Sauvegarde des statistiques
def save_training_result(name, result):

    output = METRICS_DIR / "training_times.json"

    results = {}

    if output.exists():

        with open(output, encoding="utf-8") as file:

            results = json.load(file)

    results[name] = result

    with open(
        output,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )


# 6. Programme principal
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all"] + list(MODELS.keys()),
        default="baseline",
    )

    args = parser.parse_args()

    create_directories()

    train, items, user_ids, video_ids = load_data()

    if args.model == "all":

        selected_models = list(MODELS.keys())

    else:

        selected_models = [args.model]

    for name in selected_models:

        result = train_model(
            name,
            train,
            items,
            user_ids,
            video_ids,
        )

        if result is not None:

            save_training_result(name, result)

    print("\nFIN DU PROGRAMME")


if __name__ == "__main__":
    main()
  