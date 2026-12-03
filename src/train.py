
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
    HYBRID_MODEL_PATH,
    METRICS_DIR,
    create_directories,
)


# ==================================================
# 1. CONFIGURATION DES MODELES
# ==================================================

MODELS = {

    "baseline": (
        "src.models.baseline",
        "PopularityModel",
        BASELINE_MODEL_PATH,
    ),

    "recent_popularity": (
        "src.recent_popularity",
        "RecentPopularityModel",
        BASELINE_MODEL_PATH.parent / "recent_popularity.joblib",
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

    "hybrid": (
        "src.models.hybrid",
        "HybridModel",
        HYBRID_MODEL_PATH,
    ),
}


COLLABORATIVE_MODELS = [
    "user_knn",
    "item_knn",
    "matrix_factorization",
]


# Configuration provisoire du modele hybride.
# Recent Popularity sera ajoute apres coordination
# avec Abdelhadi et optimisation des poids.

HYBRID_COMPONENTS = [
    "user_knn",
    "item_knn",
    "matrix_factorization",
    "content_based",
]


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

def load_data():

    print("Chargement des donnees...")

    train = pd.read_parquet(TRAIN_PATH)
    items = pd.read_parquet(ITEMS_PATH)

    user_ids = np.load(
        USER_IDS_PATH,
        allow_pickle=False,
    )

    video_ids = np.load(
        VIDEO_IDS_PATH,
        allow_pickle=False,
    )

    if train.empty:
        raise ValueError("Train vide")

    if len(user_ids) == 0 or len(video_ids) == 0:
        raise ValueError("Mappings vides")

    print("Interactions :", len(train))
    print("Utilisateurs :", len(user_ids))
    print("Videos du Train :", len(video_ids))

    return train, items, user_ids, video_ids


# ==================================================
# 3. CHARGEMENT DES CLASSES
# ==================================================

def load_model_class(name):

    module_name, class_name, path = MODELS[name]

    module = importlib.import_module(module_name)

    model_class = getattr(
        module,
        class_name,
    )

    return model_class, path


# ==================================================
# 4. HYPERPARAMETRES OPTIMISES
# ==================================================

def load_best_params(name, use_defaults=False):

    # Recent Popularity : meilleure fenetre parmi
    # celles testees sur Validation.

    if name == "recent_popularity":

        return (
            {"window_days": 1},
            "validation_recency_diagnostic",
        )

    # Modeles non collaboratifs

    if name not in COLLABORATIVE_MODELS:
        return {}, "defaults"

    # Parametres par defaut pour les essais

    if use_defaults:
        return {}, "defaults"

    # Chargement des resultats d'optimisation

    path = METRICS_DIR / f"optimization_{name}.json"

    if not path.exists():

        raise FileNotFoundError(
            f"Optimisation indisponible pour {name}.\n"
            f"Fichier attendu : {path}"
        )

    with path.open("r", encoding="utf-8") as file:

        result = json.load(file)

    # Verification du modele

    if result.get("model") != name:

        raise ValueError(
            "Modele d'optimisation incorrect"
        )

    # Verification du split

    if result.get("split") != "validation":

        raise ValueError(
            "Les hyperparametres doivent etre "
            "selectionnes sur Validation"
        )

    params = result.get("best_params")

    if not isinstance(params, dict) or not params:

        raise ValueError(
            f"Aucun hyperparametre valide pour {name}"
        )

    return params, "validation_optimization"


# ==================================================
# 5. CONSTRUCTION DU MODELE HYBRIDE
# ==================================================

def build_hybrid():

    models = {}

    for name in HYBRID_COMPONENTS:

        model_class, path = load_model_class(name)

        if not path.exists():

            raise FileNotFoundError(
                f"Modele {name} non entraine : {path}"
            )

        print("Chargement du sous-modele :", name)

        models[name] = model_class.load(path)

    # Poids provisoires egaux.
    # Ils seront optimises sur Validation.

    weights = {
        name: 1.0 / len(models)
        for name in models
    }

    hybrid_class, _ = load_model_class("hybrid")

    model = hybrid_class(
        models=models,
        weights=weights,
    )

    return (
        model,
        {"weights": weights},
        "provisional_equal_weights",
    )


# ==================================================
# 6. CREATION DU MODELE
# ==================================================

def create_model(name, use_defaults=False):

    if name == "hybrid":
        return build_hybrid()

    model_class, _ = load_model_class(name)

    params, source = load_best_params(
        name,
        use_defaults=use_defaults,
    )

    model = model_class(**params)

    return model, params, source


# ==================================================
# 7. ENTRAINEMENT ET SAUVEGARDE
# ==================================================

def train_model(
    name,
    train,
    items,
    user_ids,
    video_ids,
    use_defaults=False,
):

    model_class, path = load_model_class(name)

    print("\n" + "=" * 55)
    print("MODELE :", name)
    print("=" * 55)

    model, params, params_source = create_model(
        name,
        use_defaults=use_defaults,
    )

    print("Parametres :", params)
    print("Source :", params_source)

    # Mesure du temps d'entrainement

    start_time = perf_counter()

    model.fit(
        train,
        items,
        user_ids,
        video_ids,
    )

    training_time = perf_counter() - start_time

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(".tmp.joblib")

    # Sauvegarde temporaire et verification

    try:

        model.save(temp_path)

        del model

        gc.collect()

        loaded_model = model_class.load(temp_path)

        candidates = video_ids[:10]

        predictions = np.asarray(
            loaded_model.score(
                user_ids[0],
                candidates,
            )
        )

        # Verification des dimensions

        if predictions.shape != (len(candidates),):

            raise ValueError(
                "Dimensions des scores invalides"
            )

        # Verification des valeurs

        if not np.isfinite(predictions).all():

            raise ValueError(
                "Predictions non finies"
            )

        del loaded_model

        gc.collect()

        # Remplacement uniquement apres validation

        temp_path.replace(path)

    finally:

        if temp_path.exists():
            temp_path.unlink()

    # Statistiques d'entrainement

    result = {
        "model": name,
        "status": "trained",
        "split": "train",
        "parameters": params,
        "parameters_source": params_source,
        "training_time_seconds": training_time,
        "model_size_mb": (
            path.stat().st_size / (1024 ** 2)
        ),
        "artifact": path.name,
    }

    print("\nEntrainement termine")
    print(f"Temps : {training_time:.2f} secondes")
    print("Modele sauvegarde :", path)
    print("Verification du chargement : OK")

    gc.collect()

    return result


# ==================================================
# 8. SAUVEGARDE DES STATISTIQUES
# ==================================================

def save_training_result(name, result):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = METRICS_DIR / "training_times.json"

    results = {}

    if output.exists():

        with output.open(
            "r",
            encoding="utf-8",
        ) as file:

            results = json.load(file)

    results[name] = result

    temp_output = output.with_suffix(".tmp.json")

    with temp_output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    temp_output.replace(output)

    print("Statistiques sauvegardees :", output)


# ==================================================
# 9. PROGRAMME PRINCIPAL
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="ScroliTok - Entrainement Offline"
    )

    parser.add_argument(
        "--model",
        choices=["all", *MODELS.keys()],
        default="baseline",
    )

    parser.add_argument(
        "--use-defaults",
        action="store_true",
        help=(
            "Utiliser les parametres par defaut "
            "des modeles collaboratifs pour les essais"
        ),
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
            use_defaults=args.use_defaults,
        )

        save_training_result(
            name,
            result,
        )

    print("\nFIN DU PROGRAMME")


if __name__ == "__main__":
    main()
