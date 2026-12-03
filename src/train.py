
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


# Modeles dont les hyperparametres sont selectionnes
# automatiquement sur Validation.

OPTIMIZED_MODELS = [
    *COLLABORATIVE_MODELS,
    "content_based",
    "hybrid",
]


# Composants du modele Hybrid.
# Recent Popularity est maintenant integre.

HYBRID_COMPONENTS = [
    "user_knn",
    "item_knn",
    "matrix_factorization",
    "content_based",
    "recent_popularity",
]


# ==================================================
# 2. CHARGEMENT DES DONNEES
# ==================================================

def load_data():

    print("Chargement des donnees...")

    # Uniquement les donnees Train.
    # Aucune lecture de validation.parquet ou test.parquet.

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

    if name not in MODELS:
        raise ValueError(f"Modele inconnu : {name}")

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

    if name not in MODELS:
        raise ValueError(f"Modele inconnu : {name}")

    # Recent Popularity : meilleure fenetre identifiee
    # pendant le diagnostic sur Validation.

    if name == "recent_popularity":

        return (
            {"window_days": 1},
            "validation_recency_diagnostic",
        )

    # Baseline : aucun hyperparametre optimise.

    if name not in OPTIMIZED_MODELS:

        return {}, "defaults"

    # Parametres par defaut uniquement pour
    # les essais explicitement demandes.

    if use_defaults:

        return {}, "defaults"

    # Chargement des resultats d'optimisation.

    path = METRICS_DIR / f"optimization_{name}.json"

    if not path.exists():

        raise FileNotFoundError(
            f"Optimisation indisponible pour {name}.\n"
            f"Fichier attendu : {path}\n"
            "Lancer d'abord l'optimisation sur Validation."
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        result = json.load(file)

    # Verification du nom du modele.

    if result.get("model") != name:

        raise ValueError(
            f"Modele d'optimisation incorrect pour {name}"
        )

    # Interdiction d'utiliser Test pour
    # la selection des hyperparametres.

    if result.get("split") != "validation":

        raise ValueError(
            "Les hyperparametres doivent etre "
            "selectionnes exclusivement sur Validation"
        )

    params = result.get("best_params")

    if not isinstance(params, dict) or not params:

        raise ValueError(
            f"Aucun hyperparametre valide pour {name}"
        )

    return params, "validation_optimization"


# ==================================================
# 5. VERIFICATION DES POIDS HYBRID
# ==================================================

def validate_hybrid_weights(weights):

    if not isinstance(weights, dict):

        raise ValueError(
            "Les poids Hybrid doivent etre un dictionnaire"
        )

    expected = set(HYBRID_COMPONENTS)

    received = set(weights.keys())

    if expected != received:

        raise ValueError(
            "Composants Hybrid incompatibles.\n"
            f"Attendus : {sorted(expected)}\n"
            f"Recus : {sorted(received)}"
        )

    values = np.asarray(
        list(weights.values()),
        dtype=float,
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Poids Hybrid non finis"
        )

    if np.any(values < 0):

        raise ValueError(
            "Les poids Hybrid doivent etre positifs ou nuls"
        )

    if not np.isclose(values.sum(), 1.0):

        raise ValueError(
            "La somme des poids Hybrid doit etre egale a 1"
        )


# ==================================================
# 6. CONSTRUCTION DU MODELE HYBRIDE
# ==================================================

def build_hybrid(use_defaults=False):

    # Recuperation des poids avant le chargement
    # des sous-modeles.

    params, source = load_best_params(
        "hybrid",
        use_defaults=use_defaults,
    )

    if use_defaults:

        # Configuration provisoire reservee aux essais.

        weights = {
            name: 1.0 / len(HYBRID_COMPONENTS)
            for name in HYBRID_COMPONENTS
        }

        source = "provisional_equal_weights"

    else:

        weights = params.get("weights")

    validate_hybrid_weights(weights)

    models = {}

    # Chargement des modeles deja entraines.
    # Hybrid ne reentraine pas ses sous-modeles.

    for name in HYBRID_COMPONENTS:

        model_class, path = load_model_class(name)

        if not path.exists():

            raise FileNotFoundError(
                f"Modele {name} non entraine : {path}"
            )

        print("Chargement du sous-modele :", name)

        models[name] = model_class.load(path)

    hybrid_class, _ = load_model_class("hybrid")

    model = hybrid_class(
        models=models,
        weights=weights,
    )

    return (
        model,
        {"weights": weights},
        source,
    )


# ==================================================
# 7. CREATION DU MODELE
# ==================================================

def create_model(name, use_defaults=False):

    if name == "hybrid":

        return build_hybrid(
            use_defaults=use_defaults,
        )

    model_class, _ = load_model_class(name)

    params, source = load_best_params(
        name,
        use_defaults=use_defaults,
    )

    model = model_class(**params)

    return model, params, source


# ==================================================
# 8. ENTRAINEMENT ET SAUVEGARDE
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

    # Mesure du temps d'entrainement.

    start_time = perf_counter()

    model.fit(
        train,
        items,
        user_ids,
        video_ids,
    )

    training_time = perf_counter() - start_time

    # Creation du dossier des artefacts.

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = path.with_suffix(".tmp.joblib")

    # Sauvegarde temporaire.
    # L'ancien modele reste intact si la verification echoue.

    try:

        model.save(temp_path)

        del model

        gc.collect()

        # Verification du rechargement.

        loaded_model = model_class.load(temp_path)

        candidates = video_ids[:10]

        predictions = np.asarray(
            loaded_model.score(
                user_ids[0],
                candidates,
            )
        )

        # Verification des dimensions.

        if predictions.shape != (len(candidates),):

            raise ValueError(
                "Dimensions des scores invalides"
            )

        # Verification des valeurs.

        if not np.isfinite(predictions).all():

            raise ValueError(
                "Predictions non finies"
            )

        del loaded_model

        gc.collect()

        # Remplacement uniquement apres verification.

        temp_path.replace(path)

    finally:

        if temp_path.exists():

            temp_path.unlink()

    # Statistiques d'entrainement.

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
# 9. SAUVEGARDE DES STATISTIQUES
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

    # Conservation des statistiques des autres modeles.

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
# 10. PROGRAMME PRINCIPAL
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
            "Utiliser les parametres par defaut pour les essais. "
            "Attention : peut remplacer un modele optimise."
        ),
    )

    args = parser.parse_args()

    create_directories()

    if args.model == "all":

        selected_models = list(MODELS.keys())

    else:

        selected_models = [args.model]

    if args.use_defaults:

        print(
            "ATTENTION : entrainement avec les parametres "
            "par defaut. Les artefacts existants peuvent "
            "etre remplaces."
        )

    # Verification des hyperparametres avant de commencer.
    # Evite de lancer un entrainement incomplet si
    # une optimisation requise est absente.

    for name in selected_models:

        params, _ = load_best_params(
            name,
            use_defaults=args.use_defaults,
        )

        if name == "hybrid" and not args.use_defaults:

            validate_hybrid_weights(
                params.get("weights")
            )

    # Chargement des donnees Train.

    train, items, user_ids, video_ids = load_data()

    # Entrainement des modeles selectionnes.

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
