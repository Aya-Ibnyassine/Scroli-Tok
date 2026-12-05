
import argparse
import gc
import json

from time import perf_counter

import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from src.config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    ITEMS_PATH,
    TRAIN_OBSERVED_PATH,
    USER_IDS_PATH,
    VIDEO_IDS_PATH,
    METRICS_DIR,
    RANDOM_STATE,
)

from src.evaluation import evaluate_model

from src.models.user_knn import UserKNNModel
from src.models.item_knn import ItemKNNModel
from src.models.matrix_factorization import (
    MatrixFactorizationModel
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODELS = {
    "user_knn": UserKNNModel,
    "item_knn": ItemKNNModel,
    "matrix_factorization": MatrixFactorizationModel,
}

KNN_MODELS = (
    "user_knn",
    "item_knn",
)

METRIC = "NDCG@10"


# ==================================================
# 2. PREMIERE PHASE : GRILLE INITIALE
# ==================================================

def initial_grid(name):

    if name in KNN_MODELS:

        return [

            # Configuration originale
            {
                "k": 30,
                "fallback_shrinkage": 0.0,
                "neighbor_shrinkage": 0.0,
                "recency_half_life_days": None,
            },

            # Lissage du fallback uniquement
            {
                "k": 30,
                "fallback_shrinkage": 20.0,
                "neighbor_shrinkage": 0.0,
                "recency_half_life_days": None,
            },

            # Lissage + regularisation des voisins
            {
                "k": 30,
                "fallback_shrinkage": 20.0,
                "neighbor_shrinkage": 2.0,
                "recency_half_life_days": None,
            },

            # Lissage + regularisation + recence 7 jours
            {
                "k": 30,
                "fallback_shrinkage": 20.0,
                "neighbor_shrinkage": 2.0,
                "recency_half_life_days": 7,
            },

            # Lissage + regularisation + recence 1 jour
            {
                "k": 30,
                "fallback_shrinkage": 20.0,
                "neighbor_shrinkage": 2.0,
                "recency_half_life_days": 1,
            },

        ]

    if name == "matrix_factorization":

        base = {
            "n_factors": 32,
            "n_iters": 10,
            "reg": 0.1,
            "random_state": RANDOM_STATE,
            "fallback_shrinkage": 0.0,
            "recency_half_life_days": None,
        }

        return [

            # ALS original
            base.copy(),

            # ALS avec recence de 7 jours
            {
                **base,
                "recency_half_life_days": 7,
            },

            # ALS avec recence de 1 jour
            {
                **base,
                "recency_half_life_days": 1,
            },

        ]

    raise ValueError(f"Modele inconnu : {name}")


# ==================================================
# 3. DEUXIEME PHASE : AFFINAGE
# ==================================================

def refinement_grid(name, best_params):

    if name in KNN_MODELS:

        # Conserver les meilleurs parametres
        # de la premiere phase et faire varier k.

        return [
            {
                **best_params,
                "k": 10,
            },
            {
                **best_params,
                "k": 50,
            },
        ]

    if name == "matrix_factorization":

        return [

            # Reduction du nombre de facteurs
            {
                **best_params,
                "n_factors": 16,
            },

            # Reduction du nombre d'iterations
            {
                **best_params,
                "n_iters": 5,
            },

            # Regularisation plus faible
            {
                **best_params,
                "reg": 0.01,
            },

            # Regularisation plus forte
            {
                **best_params,
                "reg": 1.0,
            },

        ]

    raise ValueError(f"Modele inconnu : {name}")


# ==================================================
# 4. CHARGEMENT DES DONNEES
# ==================================================

def load_data():

    print("Chargement des donnees Offline...")

    # Entrainement exclusivement sur Train.
    # Timestamp necessaire a la ponderation temporelle.

    train = pd.read_parquet(
        TRAIN_PATH,
        columns=[
            "user_id",
            "video_id",
            "score",
            "timestamp",
        ],
    )

    # Optimisation exclusivement sur Validation.

    validation = pd.read_parquet(
        VALIDATION_PATH,
        columns=[
            "user_id",
            "video_id",
            "score",
            "is_positive",
        ],
    )

    items = pd.read_parquet(
        ITEMS_PATH
    )

    observed = load_npz(
        TRAIN_OBSERVED_PATH
    ).tocsr()

    user_ids = np.load(
        USER_IDS_PATH,
        allow_pickle=False,
    )

    video_ids = np.load(
        VIDEO_IDS_PATH,
        allow_pickle=False,
    )

    if train.empty or validation.empty:

        raise ValueError(
            "Train ou Validation vide"
        )

    if observed.shape != (
        len(user_ids),
        len(video_ids),
    ):

        raise ValueError(
            "Masque d'observation et mappings incompatibles"
        )

    print("Interactions Train :", len(train))

    print(
        "Interactions Validation :",
        len(validation)
    )

    print("Utilisateurs :", len(user_ids))

    print("Videos :", len(video_ids))

    print("Dimensions :", observed.shape)

    print("Utilisation de Test : NON")

    return (
        train,
        validation,
        items,
        observed,
        user_ids,
        video_ids,
    )


# ==================================================
# 5. EVALUATION D'UNE CONFIGURATION
# ==================================================

def run_trial(
    name,
    params,
    train,
    validation,
    items,
    observed,
    user_ids,
    video_ids,
    phase,
):

    print("\n" + "-" * 60)

    print("Modele :", name)

    print("Phase :", phase)

    print("Parametres :", params, flush=True)

    model_class = MODELS[name]

    model = model_class(**params)

    try:

        # Entrainement uniquement sur Train.

        start = perf_counter()

        model.fit(
            train,
            items,
            user_ids,
            video_ids,
        )

        training_time = (
            perf_counter() - start
        )

        # Evaluation uniquement sur Validation.

        start_evaluation = perf_counter()

        metrics = evaluate_model(
            model,
            validation,
            observed,
            user_ids,
            video_ids,
            comparable_scores=False,
        )

        evaluation_time = (
            perf_counter() - start_evaluation
        )

        trial = {
            "params": params.copy(),
            "metrics": metrics,
            "phase": phase,
            "training_time_seconds": training_time,
            "evaluation_time_seconds": evaluation_time,
        }

        print(
            f"{METRIC} = {metrics[METRIC]}"
        )

        print(
            f"Temps entrainement : "
            f"{training_time:.2f} s"
        )

        print(
            f"Temps evaluation : "
            f"{evaluation_time:.2f} s",
            flush=True,
        )

        return trial

    finally:

        # Liberer la memoire avant
        # la prochaine configuration.

        del model

        gc.collect()


# ==================================================
# 6. SELECTION DE LA MEILLEURE CONFIGURATION
# ==================================================

def metric_value(trial):

    value = trial["metrics"].get(METRIC)

    if value is None:

        return -np.inf

    if not np.isfinite(value):

        return -np.inf

    return float(value)


def best_of(trials):

    eligible = [
        trial
        for trial in trials
        if np.isfinite(metric_value(trial))
    ]

    if not eligible:

        return None

    return max(
        eligible,
        key=metric_value,
    )


# ==================================================
# 7. COMPARAISONS SCIENTIFIQUES
# ==================================================

def build_comparisons(trials):

    without_recency = [

        trial

        for trial in trials

        if trial["params"].get(
            "recency_half_life_days"
        ) is None

    ]

    with_recency = [

        trial

        for trial in trials

        if trial["params"].get(
            "recency_half_life_days"
        ) is not None

    ]

    return {

        # Premiere configuration :
        # comportement original du modele.

        "original": trials[0],

        "best_without_recency": best_of(
            without_recency
        ),

        "best_with_recency": best_of(
            with_recency
        ),

    }


# ==================================================
# 8. OPTIMISATION COMPLETE D'UN MODELE
# ==================================================

def optimize_model(
    name,
    train,
    validation,
    items,
    observed,
    user_ids,
    video_ids,
):

    print("\n" + "=" * 60)

    print("OPTIMISATION :", name)

    print("=" * 60)

    trials = []

    tested = set()

    start_total = perf_counter()

    # Fonction interne evitant de tester deux fois
    # la meme configuration.

    def evaluate_configuration(params, phase):

        key = json.dumps(
            params,
            sort_keys=True,
        )

        if key in tested:

            return

        trial = run_trial(
            name,
            params,
            train,
            validation,
            items,
            observed,
            user_ids,
            video_ids,
            phase,
        )

        trials.append(trial)

        tested.add(key)

    # ======================================
    # PHASE 1 : ameliorations principales
    # ======================================

    print("\nPHASE 1 : GRILLE INITIALE")

    for params in initial_grid(name):

        evaluate_configuration(
            params,
            phase="initial",
        )

    best_initial = best_of(trials)

    if best_initial is None:

        raise RuntimeError(
            f"Aucune configuration evaluable pour {name}"
        )

    print(
        "\nMeilleurs parametres de la phase 1 :",
        best_initial["params"],
    )

    print(
        "Meilleur NDCG@10 :",
        metric_value(best_initial),
    )

    # ======================================
    # PHASE 2 : affinage
    # ======================================

    print("\nPHASE 2 : AFFINAGE")

    for params in refinement_grid(
        name,
        best_initial["params"],
    ):

        evaluate_configuration(
            params,
            phase="refinement",
        )

    # ======================================
    # SELECTION FINALE
    # ======================================

    best = best_of(trials)

    if best is None:

        raise RuntimeError(
            f"Aucune configuration valide pour {name}"
        )

    total_time = (
        perf_counter() - start_total
    )

    comparisons = build_comparisons(
        trials
    )

    original_value = metric_value(
        trials[0]
    )

    best_value = metric_value(best)

    if (
        np.isfinite(original_value)
        and original_value > 0
    ):

        improvement_percent = (
            (best_value - original_value)
            / original_value
            * 100
        )

    else:

        improvement_percent = None

    return {

        "model": name,

        "split": "validation",

        "selection_metric": METRIC,

        "optimization_strategy": (
            "targeted_two_phase_search"
        ),

        "number_of_trials": len(trials),

        "best_params": best["params"],

        "best_metrics": best["metrics"],

        "best_training_time_seconds": (
            best["training_time_seconds"]
        ),

        "optimization_time_seconds": total_time,

        "improvement_percent": improvement_percent,

        "comparisons": comparisons,

        "trials": trials,

    }


# ==================================================
# 9. SAUVEGARDE DES RESULTATS
# ==================================================

def save_results(result):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = METRICS_DIR / (
        f"optimization_{result['model']}.json"
    )

    temp_path = path.with_suffix(
        ".tmp.json"
    )

    # Remplacement uniquement apres
    # sauvegarde complete du nouveau JSON.

    with temp_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    temp_path.replace(path)

    print("\nResultats sauvegardes :", path)


# ==================================================
# 10. AFFICHAGE DES RESULTATS
# ==================================================

def print_summary(result):

    print("\n" + "=" * 60)

    print(
        "RESULTAT FINAL :",
        result["model"]
    )

    print("=" * 60)

    print(
        "Nombre de configurations :",
        result["number_of_trials"],
    )

    print(
        "Meilleurs parametres :",
        result["best_params"],
    )

    original = result[
        "comparisons"
    ]["original"]["metrics"]

    best = result["best_metrics"]

    print("\nComparaison avant / apres :")

    for key in [
        "PRECISION@10",
        "RECALL@10",
        "NDCG@10",
        "F1@10",
        "Coverage@10",
    ]:

        old = original.get(key)

        new = best.get(key)

        if old is not None and new is not None:

            print(
                f"{key:15s} : "
                f"{old:.8f} -> {new:.8f}"
            )

    improvement = result[
        "improvement_percent"
    ]

    if improvement is not None:

        print(
            f"\nAmelioration NDCG@10 : "
            f"{improvement:.2f} %"
        )

    print(
        "Temps total d'optimisation :",
        round(
            result["optimization_time_seconds"],
            2,
        ),
        "secondes",
    )


# ==================================================
# 11. PROGRAMME PRINCIPAL
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "ScroliTok - Optimisation collaborative "
            "sur Validation"
        )
    )

    parser.add_argument(
        "--model",
        choices=["all", *MODELS.keys()],
        default="all",
    )

    args = parser.parse_args()

    data = load_data()

    if args.model == "all":

        names = list(MODELS.keys())

    else:

        names = [args.model]

    for name in names:

        result = optimize_model(
            name,
            *data,
        )

        save_results(result)

        print_summary(result)

    print("\nOPTIMISATION TERMINEE")


if __name__ == "__main__":

    main()
