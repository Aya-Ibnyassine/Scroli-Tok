import json
from time import perf_counter
import argparse
from src.config import TEST_PATH
from src.train import MODELS, load_model_class

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from tqdm import tqdm

from src.config import (
    VALIDATION_PATH,
    TRAIN_OBSERVED_PATH,
    USER_IDS_PATH,
    VIDEO_IDS_PATH,
    BASELINE_MODEL_PATH,
    METRICS_DIR,
    create_directories,
)

from src.models.baseline import PopularityModel


K_VALUES = [5, 10, 20, 50]


# ==================================================
# 1. VERIFICATION DES PREDICTIONS
# ==================================================

def predict_scores(model, user_id, candidates):

    scores = np.asarray(
        model.score(user_id, candidates),
        dtype=np.float64,
    )

    if scores.shape != (len(candidates),):
        raise ValueError("Dimensions des scores invalides")

    if not np.isfinite(scores).all():
        raise ValueError("Scores non finis")

    return scores


# ==================================================
# 2. CALCUL DES METRIQUES DE CLASSEMENT
# ==================================================

def ranking_metrics(recommended, relevant, k):

    hits = np.array([
        int(video in relevant)
        for video in recommended[:k]
    ])

    # Precision@K
    precision = hits.sum() / k

    # Recall@K
    recall = (
        hits.sum() / len(relevant)
        if relevant else 0.0
    )

    # DCG@K
    discounts = np.log2(
        np.arange(2, len(hits) + 2)
    )

    dcg = np.sum(hits / discounts)

    # IDCG@K
    ideal_length = min(k, len(relevant))

    idcg = np.sum(
        1 / np.log2(
            np.arange(2, ideal_length + 2)
        )
    )

    # NDCG@K
    ndcg = dcg / idcg if idcg > 0 else 0.0

    # F1@K
    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "ndcg": float(ndcg),
        "f1": float(f1),
    }


# ==================================================
# 3. EVALUATION DU CLASSEMENT
# ==================================================

def evaluate_ranking(
    model,
    heldout,
    observed,
    user_ids,
    video_ids,
):

    # Correspondance entre utilisateur et ligne
    user_index = {
        user: i
        for i, user in enumerate(user_ids)
    }

    known_videos = set(video_ids)

    # Interactions positives de Validation ou Test
    positives = (
        heldout.loc[
            heldout["is_positive"],
            ["user_id", "video_id"],
        ]
        .drop_duplicates()
    )

    # Videos pertinentes par utilisateur
    relevant_by_user = (
        positives.groupby("user_id")["video_id"]
        .agg(set)
    )

    metrics = {
        k: {
            "precision": [],
            "recall": [],
            "ndcg": [],
            "f1": [],
        }
        for k in K_VALUES
    }

    recommended_catalogue = {
        k: set() for k in K_VALUES
    }

    inference_times = []

    evaluated_users = 0
    excluded_users = 0
    eligible_positive_pairs = 0

    # Evaluation utilisateur par utilisateur
    for user_id, relevant in tqdm(
        relevant_by_user.items(),
        total=len(relevant_by_user),
        desc="Evaluation classement",
    ):

        # Exclusion des utilisateurs inconnus
        if user_id not in user_index:

            excluded_users += 1
            continue

        row = user_index[user_id]

        start = observed.indptr[row]
        end = observed.indptr[row + 1]

        # Videos deja observees dans le Train
        seen_indices = observed.indices[start:end]

        seen_videos = set(
            video_ids[seen_indices]
        )

        # Positifs connus et non observes dans le Train
        relevant = (
            relevant.intersection(known_videos)
            - seen_videos
        )

        if not relevant:

            excluded_users += 1
            continue

        # Construction des videos candidates
        candidate_mask = np.ones(
            len(video_ids),
            dtype=bool,
        )

        candidate_mask[seen_indices] = False

        candidates = video_ids[candidate_mask]

        if len(candidates) == 0:

            excluded_users += 1
            continue

        # Prediction et mesure du temps d'inference
        start_time = perf_counter()

        scores = predict_scores(
            model,
            user_id,
            candidates,
        )

        # Classement par score decroissant
        # Departage par video_id en cas d'egalite
        order = np.lexsort(
            (candidates, -scores)
        )

        recommended = candidates[
            order[:max(K_VALUES)]
        ]

        inference_times.append(
            perf_counter() - start_time
        )

        evaluated_users += 1

        eligible_positive_pairs += len(relevant)

        # Calcul des metriques pour chaque K
        for k in K_VALUES:

            values = ranking_metrics(
                recommended,
                relevant,
                k,
            )

            for name, value in values.items():

                metrics[k][name].append(value)

            recommended_catalogue[k].update(
                recommended[:k].tolist()
            )

    # Moyenne des metriques par utilisateur
    result = {}

    for k in K_VALUES:

        for name in [
            "precision",
            "recall",
            "ndcg",
            "f1",
        ]:

            values = metrics[k][name]

            result[f"{name.upper()}@{k}"] = (
                float(np.mean(values))
                if values else None
            )

        # Coverage@K
        result[f"Coverage@{k}"] = (
            len(recommended_catalogue[k])
            / len(video_ids)
            if evaluated_users else None
        )

    # Statistiques supplementaires
    result["evaluated_users"] = evaluated_users

    result["excluded_users"] = excluded_users

    result["total_positive_pairs"] = len(positives)

    result["eligible_positive_pairs"] = (
        eligible_positive_pairs
    )

    result["candidate_catalogue_size"] = len(video_ids)

    result["inference_time_ms_per_user"] = (
        float(np.mean(inference_times) * 1000)
        if inference_times else None
    )

    return result


# ==================================================
# 4. EVALUATION DES ERREURS MAE ET RMSE
# ==================================================

def evaluate_prediction_errors(
    model,
    heldout,
    user_ids,
    video_ids,
):

    # Moyenne des scores par couple utilisateur-video
    pairs = (
        heldout.groupby(
            ["user_id", "video_id"],
            as_index=False,
            sort=False,
        )["score"]
        .mean()
    )

    # Utilisateurs et videos connus du Train
    pairs = pairs.loc[
        pairs["user_id"].isin(user_ids)
        & pairs["video_id"].isin(video_ids)
    ]

    absolute_error = 0.0
    squared_error = 0.0
    count = 0

    for user_id, group in tqdm(
        pairs.groupby("user_id"),
        desc="Evaluation MAE RMSE",
    ):

        candidates = group["video_id"].to_numpy()

        actual = group["score"].to_numpy()

        predicted = predict_scores(
            model,
            user_id,
            candidates,
        )

        errors = actual - predicted

        absolute_error += float(
            np.abs(errors).sum()
        )

        squared_error += float(
            np.square(errors).sum()
        )

        count += len(errors)

    return {
        "MAE": (
            absolute_error / count
            if count else None
        ),

        "RMSE": (
            float(np.sqrt(squared_error / count))
            if count else None
        ),

        "prediction_pairs": count,
    }


# ==================================================
# 5. FONCTION COMMUNE A TOUS LES MODELES
# ==================================================

def evaluate_model(
    model,
    heldout,
    observed,
    user_ids,
    video_ids,
    comparable_scores=False,
):

    results = evaluate_ranking(
        model,
        heldout,
        observed,
        user_ids,
        video_ids,
    )

    if comparable_scores:

        errors = evaluate_prediction_errors(
            model,
            heldout,
            user_ids,
            video_ids,
        )

        results.update(errors)

    else:

        results.update({
            "MAE": None,
            "RMSE": None,
            "prediction_pairs": None,
        })

    return results


# ==================================================
# 6. RECUPERATION DU TEMPS D'ENTRAINEMENT
# ==================================================

def get_training_time(model_name):

    path = METRICS_DIR / "training_times.json"

    if not path.exists():

        print(
            "Attention : temps d'entrainement indisponible."
        )

        return None

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        training_times = json.load(file)

    model_info = training_times.get(
        model_name,
        {}
    )

    return model_info.get(
        "training_time_seconds"
    )


# ==================================================
# 7. SAUVEGARDE DES RESULTATS
# ==================================================

def save_results(results, model_name, split_name):

    output_path = (
        METRICS_DIR
        / f"{model_name}_{split_name}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nResultats sauvegardes :", output_path)


# ==================================================
# 8. PROGRAMME PRINCIPAL
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["all", *MODELS.keys()],
        default="baseline",
    )

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    args = parser.parse_args()

    create_directories()

    print("=" * 55)
    print("SCROLITOK - EVALUATION DES MODELES")
    print("=" * 55)

    # 1. Selection du dataset
    split_path = (
        VALIDATION_PATH
        if args.split == "validation"
        else TEST_PATH
    )

    heldout = pd.read_parquet(
        split_path,
        columns=[
            "user_id",
            "video_id",
            "score",
            "is_positive",
        ],
    )

    # 2. Chargement du masque et des mappings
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

    if observed.shape != (
        len(user_ids),
        len(video_ids),
    ):
        raise ValueError(
            "Dimensions du masque incompatibles"
        )

    print("Split :", args.split)
    print("Interactions :", len(heldout))
    print("Utilisateurs du Train :", len(user_ids))
    print("Videos du Train :", len(video_ids))

    # 3. Selection des modeles
    selected_models = (
        list(MODELS.keys())
        if args.model == "all"
        else [args.model]
    )

    # Verifier la disponibilite des modeles
    for name in selected_models:

        _, path = load_model_class(name)

        if not path.exists():
            raise FileNotFoundError(
                f"Modele non entraine : {name}\n"
                f"Fichier attendu : {path}"
            )

    # 4. Modeles avec des scores comparables
    comparable_models = {
        "baseline",
        "user_knn",
    }

    # 5. Evaluation
    for name in selected_models:

        print("\n" + "=" * 55)
        print("MODELE :", name)
        print("=" * 55)

        model_class, path = load_model_class(name)

        model = model_class.load(path)

        results = evaluate_model(
            model,
            heldout,
            observed,
            user_ids,
            video_ids,
            comparable_scores=(
                name in comparable_models
            ),
        )

        # 6. Informations supplementaires
        results["model"] = (
            "Baseline" if name == "baseline" else name
        )

        results["split"] = args.split

        results["training_time_seconds"] = (
            get_training_time(name)
        )

        # 7. Affichage
        print(
            json.dumps(
                results,
                indent=4,
                allow_nan=False,
            )
        )

        # 8. Sauvegarde
        save_results(
            results,
            model_name=name,
            split_name=args.split,
        )

        del model

    print("\nEVALUATION TERMINEE")


if __name__ == "__main__":
    main()
