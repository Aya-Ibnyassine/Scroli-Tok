
import json

from src.config import METRICS_DIR
from src.train import MODELS
from src.compare_models import load_results, check_protocol


RELEVANCE_THRESHOLD = 0.5421081185340881
NORMALIZATION = "watch_ratio / (1 + watch_ratio)"
SELECTION_METRIC = "NDCG@10"

METRICS = [
    "PRECISION@10",
    "RECALL@10",
    "NDCG@10",
    "F1@10",
    "Coverage@10",
]

CONFIG_PATH = (
    METRICS_DIR.parent.parent
    / "artifacts"
    / "config"
    / "recommendation_config.json"
)


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_config():

    validation, missing_validation = load_results("validation")
    test, missing_test = load_results("test")

    if missing_validation or missing_test:
        raise ValueError(
            f"Resultats manquants : "
            f"Validation={missing_validation}, Test={missing_test}"
        )

    check_protocol(validation)
    check_protocol(test)

    training = read_json(
        METRICS_DIR / "training_times.json"
    )

    validation_by_model = {
        result["model"]: result
        for result in validation
    }

    test_by_model = {
        result["model"]: result
        for result in test
    }

    models = {}

    for name in MODELS:

        val = validation_by_model[name]
        tst = test_by_model[name]
        info = training[name]

        params = info.get("parameters")

        if name in (
            "user_knn",
            "item_knn",
            "matrix_factorization",
            "content_based",
            "hybrid",
        ):

            optimization = read_json(
                METRICS_DIR / f"optimization_{name}.json"
            )

            if optimization["split"] != "validation":
                raise ValueError(
                    f"Split optimisation invalide : {name}"
                )

            if optimization["best_params"] != params:
                raise ValueError(
                    f"Parametres incompatibles : {name}"
                )

        models[name] = {
            "evaluated": True,
            "parameters": params,
            "parameters_source": info.get(
                "parameters_source"
            ),
            "validation_metrics": {
                metric: val[metric]
                for metric in METRICS
            },
            "test_metrics": {
                metric: tst[metric]
                for metric in METRICS
            },
        }

    best_validation = max(
        validation,
        key=lambda result: result[SELECTION_METRIC]
    )

    best_test = max(
        test,
        key=lambda result: result[SELECTION_METRIC]
    )

    hybrid_weights = models["hybrid"]["parameters"]["weights"]

    if abs(sum(hybrid_weights.values()) - 1.0) > 1e-8:
        raise ValueError("Poids Hybrid invalides")

    return {
        "project": "ScroliTok",
        "status": "final",
        "ready_for_online": True,

        "dataset": {
            "name": "KuaiRec Big Matrix",
            "total_interactions": 12530806,
            "split_strategy": "chronological",
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
        },

        "normalization": {
            "formula": NORMALIZATION,
            "offline_relevance_threshold": RELEVANCE_THRESHOLD,
            "threshold_method": "train_quantile_75",
        },

        "selection": {
            "metric": SELECTION_METRIC,
            "split": "validation",
            "selected_model": best_validation["model"],
            "best_observed_model": best_validation["model"],
            "best_observed_score": best_validation[
                SELECTION_METRIC
            ],
            "selected_model_test_score": test_by_model[
                best_validation["model"]
            ][SELECTION_METRIC],
            "best_test_model": best_test["model"],
            "best_test_score": best_test[SELECTION_METRIC],
            "missing_models": [],
        },

        "recency": {
            "window_days": 1,
            "method": "interaction_frequency",
            "source": "validation_recency_diagnostic",
            "requires_online_validation": True,
        },

        "models": models,

        "hybrid": {
            "weights": hybrid_weights,
            "optimized": True,
        },

        "online_policy": {
            "reuse_offline_parameters": True,
            "reuse_offline_user_ids": False,
            "reuse_offline_video_ids": False,
            "reuse_offline_matrices": False,
            "reuse_offline_latent_factors": False,
            "train_on_real_app_interactions": True,
            "revalidate_parameters_online": True,
            "cold_start": "user_interests",
            "fallback": "content_based",
        },
    }


def save_config(config):

    CONFIG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CONFIG_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("Configuration sauvegardee :", CONFIG_PATH)


def main():

    config = build_config()
    save_config(config)

    selection = config["selection"]

    print("\n===== CONFIGURATION OFFLINE FINALE =====")

    print("Statut :", config["status"])
    print("Modele selectionne :", selection["selected_model"])
    print("NDCG@10 Validation :", selection["best_observed_score"])
    print("NDCG@10 Test :", selection["selected_model_test_score"])
    print("Meilleur modele Test :", selection["best_test_model"])
    print("Meilleur NDCG@10 Test :", selection["best_test_score"])
    print("Pret pour Online :", config["ready_for_online"])

    print("\nEXPORT TERMINE")


if __name__ == "__main__":
    main()
