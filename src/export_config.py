
import json

from src.config import METRICS_DIR
from src.train import MODELS
from src.compare_models import load_results, check_protocol


# ==========================================
# 1. CONFIGURATION SCIENTIFIQUE COMMUNE
# ==========================================

RELEVANCE_THRESHOLD = 0.5421081185340881

NORMALIZATION = "watch_ratio / (1 + watch_ratio)"

SELECTION_METRIC = "NDCG@10"


# ==========================================
# 2. CHARGEMENT DES INFORMATIONS
# ==========================================

def load_training_info():

    path = METRICS_DIR / "training_times.json"

    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 3. CONSTRUCTION DE LA CONFIGURATION
# ==========================================

def build_config():

    results, missing = load_results("validation")

    if not results:
        raise ValueError("Aucun resultat disponible")

    check_protocol(results)

    training = load_training_info()

    results_by_model = {
        result["model"]: result
        for result in results
    }

    models = {}

    for name in MODELS:

        metrics = results_by_model.get(name)
        info = training.get(name, {})

        models[name] = {
            "evaluated": metrics is not None,
            "parameters": info.get("parameters"),
            "parameters_source": info.get(
                "parameters_source"
            ),
            "validation_metrics": {
                metric: metrics.get(metric)
                for metric in [
                    "PRECISION@10",
                    "RECALL@10",
                    "NDCG@10",
                    "F1@10",
                    "Coverage@10",
                ]
            } if metrics is not None else None,
        }

    available = [
        result for result in results
        if result.get(SELECTION_METRIC) is not None
    ]

    best = (
        max(
            available,
            key=lambda result: result[SELECTION_METRIC]
        )
        if available else None
    )

    config = {
        "project": "ScroliTok",
        "status": "draft",
        "ready_for_online": False,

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
            "offline_relevance_threshold": (
                RELEVANCE_THRESHOLD
            ),
            "threshold_method": "train_quantile_75",
        },

        "selection": {
            "metric": SELECTION_METRIC,
            "split": "validation",
            "selected_model": None,
            "best_observed_model": (
                best["model"] if best else None
            ),
            "best_observed_score": (
                best[SELECTION_METRIC] if best else None
            ),
            "missing_models": missing,
        },

        "recency": {
            "window_days": 1,
            "method": "interaction_frequency",
            "source": "validation_recency_diagnostic",
            "requires_online_validation": True,
        },

        "models": models,

        "hybrid": {
            "weights": None,
            "optimized": False,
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

    return config


# ==========================================
# 4. SAUVEGARDE
# ==========================================

def save_config(config):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        METRICS_DIR /
        "recommendation_config_draft.json"
    )

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("Configuration sauvegardee :", path)


# ==========================================
# 5. PROGRAMME PRINCIPAL
# ==========================================

def main():

    config = build_config()

    save_config(config)

    print("\n===== CONFIGURATION OFFLINE =====")

    print("Statut :", config["status"])

    print(
        "Meilleur modele actuel :",
        config["selection"]["best_observed_model"],
    )

    print(
        "NDCG@10 :",
        config["selection"]["best_observed_score"],
    )

    print(
        "Modeles manquants :",
        config["selection"]["missing_models"],
    )

    print(
        "Pret pour Online :",
        config["ready_for_online"],
    )

    print("\nEXPORT TERMINE")


if __name__ == "__main__":
    main()
