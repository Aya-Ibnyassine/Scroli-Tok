
import json

from src.config import METRICS_DIR
from src.compare_models import load_results, check_protocol


MODELS = [
    "user_knn",
    "item_knn",
    "matrix_factorization",
    "hybrid",
]


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    training = read_json(
        METRICS_DIR / "training_times.json"
    )

    recovered = []

    for name in MODELS:

        optimization = read_json(
            METRICS_DIR / f"optimization_{name}.json"
        )

        info = training[name]

        if optimization["split"] != "validation":
            raise ValueError(f"Split invalide : {name}")

        if optimization["model"] != name:
            raise ValueError(f"Modele invalide : {name}")

        if optimization["best_params"] != info["parameters"]:
            raise ValueError(
                f"Parametres incompatibles : {name}"
            )

        metrics = dict(optimization["best_metrics"])

        metrics.update({
            "model": name,
            "split": "validation",
            "parameters": optimization["best_params"],
            "training_time_seconds": info[
                "training_time_seconds"
            ],
            "metrics_source": "validation_optimization",
        })

        recovered.append(metrics)

    existing, _ = load_results("validation")

    reference = [
        result for result in existing
        if result["model"] not in MODELS
    ]

    # Verification du protocole avant sauvegarde.
    check_protocol(reference + recovered)

    for metrics in recovered:

        name = metrics["model"]

        path = METRICS_DIR / f"{name}_validation.json"

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                metrics,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        print(
            f"{name} : "
            f"NDCG@10 = {metrics['NDCG@10']:.8f}"
        )

        print("Resultats sauvegardes :", path)

    print("\nIMPORT TERMINE - Aucun recalcul effectue")


if __name__ == "__main__":
    main()
