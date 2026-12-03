
import argparse
import json

import pandas as pd

from src.config import METRICS_DIR
from src.train import MODELS


# ==========================================
# 1. CHARGEMENT DES RESULTATS
# ==========================================

def load_results(split):

    results = []
    missing = []

    for name in MODELS:

        path = METRICS_DIR / f"{name}_{split}.json"

        if not path.exists():

            missing.append(name)
            continue

        with path.open("r", encoding="utf-8") as file:

            data = json.load(file)

        if data.get("split") != split:

            raise ValueError(
                f"Split incorrect : {path}"
            )

        data["model"] = name

        results.append(data)

    return results, missing


# ==========================================
# 2. VERIFICATION DE LA COMPARABILITE
# ==========================================

def check_protocol(results):

    fields = [
        "evaluated_users",
        "excluded_users",
        "total_positive_pairs",
        "eligible_positive_pairs",
        "candidate_catalogue_size",
    ]

    reference = results[0]

    for result in results[1:]:

        for field in fields:

            if result.get(field) != reference.get(field):

                raise ValueError(
                    f"Protocole incompatible : "
                    f"{result['model']} - {field}"
                )


# ==========================================
# 3. TABLEAU COMPARATIF
# ==========================================

def build_comparison(results):

    df = pd.DataFrame(results)

    columns = ["model", "split"]

    for k in [5, 10, 20, 50]:

        columns.extend([
            f"PRECISION@{k}",
            f"RECALL@{k}",
            f"NDCG@{k}",
            f"F1@{k}",
            f"Coverage@{k}",
        ])

    columns.extend([
        "MAE",
        "RMSE",
        "training_time_seconds",
        "inference_time_ms_per_user",
        "evaluated_users",
        "excluded_users",
        "total_positive_pairs",
        "eligible_positive_pairs",
        "candidate_catalogue_size",
    ])

    df = df.reindex(columns=columns)

    df = df.sort_values(
        by="NDCG@10",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    return df


# ==========================================
# 4. SAUVEGARDE
# ==========================================

def save_comparison(df, split):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        METRICS_DIR /
        f"model_comparison_{split}.csv"
    )

    json_path = (
        METRICS_DIR /
        f"model_comparison_{split}.json"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    df.to_json(
        json_path,
        orient="records",
        indent=4,
        force_ascii=False,
        double_precision=15,
    )

    print("\nCSV :", csv_path)
    print("JSON :", json_path)


# ==========================================
# 5. AFFICHAGE
# ==========================================

def display_comparison(df):

    columns = [
        "model",
        "PRECISION@10",
        "RECALL@10",
        "NDCG@10",
        "F1@10",
        "Coverage@10",
        "training_time_seconds",
        "inference_time_ms_per_user",
    ]

    print("\n===== COMPARAISON DES MODELES =====\n")

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}",
        )
    )

    best = df.dropna(subset=["NDCG@10"])

    if not best.empty:

        print("\nMeilleur modele disponible :")

        print("Modele :", best.iloc[0]["model"])
        print("NDCG@10 :", best.iloc[0]["NDCG@10"])


# ==========================================
# 6. PROGRAMME PRINCIPAL
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
    )

    args = parser.parse_args()

    results, missing = load_results(args.split)

    if not results:

        raise FileNotFoundError(
            "Aucun resultat disponible"
        )

    if missing:

        print("Comparaison partielle.")

        print(
            "Modeles non encore evalues :",
            ", ".join(missing),
        )

    check_protocol(results)

    df = build_comparison(results)

    display_comparison(df)

    save_comparison(df, args.split)

    print("\nCOMPARAISON TERMINEE")


if __name__ == "__main__":
    main()
