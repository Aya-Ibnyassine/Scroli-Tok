"""
preprocessing.py
=================
Pipeline complet de nettoyage et de préparation des données brutes Food.com :
    1. Chargement et parsing des colonnes "liste Python stringifiée"
       (ingredients, tags, steps, nutrition).
    2. Imputation NLP des notes rating == 0 via analyse de sentiment
       (VADER) du texte de la review, plutôt qu'une suppression sèche.
    3. Filtrage K-core itératif (utilisateurs ET recettes avec >= K
       interactions) pour densifier la matrice utilisateur-item et
       stabiliser la factorisation matricielle.
    4. Split train/test "leave-last-out" par utilisateur (les interactions
       les plus récentes de chaque utilisateur actif vont dans le test set,
       ce qui simule un scénario réaliste de prédiction du futur).
    5. Sauvegarde au format Parquet (données) et Joblib (mappings d'index).

Usage (CLI) :
    python -m src.preprocessing
"""

from __future__ import annotations

import ast
import logging
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("preprocessing")


# --------------------------------------------------------------------------- #
# 1. PARSING DES COLONNES "LISTE STRINGIFIEE"
# --------------------------------------------------------------------------- #
def _safe_literal_eval(value: Any) -> list:
    """Parse une chaîne représentant une liste Python (ex: "['a', 'b']").

    Retourne une liste vide en cas d'échec de parsing (valeur manquante,
    format corrompu, etc.) plutôt que de lever une exception qui casserait
    tout le pipeline sur une seule ligne défectueuse.
    """
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return []
    except (ValueError, SyntaxError):
        return []


NUTRITION_COLUMNS = [
    "calories",
    "total_fat_pdv",
    "sugar_pdv",
    "sodium_pdv",
    "protein_pdv",
    "saturated_fat_pdv",
    "carbohydrates_pdv",
]


def _explode_nutrition(df: pd.DataFrame) -> pd.DataFrame:
    """Éclate la colonne `nutrition` (liste de 7 floats) en 7 colonnes."""
    parsed = df["nutrition"].apply(_safe_literal_eval)
    # Garantit toujours 7 valeurs, même si la ligne est corrompue.
    padded = parsed.apply(
        lambda lst: (list(lst) + [0.0] * 7)[:7] if lst else [0.0] * 7
    )
    nutrition_df = pd.DataFrame(padded.tolist(), columns=NUTRITION_COLUMNS, index=df.index)
    return pd.concat([df.drop(columns=["nutrition"]), nutrition_df], axis=1)


def clean_ingredient_token(token: str) -> str:
    """Normalise un ingrédient unitaire : minuscules + espaces propres."""
    return " ".join(token.lower().strip().split())


def load_raw_recipes(path=None) -> pd.DataFrame:
    """Charge et nettoie `RAW_recipes.csv`."""
    path = path or config.RAW_RECIPES_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}\n"
            "Téléchargez le dataset 'Food.com Recipes and Interactions' sur "
            "Kaggle et placez RAW_recipes.csv dans data/raw/ "
            "(voir le README pour les instructions complètes)."
        )
    logger.info("Chargement de %s ...", path)
    df = pd.read_csv(path)

    # Parsing des colonnes "liste stringifiée"
    for col in ["tags", "steps", "ingredients"]:
        if col in df.columns:
            df[col] = df[col].apply(_safe_literal_eval)

    # Normalisation des ingrédients (minuscules, espaces propres)
    df["ingredients"] = df["ingredients"].apply(
        lambda lst: [clean_ingredient_token(tok) for tok in lst if clean_ingredient_token(tok)]
    )
    df["n_ingredients"] = df["ingredients"].apply(len)

    # Eclatement de la nutrition en colonnes numériques exploitables
    if "nutrition" in df.columns:
        df = _explode_nutrition(df)

    # Texte de fallback propre pour la vectorisation sémantique
    df["description"] = df["description"].fillna("")
    df["name"] = df["name"].fillna("recette sans nom")

    # Nettoyage des temps aberrants (ex: 0 min ou > 24h sont très suspects
    # mais on garde une tolérance large pour ne pas trop appauvrir le corpus)
    df = df[(df["minutes"] > 0) & (df["minutes"] <= 1440)].copy()

    # Dédoublonnage par id de recette
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)

    # On ne garde que les recettes avec au moins 1 ingrédient
    df = df[df["n_ingredients"] > 0].reset_index(drop=True)

    df = df.rename(columns={"id": "recipe_id"})
    logger.info("RAW_recipes.csv nettoyé : %d recettes conservées.", len(df))
    return df


# --------------------------------------------------------------------------- #
# 2. IMPUTATION NLP DES RATINGS == 0
# --------------------------------------------------------------------------- #
def _get_sentiment_analyzer():
    """Charge (et télécharge si besoin) l'analyseur de sentiment VADER."""
    import nltk

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        logger.info("Téléchargement du lexique VADER (une seule fois)...")
        nltk.download("vader_lexicon", quiet=True)

    from nltk.sentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def _sentiment_score_to_rating(compound: float) -> float:
    """Convertit un score VADER `compound` (dans [-1, 1]) en note [1, 5]."""
    for low, high, rating in config.SENTIMENT_TO_RATING_BINS:
        if low <= compound < high:
            return rating
    return config.DEFAULT_NEUTRAL_RATING


def impute_zero_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Réimpute les ratings == 0 à partir du sentiment du texte de la review.

    Rationale : sur Food.com, rating == 0 signifie très majoritairement
    "l'utilisateur a laissé un avis textuel sans cocher d'étoiles", et NON
    "l'utilisateur a détesté la recette". Les supprimer ferait perdre un
    volume important de signal ; les traiter comme un vrai 0/5 biaiserait
    fortement le modèle collaboratif. On les réestime donc via NLP.
    """
    df = df.copy()
    zero_mask = df["rating"] == 0

    if not config.IMPUTE_ZERO_RATINGS or zero_mask.sum() == 0:
        return df[df["rating"] > 0].reset_index(drop=True) if zero_mask.sum() else df

    logger.info("Imputation NLP de %d ratings == 0 ...", int(zero_mask.sum()))
    analyzer = _get_sentiment_analyzer()

    reviews = df.loc[zero_mask, "review"].fillna("").astype(str)

    def _score_row(text: str) -> float:
        text = text.strip()
        if not text:
            return config.DEFAULT_NEUTRAL_RATING
        compound = analyzer.polarity_scores(text)["compound"]
        return _sentiment_score_to_rating(compound)

    imputed_ratings = reviews.apply(_score_row)
    df.loc[zero_mask, "rating"] = imputed_ratings
    df["rating"] = df["rating"].astype(float)
    logger.info("Imputation terminée. Distribution des notes :\n%s", df["rating"].value_counts().sort_index())
    return df


def load_raw_interactions(path=None) -> pd.DataFrame:
    """Charge, nettoie et impute `RAW_interactions.csv`."""
    path = path or config.RAW_INTERACTIONS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}\n"
            "Téléchargez le dataset 'Food.com Recipes and Interactions' sur "
            "Kaggle et placez RAW_interactions.csv dans data/raw/."
        )
    logger.info("Chargement de %s ...", path)
    df = pd.read_csv(path)
    df = df.rename(columns={"user_id": "user_id", "recipe_id": "recipe_id"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)
    df = df.dropna(subset=["user_id", "recipe_id", "date"]).reset_index(drop=True)
    df = df.drop_duplicates(subset=["user_id", "recipe_id", "date"]).reset_index(drop=True)

    df = impute_zero_ratings(df)

    logger.info(
        "RAW_interactions.csv nettoyé : %d interactions, %d utilisateurs, %d recettes.",
        len(df), df["user_id"].nunique(), df["recipe_id"].nunique(),
    )
    return df


# --------------------------------------------------------------------------- #
# 3. FILTRAGE K-CORE ITERATIF
# --------------------------------------------------------------------------- #
def k_core_filtering(df: pd.DataFrame, k: int = None) -> pd.DataFrame:
    """Filtre itérativement utilisateurs et recettes jusqu'à ce que CHACUN
    ait au moins `k` interactions (propriété de "k-core" du graphe biparti
    utilisateur-recette). Nécessaire car filtrer une seule fois les
    utilisateurs peut faire retomber certaines recettes sous le seuil, et
    inversement : il faut donc itérer jusqu'à convergence.
    """
    k = k or config.K_CORE_MIN_INTERACTIONS
    df = df.copy()
    n_before = len(df)
    iteration = 0

    while True:
        iteration += 1
        user_counts = df["user_id"].value_counts()
        recipe_counts = df["recipe_id"].value_counts()

        valid_users = user_counts[user_counts >= k].index
        valid_recipes = recipe_counts[recipe_counts >= k].index

        new_df = df[
            df["user_id"].isin(valid_users) & df["recipe_id"].isin(valid_recipes)
        ]

        if len(new_df) == len(df):
            break
        df = new_df

    df = df.reset_index(drop=True)
    logger.info(
        "K-core filtering (k=%d) : %d -> %d interactions en %d itérations "
        "(%d utilisateurs, %d recettes restants).",
        k, n_before, len(df), iteration, df["user_id"].nunique(), df["recipe_id"].nunique(),
    )
    return df


# --------------------------------------------------------------------------- #
# 4. SPLIT TRAIN / TEST "LEAVE-LAST-OUT"
# --------------------------------------------------------------------------- #
def train_test_split_leave_last_out(
    df: pd.DataFrame, test_size: float = None, min_interactions: int = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split par utilisateur : les interactions les plus récentes (triées par
    `date`) partent dans le test set, dans la proportion `test_size`. Les
    utilisateurs avec moins de `min_interactions` interactions voient 100%
    de leurs interactions placées dans le train (ils ne peuvent pas être
    évalués de façon fiable, mais doivent quand même nourrir le modèle).
    """
    test_size = test_size if test_size is not None else config.TEST_SIZE_PER_USER
    min_interactions = min_interactions or config.MIN_INTERACTIONS_FOR_SPLIT

    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    train_frames, test_frames = [], []

    for _, group in df.groupby("user_id", sort=False):
        n = len(group)
        if n < min_interactions:
            train_frames.append(group)
            continue
        n_test = max(1, int(round(n * test_size)))
        train_frames.append(group.iloc[: n - n_test])
        test_frames.append(group.iloc[n - n_test:])

    train_df = pd.concat(train_frames, axis=0).reset_index(drop=True) if train_frames else df.iloc[0:0]
    test_df = pd.concat(test_frames, axis=0).reset_index(drop=True) if test_frames else df.iloc[0:0]

    logger.info(
        "Split train/test : %d interactions train (%.1f%%), %d interactions test (%.1f%%).",
        len(train_df), 100 * len(train_df) / len(df) if len(df) else 0,
        len(test_df), 100 * len(test_df) / len(df) if len(df) else 0,
    )
    return train_df, test_df


# --------------------------------------------------------------------------- #
# 5. POPULARITE BAYESIENNE (calculée une fois, sur le train set)
# --------------------------------------------------------------------------- #
def compute_bayesian_popularity(train_interactions: pd.DataFrame, m: int = None) -> pd.DataFrame:
    """Calcule le score de popularité bayésienne par recette, à partir du
    SEUL train set (pour éviter toute fuite d'information vers le test set).

    score = (v / (v + m)) * R + (m / (v + m)) * C
    """
    m = m or config.BAYESIAN_MIN_VOTES_M
    stats = train_interactions.groupby("recipe_id")["rating"].agg(["mean", "count"])
    stats.columns = ["mean_rating", "n_votes"]
    global_mean = train_interactions["rating"].mean()

    v, r = stats["n_votes"], stats["mean_rating"]
    stats["bayesian_score"] = (v / (v + m)) * r + (m / (v + m)) * global_mean
    stats = stats.reset_index()
    logger.info("Popularité bayésienne calculée pour %d recettes (C=%.3f, m=%d).", len(stats), global_mean, m)
    return stats


# --------------------------------------------------------------------------- #
# 6. PIPELINE PRINCIPAL
# --------------------------------------------------------------------------- #
def run_preprocessing() -> None:
    """Exécute le pipeline complet et sauvegarde tous les artefacts sur disque."""
    recipes_df = load_raw_recipes()
    interactions_df = load_raw_interactions()

    # On ne garde que les interactions pointant vers des recettes connues
    interactions_df = interactions_df[
        interactions_df["recipe_id"].isin(recipes_df["recipe_id"])
    ].reset_index(drop=True)

    interactions_df = k_core_filtering(interactions_df)

    # On restreint le catalogue de recettes à celles encore référencées
    # par au moins une interaction OU on garde tout le catalogue pour le
    # cold start (le content-based doit pouvoir recommander une recette
    # jamais notée). On garde donc TOUT le catalogue de recettes ici.
    train_df, test_df = train_test_split_leave_last_out(interactions_df)

    popularity_df = compute_bayesian_popularity(train_df)

    # Mappings id réel <-> index dense (utiles pour les matrices creuses)
    user_ids = sorted(interactions_df["user_id"].unique())
    recipe_ids = sorted(recipes_df["recipe_id"].unique())
    user_id_map = {uid: idx for idx, uid in enumerate(user_ids)}
    recipe_id_map = {rid: idx for idx, rid in enumerate(recipe_ids)}

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    recipes_df.to_parquet(config.RECIPES_CLEAN_PATH, index=False)
    interactions_df.to_parquet(config.INTERACTIONS_CLEAN_PATH, index=False)
    train_df.to_parquet(config.TRAIN_INTERACTIONS_PATH, index=False)
    test_df.to_parquet(config.TEST_INTERACTIONS_PATH, index=False)
    joblib.dump(user_id_map, config.USER_ID_MAP_PATH)
    joblib.dump(recipe_id_map, config.RECIPE_ID_MAP_PATH)
    joblib.dump(popularity_df, config.POPULARITY_SCORES_PATH)

    logger.info("Preprocessing terminé. Artefacts sauvegardés dans %s.", config.PROCESSED_DATA_DIR)


if __name__ == "__main__":
    try:
        run_preprocessing()
    except FileNotFoundError as exc:
        logger.error(str(exc))
        sys.exit(1)
