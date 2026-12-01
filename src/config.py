"""
config.py
=========
Point d'entrée unique pour TOUTE la configuration du projet "CHNO NTIYB ?".

Centralise :
    - Les chemins de fichiers (data brute, data traitée, modèles)
    - Les hyperparamètres des modèles (TF-IDF, SVD, NMF, hybride)
    - La liste noire des "ingrédients basiques" à ignorer dans le score
      de couverture (sel, eau, poivre, huile, etc.)
    - La liste noire Halal (ingrédients non-halal à filtrer systématiquement)
    - Le dictionnaire de traduction Français -> Anglais pour les ingrédients
      (le dataset Food.com est entièrement en anglais)

Aucune valeur "magique" ne doit être codée en dur ailleurs dans le projet :
tout hyperparamètre ou chemin doit être importé depuis ce module.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. ARBORESCENCE DU PROJET
# --------------------------------------------------------------------------- #
# ROOT_DIR = racine du dépôt (le dossier qui contient src/, data/, models/, ...)
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"

# Fichiers bruts attendus (téléchargés manuellement depuis Kaggle, cf. README)
RAW_RECIPES_PATH: Path = RAW_DATA_DIR / "RAW_recipes.csv"
RAW_INTERACTIONS_PATH: Path = RAW_DATA_DIR / "RAW_interactions.csv"

# Fichiers traités (générés par src/preprocessing.py)
RECIPES_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "recipes_clean.parquet"
INTERACTIONS_CLEAN_PATH: Path = PROCESSED_DATA_DIR / "interactions_clean.parquet"
TRAIN_INTERACTIONS_PATH: Path = PROCESSED_DATA_DIR / "train_interactions.parquet"
TEST_INTERACTIONS_PATH: Path = PROCESSED_DATA_DIR / "test_interactions.parquet"
USER_ID_MAP_PATH: Path = PROCESSED_DATA_DIR / "user_id_map.joblib"
RECIPE_ID_MAP_PATH: Path = PROCESSED_DATA_DIR / "recipe_id_map.joblib"
POPULARITY_SCORES_PATH: Path = PROCESSED_DATA_DIR / "popularity_scores.joblib"

# Modèles entraînés (générés par src/content_based.py et src/collaborative.py)
CONTENT_MODEL_PATH: Path = MODELS_DIR / "content_based_model.joblib"
COLLAB_MODEL_PATH: Path = MODELS_DIR / "collaborative_model.joblib"

for _dir in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# 2. GRAINE ALEATOIRE GLOBALE (reproductibilité)
# --------------------------------------------------------------------------- #
RANDOM_SEED: int = 42


# --------------------------------------------------------------------------- #
# 3. PREPROCESSING
# --------------------------------------------------------------------------- #
# Filtrage K-core : chaque utilisateur et chaque recette conservés doivent
# avoir AU MOINS K interactions, sinon ils sont retirés (itérativement).
K_CORE_MIN_INTERACTIONS: int = 5

# Les interactions Food.com avec rating == 0 signifient en réalité
# "l'utilisateur a laissé un commentaire mais pas de note explicite".
# On les ré-impute via une analyse de sentiment du texte de la review
# plutôt que de les supprimer (perte d'information sinon).
IMPUTE_ZERO_RATINGS: bool = True
# Score de sentiment VADER (compound, dans [-1, 1]) -> note imputée [1, 5]
SENTIMENT_TO_RATING_BINS = [
    (-1.00, -0.50, 1.0),
    (-0.50, -0.05, 2.0),
    (-0.05, 0.05, 3.0),
    (0.05, 0.50, 4.0),
    (0.50, 1.01, 5.0),
]
# Si la review est vide/NaN et rating == 0 -> on utilise cette note neutre
DEFAULT_NEUTRAL_RATING: float = 3.0

# Proportion de test (split "leave-last-out" par utilisateur)
TEST_SIZE_PER_USER: float = 0.2
# Nombre minimum d'interactions pour qu'un utilisateur soit éligible au split
# train/test (sinon toutes ses interactions vont dans le train)
MIN_INTERACTIONS_FOR_SPLIT: int = 5


# --------------------------------------------------------------------------- #
# 4. CONTENT-BASED FILTERING
# --------------------------------------------------------------------------- #
CONTENT_VECTORIZATION_METHOD: str = "tfidf"  # "tfidf" ou "embeddings"
SENTENCE_TRANSFORMER_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

TFIDF_MAX_FEATURES: int = 5000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)
TFIDF_MIN_DF: int = 2

# Poids du score sémantique (description/tags) vs score de couverture
# d'ingrédients dans le score "content-based" final.
CONTENT_SEMANTIC_WEIGHT: float = 0.3
CONTENT_COVERAGE_WEIGHT: float = 0.7

# Nombre max d'ingrédients manquants tolérés avant qu'une recette soit
# totalement exclue des recommandations (contrainte dure, cf. hybrid_recommender)
DEFAULT_MAX_MISSING_INGREDIENTS: int = 2


# --------------------------------------------------------------------------- #
# 5. COLLABORATIVE FILTERING
# --------------------------------------------------------------------------- #
# IMPORTANT : on utilise volontairement scipy.sparse.linalg.svds (SVD) et
# sklearn.decomposition.NMF plutôt que `scikit-surprise`, car cette dernière
# nécessite un compilateur C++ (Visual C++ Build Tools) pour s'installer sous
# Windows, ce qui casse fréquemment l'installation pour les débutants.
# scipy et scikit-learn fournissent des wheels pré-compilées multiplateformes.
COLLAB_METHOD: str = "svd"  # "svd" ou "nmf"
COLLAB_N_FACTORS: int = 20
COLLAB_NMF_MAX_ITER: int = 200
COLLAB_MIN_INTERACTIONS_PER_USER: int = 1  # pour figurer dans la matrice creuse

# Seuil de "cold start" : si un utilisateur a STRICTEMENT MOINS que ce nombre
# d'interactions dans le train set, le moteur hybride bascule à 100% sur le
# content-based + popularité bayésienne (voir hybrid_recommender.py).
COLD_START_MIN_INTERACTIONS: int = 3


# --------------------------------------------------------------------------- #
# 6. POPULARITE BAYESIENNE
# --------------------------------------------------------------------------- #
# Formule : score = (v / (v + m)) * R + (m / (v + m)) * C
#   R = note moyenne de la recette, v = nombre de votes de la recette
#   C = note moyenne globale (toutes recettes confondues)
#   m = nombre minimum de votes requis pour "faire confiance" à R seule
BAYESIAN_MIN_VOTES_M: int = 10


# --------------------------------------------------------------------------- #
# 7. MOTEUR HYBRIDE
# --------------------------------------------------------------------------- #
# Poids par défaut (utilisateur "chaud", c-a-d avec historique suffisant)
HYBRID_WEIGHT_CONTENT: float = 0.45
HYBRID_WEIGHT_COLLABORATIVE: float = 0.40
HYBRID_WEIGHT_POPULARITY: float = 0.15

# Poids en mode cold start (nouvel utilisateur / utilisateur inconnu)
HYBRID_COLD_START_WEIGHT_CONTENT: float = 0.75
HYBRID_COLD_START_WEIGHT_COLLABORATIVE: float = 0.0
HYBRID_COLD_START_WEIGHT_POPULARITY: float = 0.25

DEFAULT_TOP_K: int = 10


# --------------------------------------------------------------------------- #
# 8. EVALUATION
# --------------------------------------------------------------------------- #
EVAL_TOP_K_LIST = [5, 10, 20]
BINARY_RATING_THRESHOLD: float = 4.0  # note >= 4 => "aimé" (classe positive)
N_NEGATIVES_1_VS_99: int = 99         # protocole leave-one-out 1-vs-99
FRIGO_SIMULATION_N_SAMPLES: int = 300
FRIGO_SIMULATION_MIN_KNOWN_RATIO: float = 0.6
FRIGO_SIMULATION_MAX_KNOWN_RATIO: float = 0.9


# --------------------------------------------------------------------------- #
# 9. INGREDIENTS "BASIQUES" (exclus du calcul de couverture)
# --------------------------------------------------------------------------- #
# Ces ingrédients sont supposés "toujours disponibles" dans un foyer et ne
# doivent donc JAMAIS compter comme "ingrédient manquant", ni gonfler
# artificiellement le score de couverture.
BASIC_INGREDIENTS: set[str] = {
    "salt", "water", "pepper", "black pepper", "white pepper",
    "ground black pepper", "oil", "olive oil", "vegetable oil",
    "cooking oil", "sugar", "white sugar", "brown sugar",
    "butter", "flour", "all-purpose flour", "baking powder",
    "baking soda", "vanilla", "vanilla extract", "ice", "ice cube",
    "ice water", "cold water", "warm water", "hot water",
    "cooking spray", "nonstick cooking spray", "garlic powder",
    "onion powder", "paprika", "cinnamon", "ground cinnamon",
}


# --------------------------------------------------------------------------- #
# 10. BLACKLIST HALAL
# --------------------------------------------------------------------------- #
# Toute recette contenant au moins un de ces ingrédients (sous-chaîne,
# recherche insensible à la casse) est exclue si l'utilisateur active le
# filtre "Halal uniquement" dans l'application.
HALAL_BLACKLIST: set[str] = {
    "pork", "pork loin", "pork chop", "pork belly", "pork shoulder",
    "pork sausage", "bacon", "ham", "prosciutto", "pancetta", "lard",
    "salami", "pepperoni", "chorizo", "gelatin", "gelatine",
    "wine", "red wine", "white wine", "cooking wine", "rice wine",
    "beer", "rum", "brandy", "whiskey", "whisky", "vodka", "liqueur",
    "sherry", "marsala wine", "bourbon", "sake", "champagne",
    "vanilla extract (alcohol based)", "pork stock", "pork broth",
    "pork fat", "bacon fat", "pork rind",
}


# --------------------------------------------------------------------------- #
# 11. DICTIONNAIRE DE TRADUCTION FRANCAIS -> ANGLAIS (INGREDIENTS)
# --------------------------------------------------------------------------- #
# Le dataset Food.com étant exclusivement en anglais, toute saisie utilisateur
# en français est normalisée via ce dictionnaire avant le matching.
# Clés et valeurs en minuscules, sans accents nécessaires côté clé (la
# fonction de normalisation dans content_based.py retire les accents).
FR_TO_EN_INGREDIENTS: dict[str, str] = {
    # Viandes et poissons
    "poulet": "chicken", "boeuf": "beef", "bœuf": "beef", "veau": "veal",
    "agneau": "lamb", "mouton": "mutton", "dinde": "turkey",
    "canard": "duck", "porc": "pork", "saucisse": "sausage",
    "poisson": "fish", "saumon": "salmon", "thon": "tuna",
    "crevette": "shrimp", "crevettes": "shrimp", "calamar": "squid",
    "merguez": "merguez sausage", "jambon": "ham",
    # Légumes
    "oignon": "onion", "oignons": "onion", "ail": "garlic",
    "tomate": "tomato", "tomates": "tomato", "pomme de terre": "potato",
    "pommes de terre": "potato", "patate": "potato",
    "carotte": "carrot", "carottes": "carrot", "courgette": "zucchini",
    "courgettes": "zucchini", "aubergine": "eggplant",
    "poivron": "bell pepper", "poivron rouge": "red bell pepper",
    "poivron vert": "green bell pepper", "champignon": "mushroom",
    "champignons": "mushroom", "epinard": "spinach", "épinard": "spinach",
    "epinards": "spinach", "épinards": "spinach", "haricot vert": "green bean",
    "haricots verts": "green bean", "petit pois": "pea", "petits pois": "pea",
    "concombre": "cucumber", "laitue": "lettuce", "salade": "lettuce",
    "chou": "cabbage", "chou-fleur": "cauliflower", "brocoli": "broccoli",
    "betterave": "beet", "navet": "turnip", "celeri": "celery",
    "céleri": "celery", "mais": "corn", "maïs": "corn",
    "citrouille": "pumpkin", "courge": "squash",
    # Fruits
    "pomme": "apple", "banane": "banana", "orange": "orange",
    "citron": "lemon", "citron vert": "lime", "fraise": "strawberry",
    "fraises": "strawberry", "raisin": "grape", "raisins": "grape",
    "ananas": "pineapple", "mangue": "mango", "peche": "peach",
    "pêche": "peach", "poire": "pear", "abricot": "apricot",
    "datte": "date", "dattes": "date", "figue": "fig",
    # Produits laitiers / oeufs
    "oeuf": "egg", "œuf": "egg", "oeufs": "egg", "œufs": "egg",
    "lait": "milk", "beurre": "butter", "fromage": "cheese",
    "creme": "cream", "crème": "cream", "creme fraiche": "sour cream",
    "crème fraîche": "sour cream", "yaourt": "yogurt", "yogourt": "yogurt",
    "parmesan": "parmesan cheese", "mozzarella": "mozzarella cheese",
    # Epicerie / feculents
    "riz": "rice", "pates": "pasta", "pâtes": "pasta", "farine": "flour",
    "sucre": "sugar", "sel": "salt", "poivre": "pepper", "huile": "oil",
    "huile d'olive": "olive oil", "vinaigre": "vinegar", "miel": "honey",
    "pain": "bread", "semoule": "semolina", "couscous": "couscous",
    "lentille": "lentil", "lentilles": "lentil", "pois chiche": "chickpea",
    "pois chiches": "chickpea", "haricot": "bean", "haricots": "bean",
    "levure": "yeast", "bicarbonate": "baking soda",
    # Herbes / epices
    "persil": "parsley", "coriandre": "cilantro", "menthe": "mint",
    "basilic": "basil", "thym": "thyme", "laurier": "bay leaf",
    "cumin": "cumin", "curcuma": "turmeric", "gingembre": "ginger",
    "cannelle": "cinnamon", "safran": "saffron", "paprika": "paprika",
    "piment": "chili pepper", "ciboulette": "chive", "romarin": "rosemary",
    "muscade": "nutmeg", "cardamome": "cardamom", "clou de girofle": "clove",
    "noix": "walnut", "amande": "almond", "amandes": "almond",
    "noisette": "hazelnut", "cacahuete": "peanut", "cacahuète": "peanut",
    "sesame": "sesame", "sésame": "sesame",
    # Liquides / divers
    "eau": "water", "bouillon": "broth", "jus": "juice",
    "jus de citron": "lemon juice", "vin": "wine", "chocolat": "chocolate",
    "cafe": "coffee", "café": "coffee", "the": "tea", "thé": "tea",
}
