from pathlib import Path

# 1. Configuration generale
PROJECT_NAME = "ScroliTok"
RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parent.parent


# 2. Dossiers du projet
DATA_DIR = ROOT_DIR / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MATRICES_DIR = DATA_DIR / "matrices"
DEMO_DIR = DATA_DIR / "demo"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

FRONTEND_DIR = ROOT_DIR / "frontend"
VIDEOS_DIR = FRONTEND_DIR / "assets" / "videos"
THUMBNAILS_DIR = FRONTEND_DIR / "assets" / "thumbnails"


# 3. Donnees sources
BIG_MATRIX_PATH = RAW_DIR / "big_matrix.csv"
ITEM_CATEGORIES_PATH = RAW_DIR / "item_categories.csv"
CAPTION_CATEGORY_PATH = RAW_DIR / "kuairec_caption_category.csv"


# 4. Donnees preparees
INTERACTIONS_PATH = PROCESSED_DIR / "interactions.parquet"
ITEMS_PATH = PROCESSED_DIR / "items.parquet"

TRAIN_PATH = PROCESSED_DIR / "train.parquet"
VALIDATION_PATH = PROCESSED_DIR / "validation.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"

DATASET_STATS_PATH = PROCESSED_DIR / "dataset_stats.json"


# 5. Matrices utilisateur-video
TRAIN_MATRIX_PATH = MATRICES_DIR / "train_matrix.npz"
TRAIN_OBSERVED_PATH = MATRICES_DIR / "train_observed.npz"

USER_IDS_PATH = MATRICES_DIR / "user_ids.npy"
VIDEO_IDS_PATH = MATRICES_DIR / "video_ids.npy"


# 6. Modeles de recommandation
BASELINE_MODEL_PATH = MODELS_DIR / "baseline.joblib"
USER_KNN_MODEL_PATH = MODELS_DIR / "user_knn.joblib"
ITEM_KNN_MODEL_PATH = MODELS_DIR / "item_knn.joblib"

FACTORIZATION_MODEL_PATH = MODELS_DIR / "matrix_factorization.joblib"

CONTENT_MODEL_PATH = MODELS_DIR / "content_based.joblib"
HYBRID_MODEL_PATH = MODELS_DIR / "hybrid.joblib"


# 7. Evaluation
TOP_K_VALUES = [5, 10, 20, 50]

MODEL_COMPARISON_CSV = METRICS_DIR / "model_comparison.csv"
MODEL_COMPARISON_JSON = METRICS_DIR / "model_comparison.json"


# 8. Catalogue de demonstration
DEMO_VIDEOS_PATH = DEMO_DIR / "videos.csv"


# 9. Creation automatique des dossiers
def create_directories():

    directories = [
        RAW_DIR,
        PROCESSED_DIR,
        MATRICES_DIR,
        DEMO_DIR,
        MODELS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        VIDEOS_DIR,
        THUMBNAILS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# 10. Verification
if __name__ == "__main__":

    create_directories()

    print(f"Projet : {PROJECT_NAME}")
    print(f"Racine : {ROOT_DIR}")

    datasets = [
        BIG_MATRIX_PATH,
        ITEM_CATEGORIES_PATH,
        CAPTION_CATEGORY_PATH,
    ]

    for dataset in datasets:
        if dataset.exists():
            print(f"[OK] {dataset.name}")
        else:
            print(f"[MANQUANT] {dataset.name}")

    if all(dataset.exists() for dataset in datasets):
        print("Configuration reussie !")
    else:
        print("Certains fichiers sont manquants.")
