"""
ScroliTok - Content-Based Filtering
Responsable : Abdelhadi Amiri

Dataset : KuaiRec Big Matrix
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize


class ContentBasedModel:

    def __init__(
        self,
        category_weight=0.6,
        description_weight=0.4,
        max_features=4096,
        batch_size=256,
        positive_only=False,
        recency_half_life_days=None,
    ):
        if (
            category_weight < 0
            or description_weight < 0
            or category_weight + description_weight <= 0
        ):
            raise ValueError("Ponderations invalides.")

        total = category_weight + description_weight

        self.category_weight = category_weight / total
        self.description_weight = description_weight / total
        self.max_features = max_features
        self.batch_size = batch_size
        self.positive_only = bool(positive_only)
        if recency_half_life_days is not None:
            recency_half_life_days = float(recency_half_life_days)
            if not np.isfinite(recency_half_life_days) or recency_half_life_days <= 0:
                raise ValueError("Demi-vie invalide.")
        self.recency_half_life_days = recency_half_life_days

        self.category_encoder_ = None
        self.tfidf_ = None
        self.item_features_ = None
        self.user_profiles_ = None
        self.fitted_ = False

    # ==========================================
    # 1. PREPARATION DES CATEGORIES
    # ==========================================

    @staticmethod
    def _prepare_categories(value):

        if isinstance(value, str):
            value = value.strip()
            return [value] if value else []

        if isinstance(value, (list, tuple, set, np.ndarray)):
            return sorted({
                str(category).strip()
                for category in value
                if category is not None
                and not pd.isna(category)
                and str(category).strip()
            })

        return []

    # ==========================================
    # 2. CONSTRUCTION DES VECTEURS VIDEOS
    # ==========================================

    def _build_item_features(self, items):

        # Respecter l'ordre officiel des video_ids.
        metadata = (
            items.set_index("video_id")
            .reindex(self.video_ids_)
        )

        n_items = len(self.video_ids_)

        feature_blocks = []

        # --------------------------------------
        # A. Categories : Multi-Hot Encoding
        # --------------------------------------

        categories = metadata["categories"].apply(
            self._prepare_categories
        ).tolist()

        self.category_encoder_ = MultiLabelBinarizer(
            sparse_output=True
        )

        category_matrix = (
            self.category_encoder_
            .fit_transform(categories)
            .astype(np.float32)
        )

        if (
            category_matrix.shape[1] > 0
            and self.category_weight > 0
        ):
            category_matrix = normalize(
                category_matrix,
                norm="l2",
                axis=1,
            )

            category_matrix = category_matrix.multiply(
                np.sqrt(self.category_weight)
            )

            feature_blocks.append(category_matrix)

        # --------------------------------------
        # B. Descriptions : TF-IDF caracteres
        # --------------------------------------

        descriptions = (
            metadata["description"]
            .fillna("")
            .astype(str)
            .tolist()
        )

        self.tfidf_ = None

        if (
            any(text.strip() for text in descriptions)
            and self.description_weight > 0
        ):
            self.tfidf_ = TfidfVectorizer(
                analyzer="char",
                ngram_range=(1, 3),
                max_features=self.max_features,
                sublinear_tf=True,
                norm="l2",
                dtype=np.float32,
            )

            description_matrix = (
                self.tfidf_.fit_transform(descriptions)
            )

            description_matrix = description_matrix.multiply(
                np.sqrt(self.description_weight)
            )

            feature_blocks.append(description_matrix)

        # --------------------------------------
        # C. Fusion des caracteristiques
        # --------------------------------------

        if feature_blocks:

            features = sparse.hstack(
                feature_blocks,
                format="csr",
                dtype=np.float32,
            )

        else:

            features = sparse.csr_matrix(
                (n_items, 1),
                dtype=np.float32,
            )

        self.item_features_ = normalize(
            features,
            norm="l2",
            axis=1,
        ).tocsr()

        self.metadata_available_ = (
            self.item_features_.getnnz(axis=1) > 0
        )

    # ==========================================
    # 3. ENTRAINEMENT
    # ==========================================

    def fit(self, train, items, user_ids, video_ids):

        self.fitted_ = False

        required_train = {
            "user_id",
            "video_id",
            "score",
        }

        required_items = {
            "video_id",
            "categories",
            "description",
        }

        if not required_train.issubset(train.columns):
            raise ValueError(
                f"Colonnes train manquantes : "
                f"{required_train - set(train.columns)}"
            )

        if not required_items.issubset(items.columns):
            raise ValueError(
                f"Colonnes items manquantes : "
                f"{required_items - set(items.columns)}"
            )

        self.user_ids_ = np.asarray(user_ids)
        self.video_ids_ = np.asarray(video_ids)

        self.user_index_ = pd.Index(self.user_ids_)
        self.video_index_ = pd.Index(self.video_ids_)

        n_users = len(self.user_ids_)
        n_items = len(self.video_ids_)

        if n_users == 0 or n_items == 0:
            raise ValueError("Utilisateurs ou videos absents.")

        if not self.user_index_.is_unique:
            raise ValueError("user_ids contient des doublons.")

        if not self.video_index_.is_unique:
            raise ValueError("video_ids contient des doublons.")

        # --------------------------------------
        # A. Caracteristiques des videos
        # --------------------------------------

        self._build_item_features(items)

        # --------------------------------------
        # B. Mapping des identifiants originaux
        # --------------------------------------

        rows = self.user_index_.get_indexer(
            train["user_id"]
        )

        cols = self.video_index_.get_indexer(
            train["video_id"]
        )

        scores = train["score"].to_numpy(
            dtype=np.float32
        )

        if np.any(rows < 0) or np.any(cols < 0):
            raise ValueError(
                "Identifiants train absents des tableaux officiels."
            )

        if (
            not np.all(np.isfinite(scores))
            or np.any(scores < 0)
            or np.any(scores > 1)
        ):
            raise ValueError(
                "Les scores doivent etre finis et entre 0 et 1."
            )

        # --------------------------------------
        # C. Fallback pour le cold start
        # --------------------------------------

        item_sums = np.bincount(
            cols,
            weights=scores,
            minlength=n_items,
        )

        item_counts = np.bincount(
            cols,
            minlength=n_items,
        )

        global_mean = (
            float(scores.mean())
            if len(scores) > 0
            else 0.0
        )

        # Moyenne regularisee pour les videos
        # ayant peu d'interactions.
        smoothing = 5.0

        self.popularity_scores_ = (
            (item_sums + smoothing * global_mean)
            / (item_counts + smoothing)
        ).astype(np.float32)

        # --------------------------------------
        # D. Matrice utilisateurs-videos
        # --------------------------------------

        # Le fallback conserve les scores bruts du Train. Seul le profil
        # personnalise est filtre et pondere temporellement.
        profile_scores = scores.copy()
        if getattr(self, "positive_only", False):
            if "is_positive" not in train.columns:
                raise ValueError("is_positive requis pour positive_only.")
            labels = train["is_positive"]
            if labels.isna().any() or not labels.isin([True, False]).all():
                raise ValueError("is_positive doit contenir des labels booleens.")
            profile_scores[~labels.to_numpy(dtype=bool)] = 0.0

        half_life = getattr(self, "recency_half_life_days", None)
        if half_life is not None:
            if "timestamp" not in train.columns:
                raise ValueError("timestamp requis pour la recence.")
            timestamps = pd.to_datetime(train["timestamp"], utc=True)
            if timestamps.isna().any():
                raise ValueError("Dates Train invalides.")
            if len(timestamps):
                # Reference = fin du Train, jamais Validation/Test ni horloge.
                # Recentrage par utilisateur pour eviter les sous-flux numeriques.
                # Ce facteur commun s'annule lors de la normalisation L2.
                days = ((timestamps - timestamps.max()).dt.total_seconds()
                        / 86400.0).to_numpy(dtype=np.float64)
                active = profile_scores > 0
                anchors = np.full(n_users, -np.inf, dtype=np.float64)
                np.maximum.at(anchors, rows[active], days[active])
                age = anchors[rows[active]] - days[active]
                profile_scores[active] *= np.exp2(-age / half_life).astype(np.float32)

        interaction_matrix = sparse.csr_matrix(
            (
                profile_scores,
                (
                    rows.astype(np.int32),
                    cols.astype(np.int32),
                ),
            ),
            shape=(n_users, n_items),
            dtype=np.float32,
        )

        # Les interactions observees de score nul
        # n'apportent aucun poids au profil.
        interaction_matrix.eliminate_zeros()

        del rows, cols, scores, profile_scores

        # --------------------------------------
        # E. Construction des profils utilisateurs
        # --------------------------------------

        n_features = self.item_features_.shape[1]

        self.user_profiles_ = np.zeros(
            (n_users, n_features),
            dtype=np.float32,
        )

        # Traitement par lots pour limiter la RAM.
        for start in range(0, n_users, self.batch_size):

            end = min(
                start + self.batch_size,
                n_users,
            )

            batch_profiles = (
                interaction_matrix[start:end]
                @ self.item_features_
            ).toarray()

            batch_profiles = normalize(
                batch_profiles,
                norm="l2",
                axis=1,
                copy=False,
            )

            self.user_profiles_[start:end] = (
                batch_profiles
            )

        self.user_has_profile_ = np.any(
            self.user_profiles_ != 0,
            axis=1,
        )

        self.fitted_ = True

        return self

    # ==========================================
    # 4. PREDICTION DES SCORES
    # ==========================================

    def score(self, user_id, candidate_ids):

        if not self.fitted_:
            raise RuntimeError(
                "Le modele doit etre entraine avant score()."
            )

        candidate_ids = list(candidate_ids)

        result = np.zeros(
            len(candidate_ids),
            dtype=np.float32,
        )

        if not candidate_ids:
            return result

        candidate_indices = self.video_index_.get_indexer(
            candidate_ids
        )

        valid = candidate_indices >= 0

        if not np.any(valid):
            return result

        item_indices = candidate_indices[valid]

        user_idx = self.user_index_.get_indexer(
            [user_id]
        )[0]

        # --------------------------------------
        # A. Cold start utilisateur
        # --------------------------------------

        if (
            user_idx < 0
            or not self.user_has_profile_[user_idx]
        ):
            result[valid] = (
                self.popularity_scores_[item_indices]
            )

            return result

        # --------------------------------------
        # B. Similarite cosinus
        # --------------------------------------

        user_profile = self.user_profiles_[user_idx]

        similarities = np.asarray(
            self.item_features_[item_indices]
            @ user_profile
        ).ravel()

        # Fallback si les metadonnees sont absentes.
        missing_metadata = (
            ~self.metadata_available_[item_indices]
        )

        similarities[missing_metadata] = (
            self.popularity_scores_[
                item_indices[missing_metadata]
            ]
        )

        result[valid] = np.clip(
            similarities,
            0.0,
            1.0,
        )

        return result

    # ==========================================
    # 5. SAUVEGARDE
    # ==========================================

    def save(self, path):

        if not self.fitted_:
            raise RuntimeError(
                "Impossible de sauvegarder un modele non entraine."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            self,
            path,
            compress=3,
        )

    # ==========================================
    # 6. CHARGEMENT
    # ==========================================

    @classmethod
    def load(cls, path):

        model = joblib.load(path)

        if not isinstance(model, cls):
            raise TypeError(
                "Le fichier ne contient pas un ContentBasedModel."
            )

        return model
