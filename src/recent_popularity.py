
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class RecentPopularityModel:

    def __init__(self, window_days=1):

        if window_days <= 0:
            raise ValueError("La fenetre doit etre positive")

        self.window_days = window_days
        self.counts = None
        self.recent_interactions = 0
        self.reference_timestamp = None

    # ==========================================
    # 1. ENTRAINEMENT
    # ==========================================

    def fit(
        self,
        train,
        items=None,
        user_ids=None,
        video_ids=None,
    ):

        required = {"video_id", "timestamp"}

        if not required.issubset(train.columns):
            raise ValueError("Colonnes manquantes")

        timestamps = pd.to_datetime(
            train["timestamp"], utc=True
        )

        if train.empty or timestamps.isna().any():
            raise ValueError("Interactions ou dates invalides")

        end = timestamps.max()

        recent = train.loc[
            timestamps >= end - pd.Timedelta(
                days=self.window_days
            )
        ]

        self.counts = recent["video_id"].value_counts()

        self.recent_interactions = len(recent)

        self.reference_timestamp = end

        return self

    # ==========================================
    # 2. PREDICTION DES SCORES
    # ==========================================

    def score(self, user_id, candidate_ids):

        if self.counts is None:
            raise RuntimeError("Modele non entraine")

        return self.counts.reindex(
            candidate_ids,
            fill_value=0,
        ).to_numpy(dtype=np.float64)

    # ==========================================
    # 3. SAUVEGARDE
    # ==========================================

    def save(self, path):

        if self.counts is None:
            raise RuntimeError("Modele non entraine")

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(self, path, compress=3)

    # ==========================================
    # 4. CHARGEMENT
    # ==========================================

    @classmethod
    def load(cls, path):

        model = joblib.load(path)

        if not isinstance(model, cls):
            raise TypeError("Modele incompatible")

        return model
