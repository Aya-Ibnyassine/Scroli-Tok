import joblib
import numpy as np
import pandas as pd


class PopularityModel:

    def __init__(self):

        self.video_scores = {}
        self.global_mean = 0.0

    def fit(self, train, items, user_ids, video_ids):

        # Agregation des visionnages repetes
        aggregated = (
            train.groupby(
                ["user_id", "video_id"],
                as_index=False
            )["score"].mean()
        )

        # Score moyen global
        self.global_mean = float(
            aggregated["score"].mean()
        )

        # Score moyen de chaque video
        self.video_scores = (
            aggregated.groupby("video_id")["score"]
            .mean()
            .to_dict()
        )

        return self

    def score(self, user_id, candidate_ids):

        return np.array(
            [
                self.video_scores.get(
                    video_id,
                    self.global_mean
                )
                for video_id in candidate_ids
            ],
            dtype=np.float32
        )

    def save(self, path):

        joblib.dump(self, path)

    @classmethod
    def load(cls, path):

        return joblib.load(path)


# Entrainement du modele
def main():

    from src.config import (
        TRAIN_PATH,
        ITEMS_PATH,
        USER_IDS_PATH,
        VIDEO_IDS_PATH,
        BASELINE_MODEL_PATH,
        create_directories,
    )

    create_directories()

    print("Chargement des donnees...")

    train = pd.read_parquet(
        TRAIN_PATH,
        columns=["user_id", "video_id", "score"]
    )

    items = pd.read_parquet(ITEMS_PATH)

    user_ids = np.load(USER_IDS_PATH)
    video_ids = np.load(VIDEO_IDS_PATH)

    print("Entrainement de la Baseline...")

    model = PopularityModel()

    model.fit(
        train,
        items,
        user_ids,
        video_ids
    )

    model.save(BASELINE_MODEL_PATH)

    print("BASELINE ENTRAINEE AVEC SUCCES")
    print("Videos connues :", len(model.video_scores))
    print("Score moyen global :", model.global_mean)
    print("Modele sauvegarde :", BASELINE_MODEL_PATH)


if __name__ == "__main__":
    main()
