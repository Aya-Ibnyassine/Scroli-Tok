# data/processed/

Dossier de sortie généré automatiquement par `python -m src.preprocessing`.
Ne pas versionner son contenu (voir `.gitignore`) : il est entièrement
reproductible à partir de `data/raw/`.

Fichiers générés :

| Fichier                          | Contenu                                                   |
|-----------------------------------|------------------------------------------------------------|
| `recipes_clean.parquet`           | Catalogue de recettes nettoyé                               |
| `interactions_clean.parquet`      | Interactions nettoyées + ratings==0 imputés (NLP)           |
| `train_interactions.parquet`      | Split d'entraînement (leave-last-out par utilisateur)       |
| `test_interactions.parquet`       | Split de test                                               |
| `user_id_map.joblib`              | Mapping id utilisateur réel -> index dense                  |
| `recipe_id_map.joblib`            | Mapping id recette réel -> index dense                      |
| `popularity_scores.joblib`        | Score de popularité bayésienne par recette (train set only) |
