\# SCROLITOK — Contrat technique commun



\## 1. Configuration générale



\- Projet : ScroliTok

\- Repository : Scroli-Tok

\- Branche unique : main

\- Python : 3.11

\- Random seed : 42

\- Dataset : KuaiRec Big Matrix exclusivement

\- Backend : FastAPI

\- Database : SQLite + SQLAlchemy

\- Frontend : HTML, CSS, JavaScript

\- Dashboard : Chart.js



\## 2. Données sources



data/raw/big\_matrix.csv

data/raw/item\_categories.csv

data/raw/kuairec\_caption\_category.csv



Exploiter toutes les interactions valides de Big Matrix.

Ne pas utiliser Small Matrix.

Ne pas inventer de colonnes ou d'interactions.



\## 3. Données préparées



data/processed/train.parquet

data/processed/validation.parquet

data/processed/test.parquet

data/processed/items.parquet

data/processed/dataset\_stats.json



Colonnes communes des interactions :



\- user\_id : int64

\- video\_id : int64

\- timestamp : datetime UTC

\- play\_duration : float32, millisecondes

\- video\_duration : float32, millisecondes

\- watch\_ratio : float32

\- score : float32, entre 0 et 1

\- is\_positive : bool



Colonnes communes de items.parquet :



\- video\_id

\- categories : liste de chaînes

\- description : chaîne de caractères



La transformation du score et le seuil de pertinence

seront définis après l'EDA, à partir du train uniquement.



Ne pas supprimer automatiquement les watch\_ratio > 1.



\## 4. Matrices



data/matrices/train\_matrix.npz

data/matrices/train\_observed.npz

data/matrices/user\_ids.npy

data/matrices/video\_ids.npy



Format : scipy.sparse.csr\_matrix



Lignes : utilisateurs

Colonnes : vidéos

Valeurs : scores d'intérêt



Les fichiers user\_ids.npy et video\_ids.npy définissent

l'ordre exact des lignes et des colonnes.



train\_observed.npz indique les interactions observées,

y compris celles dont le score est nul.



Une interaction inconnue n'est pas une note négative.



\## 5. Modèles de recommandation



src/models/baseline.py

src/models/user\_knn.py

src/models/item\_knn.py

src/models/matrix\_factorization.py

src/models/content\_based.py

src/models/hybrid.py



Classes communes :



\- PopularityModel

\- UserKNNModel

\- ItemKNNModel

\- MatrixFactorizationModel

\- ContentBasedModel

\- HybridModel



Interface obligatoire :



&#x20;   model.fit(train, items, user\_ids, video\_ids)

&#x20;   model.score(user\_id, candidate\_ids)

&#x20;   model.save(path)

&#x20;   ModelClass.load(path)



train et items sont des DataFrames Pandas.



user\_ids et video\_ids sont des tableaux NumPy

contenant les identifiants originaux.



score() retourne un tableau NumPy de scores finis,

dans le même ordre que candidate\_ids.

Un score élevé indique une préférence plus forte.



HybridModel reçoit ses modèles déjà entraînés

et ses pondérations dans son constructeur.



Normaliser les scores avant leur combinaison.

Prévoir un fallback pour les utilisateurs inconnus.



\## 6. Sauvegarde des modèles



artifacts/models/baseline.joblib

artifacts/models/user\_knn.joblib

artifacts/models/item\_knn.joblib

artifacts/models/matrix\_factorization.joblib

artifacts/models/content\_based.joblib

artifacts/models/hybrid.joblib



Chaque modèle doit pouvoir être sauvegardé et rechargé

avec son interface save/load.



\## 7. Évaluation



Découpage chronologique Train / Validation / Test.



\- Train : entraînement.

\- Validation : choix des hyperparamètres.

\- Test : évaluation finale.



Utiliser le même protocole et les mêmes candidats

pour tous les modèles.



Métriques :



\- Precision@5, @10, @20

\- Recall@5, @10, @20, @50

\- NDCG@10, @20

\- F1@K

\- Coverage

\- RMSE et MAE si scores comparables aux cibles

\- Training time

\- Inference time



Ne pas utiliser le test pour optimiser les modèles.

Ne pas inventer de résultats.



Les interactions inconnues ne doivent pas être présentées

comme des exemples négatifs certains.



Sorties communes :



results/metrics/model\_comparison.csv

results/metrics/model\_comparison.json

results/figures/



Chaque modèle doit disposer d'une ligne de résultats.

Les métriques indisponibles sont représentées par null

dans le fichier JSON.



\## 8. Catalogue de démonstration



Fichier : data/demo/videos.csv



Colonnes :



\- video\_id

\- title

\- description

\- category

\- tags

\- duration

\- video\_path

\- thumbnail\_path

\- source\_url

\- license



Identifiants : demo\_001, demo\_002, etc.

duration : durée en secondes.

tags : chaînes séparées par "|".



Vidéos :

frontend/assets/videos/



Miniatures :

frontend/assets/thumbnails/



Les vidéos externes sont indépendantes de KuaiRec.



Ne jamais associer arbitrairement leurs identifiants

aux vidéos historiques de KuaiRec.



\## 9. Moteur de recommandation dynamique



Fichier : app/recommender.py



Interface commune :



&#x20;   recommend\_feed(

&#x20;       user\_id,

&#x20;       catalogue,

&#x20;       interactions,

&#x20;       interests,

&#x20;       limit=20

&#x20;   )



catalogue : liste de dictionnaires contenant

les métadonnées des vidéos de démonstration.



interactions : liste de dictionnaires contenant

les événements réels enregistrés par le backend.



interests : liste des catégories préférées.



Retour : liste de dictionnaires contenant :



\- video\_id

\- score

\- reason



Exploiter les interactions récentes, le visionnage,

les likes, les favoris et les vidéos ignorées.



Prévoir la diversité, le cold start et la réduction

des répétitions.



Ne pas réentraîner tous les modèles après chaque événement.



\## 10. API REST



POST /api/auth/register

POST /api/auth/login



GET /api/videos/feed

GET /api/videos/categories

GET /api/videos/explore



POST /api/interactions



GET /api/users/me

GET /api/users/me/favorites

GET /api/users/me/history

PUT /api/users/me/interests



GET /api/dashboard/metrics



Les routes privées utilisent un token Bearer.



Format commun d'une interaction :



\- event\_id : UUID unique

\- video\_id : chaîne

\- event\_type : chaîne

\- watch\_time : secondes

\- video\_duration : secondes

\- timestamp : date ISO 8601



Types d'événements :



\- view

\- skip

\- like

\- unlike

\- favorite

\- unfavorite

\- replay



Le backend identifie l'utilisateur depuis son token.



Le watch\_ratio est calculé par le backend.



Les schémas JSON détaillés doivent être validés

entre les responsables du frontend et du backend.



\## 11. Collaboration GitHub



Avant de commencer :



&#x20;   git pull --rebase origin main



Après chaque contribution :



&#x20;   git add chemin\_du\_fichier

&#x20;   git commit -m "description de la contribution"

&#x20;   git pull --rebase origin main

&#x20;   git push origin main



Ne pas modifier les fichiers des autres membres

sans coordination préalable.



Ne jamais utiliser git push --force.



Ne pas envoyer sur GitHub :



\- Datasets volumineux

\- Matrices générées

\- Modèles entraînés

\- Vidéos MP4

\- Bases SQLite

\- Secrets et mots de passe

\- Environnements Python



Les fichiers volumineux seront reconstruits localement

ou partagés séparément entre les membres.



\## 12. Contraintes scientifiques



\- Aucun data leakage.

\- Aucune interaction historique artificielle.

\- Aucune métrique fictive.

\- Aucun échantillonnage arbitraire de Big Matrix.

\- Séparer les performances hors ligne sur KuaiRec

&#x20; des performances du catalogue de démonstration.



\## 13. Contraintes de développement



\- Respecter l'arborescence GitHub commune.

\- Optimiser la RAM et le temps d'exécution.

\- Fonctionnement sur CPU.

\- Pas de Docker.

\- Pas de MLflow.

\- Pas de DVC.

\- Pas de Kubernetes.

\- Pas de versioning complexe.



