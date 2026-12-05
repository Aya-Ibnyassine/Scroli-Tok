# ScroliTok

**Système hybride de recommandation personnalisée de vidéos courtes**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-Frontend-F7DF1E?logo=javascript&logoColor=black)

## Présentation

ScroliTok est une application web de recommandation de vidéos courtes inspirée des plateformes de contenus verticaux. Elle associe apprentissage automatique, filtrage collaboratif, analyse du contenu et signaux d'engagement pour personnaliser le flux de chaque utilisateur.

Le projet distingue deux environnements : une expérimentation **Offline** sur plus de 12,5 millions d'interactions KuaiRec et un moteur **Online** alimenté par les interactions réelles de l'application.

## Fonctionnalités

- Feed vertical personnalisé avec lecture automatique et suivi du temps de visionnage.
- Inscription, connexion sécurisée par JWT et sélection des centres d'intérêt pour le cold start.
- Catalogue de démonstration de 62 vidéos couvrant 31 catégories.
- Likes, favoris, historique, exploration par catégorie et profil utilisateur.
- Collecte des événements `view`, `skip`, `replay`, `like`, `unlike`, `favorite`, `unfavorite`.
- Recommandations dynamiques accompagnées d'explications.
- Pipeline collaboratif Online avec réentraînement périodique et publication atomique des modèles.
- Dashboard séparant l'activité personnelle, les statistiques Online et l'évaluation Offline (selon les résultats intégrés).

## Architecture

```mermaid
flowchart TD
    A[KuaiRec Big Matrix] --> B[EDA et preprocessing]
    B --> C[Split chronologique 80 / 10 / 10]
    C --> D[Matrices User-Item creuses]
    D --> E[Entrainement et optimisation]
    E --> F[Evaluation Validation et Test]
    F --> G[recommendation_config.json]
    H[Frontend web] --> I[API FastAPI]
    I --> J[(SQLite)]
    J --> K[Pipeline collaboratif Online]
    G --> K
    K --> L[OnlinePredictor]
    J --> M[Moteur de recommandation dynamique]
    L --> M
    M --> I
    I --> H
```

Les hyperparamètres Offline sont exportés dans `artifacts/config/recommendation_config.json`. Les identifiants, matrices, historiques et facteurs latents KuaiRec ne sont pas transférés dans l'application. Les modèles collaboratifs Online sont réentraînés sur les interactions réelles, avec des paramètres à revalider sur ce nouveau domaine.

## Données et méthodologie

**Dataset :** [KuaiRec Big Matrix](https://kuairec.com/).

| Indicateur | Valeur |
|---|---:|
| Interactions | 12 530 806 |
| Utilisateurs | 7 176 |
| Vidéos | 10 728 |
| Tags | 31 |
| Sparsité globale | 86,62 % |
| Interactions Train | 10 024 645 |
| Interactions Validation | 1 253 079 |
| Interactions Test | 1 253 082 |

Le pipeline prépare les interactions et métadonnées au format Parquet, normalise le feedback implicite, effectue un découpage chronologique et construit une matrice CSR accompagnée d'un masque d'observation.

Le score d'engagement est calculé à partir du ratio de visionnage `r` :

$$s = \frac{r}{1+r}$$

Le seuil de pertinence (Q3 du Train) est fixé à `0.5421081185340881` et appliqué sans modification à Validation et Test.

## Algorithmes de recommandation

| Modèle | Approche | Configuration retenue |
|---|---|---|
| Baseline | Score moyen historique | Non personnalisé |
| Recent Popularity | Fréquence des interactions récentes | Fenêtre de 24 h |
| User-KNN | Similarité entre utilisateurs | 50 voisins |
| Item-KNN | Similarité collaborative entre vidéos | 10 voisins |
| ALS | Factorisation matricielle régularisée | 32 facteurs, 10 itérations, reg=1 |
| Content-Based | Multi-Hot, TF-IDF caractères, cosinus | Profil pondéré par engagement et récence |
| Hybrid | Fusion des scores normalisés | 5 sous-modèles |

Les modèles collaboratifs optimisés exploitent une demi-vie temporelle d'un jour. Les KNN intègrent également le lissage des scores de référence et la régularisation des voisins.

### Fusion hybride

| Composante | Poids optimal sur Validation |
|---|---:|
| Recent Popularity | 50 % |
| Content-Based | 25 % |
| User-KNN | 8,33 % |
| Item-KNN | 8,33 % |
| ALS | 8,33 % |

## Résultats expérimentaux

Les modèles sont comparés sur un protocole commun : catalogue de 9 072 vidéos du Train, exclusion des vidéos déjà observées, classement Top-K et pertinence binaire issue des interactions futures. L'évaluation porte sur 6 715 utilisateurs en Validation et 6 805 en Test.

| Modèle | NDCG@10 Validation | NDCG@10 Test | Precision@10 Test | Recall@10 Test |
|---|---:|---:|---:|---:|
| Hybrid | **0,133955** | 0,018554 | 1,83 % | 0,66 % |
| Recent Popularity | 0,110685 | 0,017262 | 1,63 % | 0,60 % |
| ALS | 0,067534 | 0,030931 | 3,42 % | 1,59 % |
| User-KNN | 0,037396 | **0,031029** | **3,63 %** | **1,84 %** |
| Item-KNN | 0,025187 | 0,016892 | 2,04 % | 0,95 % |
| Content-Based | 0,003979 | 0,001351 | 0,14 % | 0,08 % |
| Baseline | 0,000000 | 0,000000 | 0,00 % | 0,00 % |

Hybrid améliore le NDCG@10 de Recent Popularity de **21,02 % sur Validation**. User-KNN obtient le meilleur NDCG@10 sur Test. L'écart entre les deux ensembles souligne les limites de généralisation temporelle, sans démontrer une cause unique. La sélection est conservée sur Validation, sans réoptimisation sur Test.

Les métriques incluent Precision, Recall, F1, NDCG et Coverage pour K = 5, 10, 20 et 50, ainsi que MAE/RMSE lorsque disponibles et les temps de calcul.

![Comparaison Validation](results/figures/validation_top10_comparison.png)

![Comparaison Test](results/figures/test_top10_comparison.png)

Consulter les [résultats détaillés](results/metrics/) et la [configuration finale](artifacts/config/recommendation_config.json).

## Stack technique

| Couche | Technologies |
|---|---|
| Data Science | Python, Pandas, NumPy, SciPy, scikit-learn, Parquet, Joblib |
| Backend | FastAPI, Pydantic, SQLAlchemy, JWT |
| Base de données | SQLite |
| Frontend | HTML5, CSS3, JavaScript, Chart.js |
| Automatisation Online | APScheduler, FileLock |
| Validation | pytest |
| Collaboration | Git, GitHub |

## Installation et lancement

Prérequis : Git et Python 3.11. Exemple sous Windows PowerShell :

```powershell
git clone https://github.com/abderrahmane8006/Scroli-Tok.git
cd Scroli-Tok
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Configurer `.env` avant le démarrage, notamment une clé secrète JWT propre à l'installation. Ne jamais publier ce fichier.

Initialiser le catalogue puis démarrer le serveur :

```powershell
python -m scripts.seed_database
python -m uvicorn app.main:app --reload
```

Application : `http://127.0.0.1:8000/` — Documentation API : `http://127.0.0.1:8000/docs`.

Si les médias ne sont pas présents, consulter `scripts/download_videos.py` et les sources/licences du catalogue `data/demo/videos.csv` avant de les récupérer.

## Reproduction des expériences Offline

Télécharger les fichiers `big_matrix.csv`, `item_categories.csv` et `kuairec_caption_category.csv` depuis KuaiRec et les placer dans `data/raw/`.

Les scripts `src/eda.py`, `src/preprocessing.py`, `src/split_data.py` et `src/build_matrix.py` préparent les données. Les fichiers d'optimisation et de configuration déjà disponibles permettent de réutiliser les hyperparamètres retenus.

```powershell
python -m src.eda
python -m src.preprocessing
python -m src.split_data
python -m src.build_matrix
python -m src.train --model all
python -m src.evaluation --model all --split validation
python -m src.evaluation --model all --split test
python -m src.compare_models --split validation
python -m src.compare_models --split test
python -m src.plot_results --split validation
python -m src.plot_results --split test
python -m src.export_config
```

Cette procédure est destinée à la reproduction des expériences, pas au lancement courant de l'application. Les optimisations `src/optimize.py` et `src/optimize_content_hybrid.py` peuvent être coûteuses ; elles ne sont pas nécessaires pour réutiliser les paramètres déjà publiés. Le Test ne doit pas servir à choisir les hyperparamètres.

## Structure du dépôt

```text
Scroli-Tok/
├── app/                     # API, sécurité, moteur dynamique
├── frontend/                # Interfaces web et dashboard
├── src/                     # Pipeline Data Science et Online
│   └── models/              # Algorithmes de recommandation
├── data/                    # Données brutes, préparées et catalogue
├── artifacts/
│   ├── config/              # Configuration finale Offline → Online
│   └── models/              # Modèles générés localement
├── results/
│   ├── metrics/             # Métriques et comparaisons
│   └── figures/             # Visualisations expérimentales
├── scripts/                 # Initialisation et gestion des médias
├── tests/                   # Tests automatisés
├── docs/                    # Documentation technique et contributions
└── requirements.txt
```

Tests automatisés :

```powershell
python -m pytest tests/ -q
```

## Équipe et contributions

| Contributeur | Responsabilités principales |
|---|---|
| Douae Chaibi | Pipeline Data Science Offline, EDA, preprocessing, matrices, Baseline, Recent Popularity, optimisation collaborative, évaluation et export |
| Farah El Khadiri | User-KNN, Item-KNN, ALS et interfaces collaboratives |
| Abdelhadi Amiri | Content-Based, Hybrid, optimisation des pondérations et moteur dynamique |
| Abderrahmane Bahtaoui | Backend, sécurité, SQLite, pipeline Online et intégration |
| Aya Ibnyassine | Frontend, catalogue, médias et dashboard |

Voir [les contributions détaillées](docs/contributions.md) et le [contrat technique](docs/CONTRACT.md).

## Limites et perspectives

- Généralisation temporelle et sensibilité aux changements de popularité.
- Sparsité des interactions et cold start.
- Évaluation des hyperparamètres à poursuivre sur les comportements réels Online.
- Amélioration de la diversité des recommandations et suivi de leur qualité dans le temps.

Les résultats Offline sont finalisés. La qualité des recommandations Online doit être validée indépendamment. Les données brutes et modèles volumineux sont générés ou récupérés localement ; ils ne sont pas distribués avec le dépôt.

**Dépôt d'origine :** [abderrahmane8006/Scroli-Tok](https://github.com/abderrahmane8006/Scroli-Tok). Les données et médias restent soumis à leurs licences et conditions d'utilisation respectives.
