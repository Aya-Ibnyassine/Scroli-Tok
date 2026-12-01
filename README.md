<div align="center">

# 🍲 CHNO NTIYB ?
### *« Qu'est-ce qu'on mange ? »* — Système hybride de recommandation de recettes culinaires

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b?logo=streamlit)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Food.com%20(Kaggle)-20BEFF?logo=kaggle)](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)

**[🇫🇷 Français](#-présentation)** • **[🇬🇧 English](#-overview)**

</div>

---

> **CHNO NTIYB ?** vient du darija marocain (ما نطيب ؟) et signifie littéralement
> *"qu'est-ce que je cuisine ?"*. Le nom résume l'objectif exact du projet : partir
> de ce qu'il y a réellement dans votre frigo pour vous proposer la meilleure recette
> possible, en tenant compte de votre temps disponible et de votre historique de goûts.

---

# 🇫🇷 Présentation

## 📌 Objectif

L'utilisateur saisit :
- les **ingrédients** qu'il possède (en français **ou** en anglais),
- le **temps de préparation maximum** disponible,
- ses **préférences** (régime alimentaire, envie du moment, filtre Halal...).

Le système recommande les recettes les plus pertinentes en combinant **trois signaux** :

| # | Composant | Rôle |
|---|-----------|------|
| 1 | **Content-Based Filtering** | TF-IDF / embeddings sémantiques + score de couverture asymétrique des ingrédients (en excluant les basiques : sel, eau, poivre, huile...) |
| 2 | **Collaborative Filtering** | Factorisation matricielle (SVD / NMF) pour personnaliser selon l'historique de notes |
| 3 | **Moteur Hybride** | Fusion pondérée des deux signaux + popularité bayésienne, avec **bascule automatique en cold start** pour les nouveaux utilisateurs |

## 🏗️ Architecture

```text
┌─────────────────────────────────────────────────────────────────────┐
│                         UTILISATEUR (app.py)                        │
│      ingrédients (FR/EN) · temps max · préférences · halal           │
└───────────────────────────────┬───────────────────────────────────┘
                                 ▼
                    ┌────────────────────────┐
                    │  hybrid_recommender.py │
                    │  (contraintes dures +  │
                    │   fusion pondérée)     │
                    └───────┬────────┬───────┘
              ┌─────────────┘        └─────────────┐
              ▼                                     ▼
 ┌───────────────────────────┐        ┌────────────────────────────┐
 │   content_based.py         │        │   collaborative.py         │
 │   TF-IDF / embeddings      │        │   SVD / NMF                │
 │   + couverture ingrédients │        │   (scipy / scikit-learn)   │
 └──────────────┬─────────────┘        └──────────────┬─────────────┘
                │                                      │
                └───────────────┬──────────────────────┘
                                 ▼
                    ┌────────────────────────┐
                    │   preprocessing.py     │
                    │  nettoyage · imputation │
                    │  NLP · K-core · split   │
                    └────────────────────────┘
                                 ▲
                                 │
                 RAW_recipes.csv · RAW_interactions.csv
                        (Kaggle Food.com)
```

**Gestion du Cold Start** : si l'utilisateur a moins de `COLD_START_MIN_INTERACTIONS`
interactions connues (nouvel utilisateur ou utilisateur rarement actif), le moteur
hybride bascule automatiquement sur une pondération **100% ingrédients + popularité
bayésienne** (poids collaboratif = 0), garantissant des recommandations pertinentes
dès la première visite.

## 📂 Structure du dépôt

```text
chno-ntiyb-recsys/
├── data/
│   ├── raw/                     # RAW_recipes.csv et RAW_interactions.csv (à télécharger, voir ci-dessous)
│   └── processed/                # Données nettoyées générées (.parquet / .joblib)
├── src/
│   ├── __init__.py
│   ├── config.py                # Hyperparamètres, chemins, blacklist Halal, dictionnaire FR->EN
│   ├── preprocessing.py         # Nettoyage, imputation NLP des rating==0, K-core, split train/test
│   ├── content_based.py         # TF-IDF/embeddings + score de couverture d'ingrédients
│   ├── collaborative.py         # SVD / NMF (100% compatible Windows, pas de compilation C++)
│   ├── hybrid_recommender.py    # Fusion hybride + contraintes dures + cold start
│   └── evaluate.py              # RMSE, MAE, Binary Accuracy, Precision/Recall/NDCG@K, 1-vs-99, simulation Frigo
├── models/                      # Modèles entraînés (.joblib), générés par le pipeline
├── notebooks/
│   └── 01_eda_and_experiments.ipynb  # EDA + comparaison SVD vs NMF
├── app.py                       # Application Streamlit interactive
├── requirements.txt
├── .gitignore
└── README.md
```

## 📥 Dataset

Ce projet utilise **[Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)**
(180K+ recettes, 700K+ interactions). Les instructions détaillées de
téléchargement sont dans [`data/raw/README.md`](data/raw/README.md) :

```bash
pip install kaggle --break-system-packages
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/raw --unzip
```

## 🚀 Installation

```bash
git clone https://github.com/<votre-utilisateur>/chno-ntiyb-recsys.git
cd chno-ntiyb-recsys

python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

pip install -r requirements.txt
```

> ✅ **Compatibilité Windows garantie** : aucune dépendance de ce projet (notamment
> le module `collaborative.py`) ne nécessite de compilateur C/C++. Nous avons
> volontairement évité `scikit-surprise`, qui requiert les *Visual C++ Build Tools*
> et casse fréquemment l'installation sous Windows, au profit de
> `scipy.sparse.linalg.svds` et `sklearn.decomposition.NMF` (wheels précompilées).

## ▶️ Utilisation

### 1. Pipeline d'entraînement complet

```bash
python -m src.preprocessing       # nettoyage, imputation NLP, K-core, split train/test
python -m src.content_based       # entraînement du modèle content-based (TF-IDF)
python -m src.collaborative       # entraînement du modèle collaboratif (SVD)
python -m src.evaluate            # rapport d'évaluation complet (RMSE, NDCG@K, simulation Frigo...)
```

### 2. Lancer l'application web

```bash
streamlit run app.py
```

Puis ouvrez <http://localhost:8501> dans votre navigateur.

### 3. Notebook d'exploration

```bash
jupyter notebook notebooks/01_eda_and_experiments.ipynb
```

## 🧠 Méthodologie

### Preprocessing (`src/preprocessing.py`)

- **Imputation NLP des `rating == 0`** : sur Food.com, une note à 0 signifie très
  majoritairement *"avis textuel laissé sans étoile"*, pas *"recette détestée"*.
  On réestime donc la note via l'analyse de sentiment VADER du texte de la review
  plutôt que de supprimer ou fausser le signal avec un vrai 0/5.
- **Filtrage K-core itératif** : utilisateurs et recettes avec moins de `K`
  interactions sont retirés, itérativement jusqu'à convergence, pour densifier
  la matrice utilisateur-item et stabiliser la factorisation matricielle.
- **Split train/test "leave-last-out"** : pour chaque utilisateur actif, les
  interactions les plus récentes sont réservées au test set (simulation réaliste
  de prédiction du futur), évitant toute fuite temporelle.

### Content-Based Filtering (`src/content_based.py`)

Score de couverture **asymétrique** (et non une similarité de Jaccard symétrique) :

```
coverage(recette) = |ingrédients_requis ∩ ingrédients_possédés| / |ingrédients_requis|
```

où `ingrédients_requis` exclut les ingrédients "basiques" (`config.BASIC_INGREDIENTS` :
sel, eau, poivre, huile...). L'asymétrie est volontaire : posséder des ingrédients
en plus de ceux de la recette n'améliore ni ne pénalise le score, seul compte
*"puis-je faire cette recette avec ce que j'ai"*. Ce score est combiné à une
similarité sémantique (TF-IDF par défaut, embeddings `sentence-transformers` en
option) sur les préférences textuelles libres de l'utilisateur.

### Collaborative Filtering (`src/collaborative.py`)

Factorisation matricielle via `scipy.sparse.linalg.svds` (SVD) ou
`sklearn.decomposition.NMF`, sur la matrice creuse utilisateur-item des notes du
train set. Prédit une note pour toute paire (utilisateur, recette) connue, et
retourne `None` explicitement en cas de cold start (à charge du moteur hybride
de gérer le repli).

### Moteur Hybride (`src/hybrid_recommender.py`)

```
score_hybride = w_content × score_content + w_collab × score_collaboratif + w_pop × score_popularité_bayésienne
```

| Mode | w_content | w_collab | w_pop |
|------|-----------|----------|-------|
| Utilisateur "chaud" (≥ `COLD_START_MIN_INTERACTIONS` interactions) | 0.45 | 0.40 | 0.15 |
| **Cold start** (nouvel utilisateur / peu actif) | **0.75** | **0.0** | **0.25** |

**Contraintes dures** (appliquées avant toute pondération — une recette qui les
viole n'apparaît jamais dans les résultats) : temps de préparation ≤ temps max,
ingrédients manquants ≤ seuil de tolérance, filtre Halal (optionnel), tags de
régime alimentaire requis (optionnel).

### Évaluation (`src/evaluate.py`)

- **Prédiction de note** : RMSE, MAE, Binary Accuracy (seuil ≥ 4 = "aimé").
- **Protocole 1-vs-99** (standard académique, He et al.) : pour chaque interaction
  de test, classement contre 99 négatifs aléatoires → Precision/Recall/NDCG/HitRate@K.
- **Simulation Frigo** (protocole métier propre au projet) : simule un utilisateur
  cold start possédant 60%-90% des ingrédients d'une recette cible, et mesure si
  le système la retrouve bien dans son top-K.

## ⚙️ Configuration

Tous les hyperparamètres sont centralisés dans `src/config.py` : nombre de facteurs
latents, poids de fusion hybride, seuil de cold start, taille du K-core, dictionnaire
de traduction FR→EN (50+ ingrédients), blacklist Halal, etc. Aucune valeur n'est
codée en dur ailleurs dans le projet.

## 🗺️ Pistes d'amélioration

- Ajout d'un modèle de ranking appris (Learning-to-Rank) en substitut de la fusion
  pondérée linéaire actuelle.
- Prise en charge d'embeddings d'images de recettes pour un signal visuel.
- Extension du dictionnaire FR→EN via un service de traduction automatique.
- Détection automatique du régime alimentaire (végétarien, sans gluten...) par NLP
  sur la liste d'ingrédients plutôt que par les seuls tags déclarés.

## 🤝 Contribuer

Les contributions sont bienvenues : *forkez* le dépôt, créez une branche
(`git checkout -b feature/ma-fonctionnalite`), committez vos changements, puis
ouvrez une *Pull Request*.

## 📜 Licence

Distribué sous licence **MIT** — voir le fichier [`LICENSE`](LICENSE).

## 🙏 Remerciements

- Dataset : Majumder, B. P., Li, S., Ni, J., & McAuley, J. (2019).
  *Generating Personalized Recipes from Historical User Preferences*. EMNLP-IJCNLP.
  — [Food.com Recipes and Interactions sur Kaggle](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)

---
---

# 🇬🇧 Overview

## 📌 Goal

The user provides:
- the **ingredients** they have on hand (in **French or English**),
- the **maximum available preparation time**,
- their **preferences** (dietary restrictions, mood, Halal filter...).

The system recommends the most relevant recipes by combining **three signals**:

| # | Component | Role |
|---|-----------|------|
| 1 | **Content-Based Filtering** | TF-IDF / semantic embeddings + asymmetric ingredient coverage score (excluding staples: salt, water, pepper, oil...) |
| 2 | **Collaborative Filtering** | Matrix factorization (SVD / NMF) to personalize based on rating history |
| 3 | **Hybrid Engine** | Weighted fusion of both signals + Bayesian popularity, with **automatic cold-start switching** for new users |

## 🏗️ Architecture

See the diagram in the [French section](#️-architecture) above — it is language-agnostic.

## 📂 Repository structure

See the [French section](#-structure-du-dépôt) above for the full file tree (identical regardless of language).

## 📥 Dataset

This project uses **[Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)**
(180K+ recipes, 700K+ interactions). See [`data/raw/README.md`](data/raw/README.md)
for download instructions:

```bash
pip install kaggle --break-system-packages
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/raw --unzip
```

## 🚀 Installation

```bash
git clone https://github.com/<your-username>/chno-ntiyb-recsys.git
cd chno-ntiyb-recsys

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> ✅ **Windows-friendly by design**: no dependency in this project (in particular
> `collaborative.py`) requires a C/C++ compiler. We deliberately avoided
> `scikit-surprise`, which requires the *Visual C++ Build Tools* and frequently
> breaks installation on Windows, in favor of `scipy.sparse.linalg.svds` and
> `sklearn.decomposition.NMF` (pre-built wheels on every platform).

## ▶️ Usage

### 1. Full training pipeline

```bash
python -m src.preprocessing       # cleaning, NLP imputation, K-core, train/test split
python -m src.content_based       # train the content-based model (TF-IDF)
python -m src.collaborative       # train the collaborative model (SVD)
python -m src.evaluate            # full evaluation report (RMSE, NDCG@K, Fridge simulation...)
```

### 2. Run the web app

```bash
streamlit run app.py
```

Then open <http://localhost:8501> in your browser.

### 3. Exploration notebook

```bash
jupyter notebook notebooks/01_eda_and_experiments.ipynb
```

## 🧠 Methodology

### Preprocessing

- **NLP imputation of `rating == 0`**: on Food.com, a 0 rating overwhelmingly means
  *"a text review was left without star rating"*, not *"the recipe was disliked"*.
  We re-estimate the rating via VADER sentiment analysis of the review text instead
  of dropping rows or biasing the signal with a literal 0/5.
- **Iterative K-core filtering**: users and recipes with fewer than `K` interactions
  are removed, iteratively until convergence, to densify the user-item matrix and
  stabilize matrix factorization.
- **"Leave-last-out" train/test split**: for each active user, the most recent
  interactions are held out for the test set (a realistic future-prediction
  scenario), avoiding temporal leakage.

### Content-Based Filtering

**Asymmetric** coverage score (not a symmetric Jaccard similarity):

```
coverage(recipe) = |required_ingredients ∩ owned_ingredients| / |required_ingredients|
```

where `required_ingredients` excludes "staple" items (`config.BASIC_INGREDIENTS`).
The asymmetry is deliberate: owning extra ingredients beyond the recipe's needs
neither helps nor hurts the score — only *"can I make this with what I have"*
matters. This is combined with a semantic similarity score (TF-IDF by default,
optional `sentence-transformers` embeddings) against the user's free-text
preferences.

### Collaborative Filtering

Matrix factorization via `scipy.sparse.linalg.svds` (SVD) or
`sklearn.decomposition.NMF` on the sparse user-item rating matrix from the train
set. Predicts a rating for any known (user, recipe) pair, and explicitly returns
`None` on cold start (the hybrid engine decides the fallback strategy).

### Hybrid Engine

```
hybrid_score = w_content × content_score + w_collab × collaborative_score + w_pop × bayesian_popularity_score
```

| Mode | w_content | w_collab | w_pop |
|------|-----------|----------|-------|
| "Warm" user (≥ `COLD_START_MIN_INTERACTIONS` interactions) | 0.45 | 0.40 | 0.15 |
| **Cold start** (new / rarely-active user) | **0.75** | **0.0** | **0.25** |

**Hard constraints** (applied before any weighting — a recipe violating them never
appears in the results): preparation time ≤ max time, missing ingredients ≤
tolerance threshold, optional Halal filter, optional required dietary tags.

### Evaluation

- **Rating prediction**: RMSE, MAE, Binary Accuracy (threshold ≥ 4 = "liked").
- **1-vs-99 protocol** (academic standard, He et al.): for each test interaction,
  ranking against 99 random negatives → Precision/Recall/NDCG/HitRate@K.
- **Fridge Simulation** (project-specific business protocol): simulates a
  cold-start user owning 60%-90% of a target recipe's ingredients, and measures
  whether the system retrieves it in its top-K.

## ⚙️ Configuration

All hyperparameters are centralized in `src/config.py`: number of latent factors,
hybrid fusion weights, cold-start threshold, K-core size, FR→EN translation
dictionary (50+ ingredients), Halal blacklist, etc. Nothing is hardcoded elsewhere.

## 📜 License

Distributed under the **MIT License** — see [`LICENSE`](LICENSE).

## 🙏 Acknowledgments

- Dataset: Majumder, B. P., Li, S., Ni, J., & McAuley, J. (2019).
  *Generating Personalized Recipes from Historical User Preferences*. EMNLP-IJCNLP.
  — [Food.com Recipes and Interactions on Kaggle](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)
