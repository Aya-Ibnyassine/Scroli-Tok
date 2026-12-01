# data/raw/

Ce dossier doit contenir les deux fichiers bruts du dataset Kaggle
**[Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions)** :

```text
data/raw/
├── RAW_recipes.csv
└── RAW_interactions.csv
```

## Comment les obtenir

1. Créez un compte Kaggle (gratuit) si besoin : <https://www.kaggle.com>
2. Rendez-vous sur la page du dataset :
   <https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions>
3. Cliquez sur **Download** (environ 280 Mo au total).
4. Décompressez l'archive et placez `RAW_recipes.csv` et
   `RAW_interactions.csv` directement dans ce dossier (`data/raw/`).

### Alternative via l'API Kaggle (ligne de commande)

```bash
pip install kaggle --break-system-packages
# Placez votre clé API Kaggle dans ~/.kaggle/kaggle.json (voir doc Kaggle)
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data/raw --unzip
```

> ⚠️ Ces fichiers sont volontairement exclus du dépôt Git (voir `.gitignore`)
> en raison de leur taille et des conditions de licence du dataset. Ils
> doivent être téléchargés manuellement par chaque utilisateur du projet.

Une fois les fichiers en place, lancez le pipeline de préparation :

```bash
python -m src.preprocessing
```
