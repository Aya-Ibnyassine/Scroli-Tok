# ScroliTok — Contrat technique commun

**Slogan :** Scrolli 3la goustek  
**Projet académique :** ENSA de Fès — ISDIA, 5e année — Systèmes de recommandation  
**Encadrante :** Pr. Hanae Moussaoui  
**Repository :** https://github.com/abderrahmane8006/Scroli-Tok  
**Branche unique :** `main`

Ce document consolide le contrat initial de l'équipe et les interfaces définies pendant le développement du backend. Il remplace les anciennes propositions de routes REST incompatibles. Les interfaces ML initiales sont conservées. Toute évolution doit être coordonnée entre les responsables concernés. La conformité de l'implémentation réelle doit être vérifiée collectivement avant la soutenance.

## 1. Configuration générale

- Python 3.11 ; random seed : 42 pour les expériences reproductibles.
- Dataset d'entraînement et d'évaluation : KuaiRec Big Matrix exclusivement (7 176 utilisateurs, 10 728 vidéos, 12 530 806 interactions dans le corpus annoncé).
- Documentation du dataset : https://kuairec.com/.
- Data Science : Pandas, NumPy, SciPy, Scikit-learn, Joblib, PyArrow, Matplotlib et Seaborn.
- Backend : FastAPI, Uvicorn, SQLAlchemy, SQLite, Pydantic.
- Authentification : JWT (PyJWT), hachage Argon2 (pwdlib), python-dotenv.
- Frontend : HTML, CSS, JavaScript ; dashboard : Chart.js.
- Tests API : Pytest, HTTPX et FastAPI TestClient.
- Exécution locale sur CPU ; optimiser la mémoire et le temps d'exécution.
- Pas de Docker, Kubernetes, CI/CD, DVC, MLflow ni de versioning complexe.

### Répartition des responsabilités

| Membre | Responsabilité |
|---|---|
| Douae | EDA, preprocessing, split, matrices sparse, Baseline, entraînement et évaluation |
| Farah | User-KNN, Item-KNN, factorisation matricielle et optimisation collaborative |
| Abdelhadi | Content-Based, Hybrid, moteur de recommandation dynamique |
| Aya | Frontend, catalogue de démonstration, médias, dashboard visuel |
| Abderrahmane | GitHub, backend, SQLite, sécurité, API, intégration, tests API et documentation |

Les affectations détaillées sont maintenues dans `docs/contributions.md`.

## 2. Arborescence et fichiers partagés

Les chemins suivants constituent le périmètre commun. Respecter l'arborescence effective du dépôt ; ne pas renommer ou supprimer de fichiers appartenant aux autres membres sans coordination.

```text
ScroliTok/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── matrices/
│   └── demo/videos.csv
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── split_data.py
│   ├── build_matrix.py
│   ├── train.py
│   ├── evaluation.py
│   ├── optimize.py
│   └── models/
│       ├── __init__.py
│       ├── baseline.py
│       ├── user_knn.py
│       ├── item_knn.py
│       ├── matrix_factorization.py
│       ├── content_based.py
│       └── hybrid.py
├── artifacts/models/
├── results/
│   ├── metrics/
│   └── figures/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── security.py
│   ├── recommender.py
│   └── routes/
│       ├── __init__.py
│       ├── auth.py
│       ├── videos.py
│       ├── interactions.py
│       ├── users.py
│       └── dashboard.py
├── frontend/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── explore.html
│   ├── favorites.html
│   ├── history.html
│   ├── profile.html
│   ├── dashboard.html
│   ├── css/style.css
│   ├── js/
│   │   ├── api.js
│   │   ├── auth.js
│   │   ├── feed.js
│   │   ├── pages.js
│   │   └── dashboard.js
│   └── assets/
│       ├── videos/
│       └── thumbnails/
├── scripts/
│   ├── download_videos.py
│   └── seed_database.py
├── tests/
│   ├── test_data.py
│   ├── test_recommender.py
│   └── test_api.py
├── docs/
│   ├── CONTRACT.md
│   └── contributions.md
├── .gitignore
├── .env.example
├── requirements.txt
└── README.md
```

Les dossiers vides sont conservés avec des `.gitkeep` lorsque nécessaire.

## 3. Données sources — KuaiRec

```text
data/raw/big_matrix.csv
data/raw/item_categories.csv
data/raw/kuairec_caption_category.csv
```

- Exploiter toutes les interactions valides de Big Matrix ; ne pas utiliser Small Matrix.
- Ne pas inventer de colonnes, d'interactions ou de résultats historiques.
- Aucun échantillonnage arbitraire de Big Matrix.
- Les identifiants historiques KuaiRec ne sont pas les identifiants de l'application web.

## 4. Données préparées

Sorties communes du pipeline :

```text
data/processed/train.parquet
data/processed/validation.parquet
data/processed/test.parquet
data/processed/items.parquet
data/processed/dataset_stats.json
```

### Interactions préparées

| Colonne | Type / unité |
|---|---|
| `user_id` | int64 ; identifiant historique |
| `video_id` | int64 ; identifiant historique |
| `timestamp` | datetime UTC |
| `play_duration` | float32 ; millisecondes |
| `video_duration` | float32 ; millisecondes |
| `watch_ratio` | float32 |
| `score` | float32 ; entre 0 et 1 |
| `is_positive` | bool |

Le ratio est `play_duration / video_duration`, pour une durée valide strictement positive. Les ratios supérieurs à 1 ne sont pas automatiquement supprimés. La transformation du score et le seuil de pertinence sont définis après l'EDA, à partir du train uniquement. Documenter les choix effectifs sans inventer leurs valeurs.

### Métadonnées des items historiques (`items.parquet`)

| Colonne | Type |
|---|---|
| `video_id` | Identifiant historique |
| `categories` | Liste de chaînes |
| `description` | Chaîne de caractères |

Le découpage chronologique, les transformations, les règles de nettoyage et le traitement des interactions répétées doivent être reproductibles et documentés. Aucun apprentissage de paramètres de preprocessing sur la validation ou le test.

## 5. Matrices sparse

```text
data/matrices/train_matrix.npz
data/matrices/train_observed.npz
data/matrices/user_ids.npy
data/matrices/video_ids.npy
```

- Format des matrices : `scipy.sparse.csr_matrix`.
- Lignes : utilisateurs ; colonnes : vidéos ; valeurs : scores d'intérêt.
- `user_ids.npy` et `video_ids.npy` définissent exactement l'ordre des lignes et des colonnes.
- `train_observed.npz` représente les interactions observées, y compris celles dont le score est nul.
- Les matrices doivent avoir des dimensions et un ordre d'identifiants cohérents.
- Une interaction inconnue n'est pas une note négative certaine.
- Ne pas convertir inutilement la matrice entière en tableau dense.

## 6. Modèles de recommandation offline

| Fichier | Classe commune |
|---|---|
| `src/models/baseline.py` | `PopularityModel` |
| `src/models/user_knn.py` | `UserKNNModel` |
| `src/models/item_knn.py` | `ItemKNNModel` |
| `src/models/matrix_factorization.py` | `MatrixFactorizationModel` |
| `src/models/content_based.py` | `ContentBasedModel` |
| `src/models/hybrid.py` | `HybridModel` |

### Interface obligatoire

```python
model.fit(train, items, user_ids, video_ids)
model.score(user_id, candidate_ids)
model.save(path)
model = ModelClass.load(path)
```

- `train` et `items` : DataFrames Pandas.
- `user_ids`, `video_ids` : tableaux NumPy des identifiants originaux.
- `user_id` et `candidate_ids` : identifiants historiques, pas indices arbitraires des matrices.
- `score()` retourne un tableau NumPy de scores finis, alignés dans le même ordre que `candidate_ids` ; un score plus élevé indique une préférence estimée plus forte.
- Prévoir un fallback pour les utilisateurs inconnus.
- `HybridModel` reçoit les modèles déjà entraînés et leurs pondérations dans son constructeur ; normaliser les scores avant combinaison.
- Les scores offline ne sont pas nécessairement des probabilités ; les scores du feed online obéissent à leur propre contrat [0, 1].

### Sauvegarde des modèles

```text
artifacts/models/baseline.joblib
artifacts/models/user_knn.joblib
artifacts/models/item_knn.joblib
artifacts/models/matrix_factorization.joblib
artifacts/models/content_based.joblib
artifacts/models/hybrid.joblib
```

Chaque modèle doit être sauvegardable et rechargeable via `save/load`. Ne charger que des artefacts Joblib provenant de sources de confiance. Les artefacts ne sont pas suivis par Git.

## 7. Entraînement, optimisation et évaluation

Découpage chronologique Train / Validation / Test :

- Train : entraînement et ajustement des transformations.
- Validation : choix des hyperparamètres et pondérations.
- Test : évaluation finale, jamais optimisation.

Utiliser le même protocole et les mêmes candidats pour tous les modèles. Les règles relatives aux utilisateurs inconnus, aux items déjà observés, à la pertinence, aux candidats et aux dénominateurs des métriques doivent être documentées et cohérentes entre les modèles.

### Métriques communes

- Precision@5, @10, @20.
- Recall@5, @10, @20, @50.
- NDCG@10, @20.
- F1@K et Coverage.
- RMSE et MAE uniquement si les scores sont comparables aux cibles.
- Training time et Inference time (préciser les unités et le protocole de mesure).

Sorties :

```text
results/metrics/model_comparison.csv
results/metrics/model_comparison.json
results/figures/
```

Chaque modèle possède une ligne de résultats. Les métriques indisponibles sont représentées par `null` dans le JSON ; ne jamais inventer de résultats. Les interactions inconnues ne doivent pas être présentées comme des exemples négatifs certains.

## 8. Catalogue de démonstration online

Fichier : `data/demo/videos.csv`.

En-tête CSV (UTF-8, virgule comme séparateur) :

```csv
video_id,title,description,category,tags,duration,video_path,thumbnail_path,source_url,license
```

| Colonne | Règle |
|---|---|
| `video_id` | Chaîne unique et stable : `demo_001`, `demo_002`, etc. (`^demo_\d+$`, maximum 50 caractères) |
| `title` | Titre non vide |
| `description` | Description, éventuellement vide |
| `category` | Catégorie non vide |
| `tags` | Chaînes séparées par `\|` dans le CSV |
| `duration` | Durée finie strictement positive, en secondes |
| `video_path` | Chemin local de la vidéo dans `frontend/assets/videos/` |
| `thumbnail_path` | Chemin local de miniature dans `frontend/assets/thumbnails/`, éventuellement vide |
| `source_url` | Source originale non vide |
| `license` | Licence non vide ; vérifier les droits d'utilisation |

- Le catalogue appartient à Aya ; l'importation SQLite appartient à Abderrahmane.
- Les vidéos de démonstration sont indépendantes de KuaiRec. Ne jamais associer arbitrairement leurs identifiants aux identifiants historiques.
- L'importateur accepte un chemin local complet relatif au projet, un chemin `assets/...`, `/assets/...` ou relatif au sous-dossier concerné. Il normalise en URL `/assets/videos/...` ou `/assets/thumbnails/...`.
- Le script rejette les identifiants dupliqués et les lignes invalides ; il signale les fichiers locaux absents. Il ne télécharge pas les médias et ne supprime pas automatiquement les vidéos absentes d'un nouveau CSV.
- Les vidéos existantes sont mises à jour par identifiant public ; conserver les identifiants pour préserver l'historique.

## 9. Backend et base de données SQLite

Configuration : `app/database.py`. Modèles : `app/models.py`. Schémas d'échange : `app/schemas.py`.

La base locale par défaut est `scrolitok.db`. SQLAlchemy utilise une session par requête, avec clés étrangères SQLite activées. Les écritures sont validées par `commit` et les transactions non validées sont annulées en cas d'erreur.

### Tables et principales colonnes

| Table | Colonnes |
|---|---|
| `users` | `id`, `username`, `email`, `password_hash`, `created_at` |
| `videos` | `id`, `video_id`, `title`, `description`, `category`, `tags`, `video_url`, `thumbnail_url`, `duration_seconds`, `source_url`, `license`, `created_at` |
| `watch_history` | `id`, `user_id`, `video_id`, `watch_time_seconds`, `watched_at` |
| `likes` | `id`, `user_id`, `video_id`, `created_at` |
| `favorites` | `id`, `user_id`, `video_id`, `created_at` |
| `preferences` | `id`, `user_id`, `category`, `created_at` |
| `interaction_events` | `id`, `event_id`, `user_id`, `video_id`, `event_type`, `watch_time`, `video_duration`, `watch_ratio`, `timestamp`, `received_at` |

### Relations et contraintes

- `users.id` et `videos.id` : clés primaires entières internes.
- `videos.video_id` : identifiant public de type chaîne, unique.
- Dans les tables d'interaction, `video_id` est une clé étrangère entière vers `videos.id`. L'API et le moteur reçoivent exclusivement l'identifiant public `videos.video_id`.
- `username` et `email` uniques ; email normalisé en minuscules.
- Couples uniques `(user_id, video_id)` pour les likes et favoris ; `(user_id, category)` pour les préférences.
- Plusieurs visionnages de la même vidéo sont autorisés.
- `interaction_events.event_id` : UUID unique globalement ; journal des événements, distinct de l'état actuel des likes et favoris.
- Clés étrangères avec suppression en cascade dans le schéma proposé.
- Dates des événements stockées en UTC sans décalage dans SQLite ; l'API historique et le moteur les sérialisent avec fuseau UTC. `created_at` des comptes suit le format datetime du modèle actuel.

`Base.metadata.create_all()` crée les tables manquantes, mais ne réalise pas de migrations générales. Sauvegarder la base avant tout changement de schéma. `seed_database --schema-only` prend en charge le cas de l'ancienne table vidéo vide ; si elle contient des données, prévoir une migration manuelle sans perte.

## 10. Configuration et démarrage

Depuis la racine du dépôt, dans PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -c "import secrets; print(secrets.token_hex(32))"
```

Configurer la clé générée dans `.env`. Ne pas écraser une configuration existante. Exemple public de `.env.example` :

```dotenv
APP_NAME=ScroliTok
APP_ENV=development
DATABASE_URL=sqlite:///./scrolitok.db
SECRET_KEY=REPLACE_WITH_A_SECURE_RANDOM_KEY
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=60
CORS_ORIGINS=http://127.0.0.1:5500,http://localhost:5500
```

Initialiser et importer le catalogue lorsqu'il est disponible :

```powershell
python -m scripts.seed_database --schema-only
python -m scripts.seed_database
python -m uvicorn app.main:app --reload
```

| Ressource | URL locale |
|---|---|
| Application | http://127.0.0.1:8000/frontend/ |
| Swagger | http://127.0.0.1:8000/docs |
| OpenAPI | http://127.0.0.1:8000/openapi.json |
| Health check | http://127.0.0.1:8000/health |
| API | http://127.0.0.1:8000/api/ |

## 11. API REST — conventions générales

- Requêtes et réponses métier en JSON ; `Content-Type: application/json` pour les requêtes avec corps.
- Authentification sur toutes les routes métier, sauf inscription et connexion.
- Header : `Authorization: Bearer <access_token>`.
- Ne jamais envoyer de `user_id` pour déterminer l'identité de l'utilisateur connecté. Elle est extraite du JWT par le backend.
- Les identifiants vidéo exposés sont des chaînes `demo_XXX`.
- Durées online en secondes ; durées du dataset offline en millisecondes. Ne pas mélanger les unités.
- Les listes vides sont retournées sous la forme `[]`.
- Pagination : `limit` entier de 1 à 100, valeur par défaut 20 ; `offset` entier >= 0, valeur par défaut 0, sauf indication contraire.
- Les réponses d'erreur FastAPI utilisent `detail` (chaîne, objet ou liste selon le cas). Ne pas supposer que `detail` est toujours une chaîne.

### Liste des routes

| Méthode | Route | JWT | Succès |
|---|---|---|---|
| GET | `/` | Non | 200 |
| GET | `/health` | Non | 200 |
| POST | `/api/auth/register` | Non | 201 |
| POST | `/api/auth/login` | Non | 200 |
| GET | `/api/users/me` | Oui | 200 |
| GET | `/api/videos` | Oui | 200 |
| GET | `/api/videos/categories` | Oui | 200 |
| GET | `/api/videos/explore` | Oui | 200 |
| GET | `/api/videos/feed` | Oui | 200 |
| GET | `/api/videos/{video_id}` | Oui | 200 |
| POST | `/api/interactions` | Oui | 200 |
| GET | `/api/users/me/history` | Oui | 200 |
| GET | `/api/users/me/likes` | Oui | 200 |
| GET | `/api/users/me/favorites` | Oui | 200 |
| GET | `/api/users/me/interests` | Oui | 200 |
| PUT | `/api/users/me/interests` | Oui | 200 |
| GET | `/api/dashboard/metrics` | Oui | 200 |

Les anciennes propositions `/api/interactions/watch`, `/api/interactions/like`, `/api/interactions/favorite`, `/api/users/history`, `/api/users/favorites`, `/api/users/preferences`, `/api/dashboard/stats` ne constituent pas le contrat actuel. Utiliser les routes du tableau.

| Code HTTP | Signification |
|---|---|
| 200 | Succès |
| 201 | Compte créé |
| 401 | Authentification absente, invalide, expirée ou identifiants incorrects |
| 404 | Vidéo ou fichier introuvable |
| 409 | Conflit d'unicité de compte ou réutilisation incompatible d'UUID |
| 422 | Validation du corps, des paramètres ou des règles métier |
| 503 | Moteur de recommandation existant mais indisponible ou résultat invalide |

Les exemples JSON ci-dessous sont illustratifs, pas des données ni des résultats expérimentaux réels.

## 12. Authentification et profil

### POST `/api/auth/register`

Requête :

```json
{
  "username": "test_user",
  "email": "test_user@example.com",
  "password": "ScroliTok123!"
}
```

Règles : username 3 à 50 caractères ASCII alphanumériques ou `_` ; email valide normalisé en minuscules ; mot de passe de 8 à 128 caractères. Erreurs : 409, 422.

Réponse 201 — `UserResponse` :

```json
{
  "id": 1,
  "username": "test_user",
  "email": "test_user@example.com",
  "created_at": "2026-12-01T18:30:00"
}
```

### POST `/api/auth/login`

Requête (email, et non username ; mot de passe de 1 à 128 caractères) :

```json
{
  "email": "test_user@example.com",
  "password": "ScroliTok123!"
}
```

Réponse 200 — `TokenResponse` :

```json
{
  "access_token": "JWT_EXEMPLE_NON_VALIDE",
  "token_type": "bearer",
  "expires_in": 3600,
  "user": {
    "id": 1,
    "username": "test_user",
    "email": "test_user@example.com",
    "created_at": "2026-12-01T18:30:00"
  }
}
```

`expires_in` est exprimé en secondes et dépend de la configuration. Erreurs : 401, 422.

### GET `/api/users/me`

Retourne `UserResponse` du compte identifié par le JWT. Erreur : 401.

### Sécurité

- Hachage des mots de passe avec Argon2 ; jamais de mot de passe en clair ni de hash dans une réponse API.
- JWT signé en HS256 avec `sub` (identifiant utilisateur sous forme de chaîne), `iat`, `exp`. Le JWT est signé, non chiffré.
- Clé secrète aléatoire locale d'au moins 32 caractères (génération recommandée : `secrets.token_hex(32)`). Ne pas versionner la vraie clé.
- Le backend vérifie la signature, l'expiration et l'existence de l'utilisateur.
- Le frontend ne conserve pas le mot de passe. Pour le prototype multi-pages, `sessionStorage` peut conserver temporairement le token dans le même onglet ; attention aux injections XSS.
- La déconnexion efface le token côté client ; elle ne révoque pas un JWT déjà émis.
- Une mise en production publique nécessite HTTPS, limitation des tentatives, stratégie de révocation et contrôles d'accès adaptés.

## 13. Catalogue et feed — schémas API

### `VideoResponse`

```json
{
  "video_id": "demo_001",
  "title": "Learn Python",
  "description": "Introduction à Python",
  "category": "Technology",
  "tags": ["python", "coding"],
  "duration": 30.0,
  "video_path": "/assets/videos/python.mp4",
  "thumbnail_path": "/assets/thumbnails/python.jpg",
  "source_url": "https://example.com/video",
  "license": "LICENCE_EXEMPLE"
}
```

`description` et `thumbnail_path` peuvent être `null`. Les tags sont une liste JSON de chaînes. Le backend mappe `duration_seconds` vers `duration`, `video_url` vers `video_path`, `thumbnail_url` vers `thumbnail_path` à l'aide de Pydantic. La clé primaire interne n'est pas exposée.

### GET `/api/videos` et GET `/api/videos/explore`

Retour : liste de `VideoResponse`.

| Paramètre | Type / règle |
|---|---|
| `category` | chaîne optionnelle ; égalité exacte |
| `search` | chaîne optionnelle, maximum 100 caractères ; recherche dans titre et description |
| `limit` | pagination standard |
| `offset` | pagination standard |

Exemple : `/api/videos/explore?category=Technology&search=python&limit=20&offset=0`.

L'ordre du catalogue est celui de la clé primaire interne. Une recherche sans correspondance retourne `[]`.

### GET `/api/videos/categories`

Retour : liste des catégories distinctes, triées.

```json
["Cooking", "Sport", "Technology"]
```

### GET `/api/videos/{video_id}`

Retour : un objet `VideoResponse` ; 404 si la vidéo est inconnue.

### GET `/api/videos/feed`

Paramètres : `limit` et `offset` (pagination standard). Retour : liste de `FeedVideoResponse`, qui reprend tous les champs de `VideoResponse` et ajoute :

| Champ | Type / règle |
|---|---|
| `score` | float fini entre 0 et 1 ; score de classement, pas nécessairement une probabilité |
| `reason` | chaîne ; explication fournie par le moteur |

Exemple :

```json
[
  {
    "video_id": "demo_001",
    "title": "Learn Python",
    "description": "Introduction à Python",
    "category": "Technology",
    "tags": ["python", "coding"],
    "duration": 30.0,
    "video_path": "/assets/videos/python.mp4",
    "thumbnail_path": null,
    "source_url": "https://example.com/video",
    "license": "LICENCE_EXEMPLE",
    "score": 0.95,
    "reason": "Correspond à vos centres d'intérêt"
  }
]
```

Le moteur est appelé à chaque demande. L'ordre peut changer entre deux pages : la pagination par offset ne garantit pas l'absence de répétitions lorsque le classement évolue. Le frontend peut dédupliquer les identifiants déjà affichés.

## 14. Interactions utilisateurs

### POST `/api/interactions`

Requête — `InteractionRequest` :

```json
{
  "event_id": "550e8400-e29b-41d4-a716-446655440001",
  "video_id": "demo_001",
  "event_type": "view",
  "watch_time": 25.0,
  "video_duration": 30.0,
  "timestamp": "2026-12-01T18:30:00Z"
}
```

| Champ | Type / validation |
|---|---|
| `event_id` | UUID unique pour une nouvelle action |
| `video_id` | identifiant public valide |
| `event_type` | chaîne parmi les sept types ci-dessous |
| `watch_time` | float fini, 0 à 86400 secondes |
| `video_duration` | float fini strictement positif ; tolérance de 1 s avec la durée du catalogue |
| `timestamp` | datetime ISO 8601 avec fuseau horaire |

Types et effets :

| Type | Action |
|---|---|
| `view` | Journal + historique de lecture |
| `skip` | Journal + historique de lecture interrompue |
| `replay` | Journal + historique de répétition |
| `like` | Journal + ajout du like s'il n'existe pas |
| `unlike` | Journal + suppression du like s'il existe |
| `favorite` | Journal + ajout du favori s'il n'existe pas |
| `unfavorite` | Journal + suppression du favori s'il existe |

Réponse 200 — `InteractionResponse` :

```json
{
  "event_id": "550e8400-e29b-41d4-a716-446655440001",
  "video_id": "demo_001",
  "event_type": "view",
  "watch_ratio": 0.8333333333333334,
  "duplicate": false
}
```

### Règles métier

- Le backend calcule `watch_ratio = watch_time / duration_seconds` pour `view`, `skip` et `replay`, avec la durée officielle SQLite. Le ratio peut dépasser 1.
- Pour `like`, `unlike`, `favorite`, `unfavorite`, le frontend envoie `watch_time = 0` ; le ratio est 0. Cette convention doit être respectée par le frontend même si la validation actuelle ne rejette pas explicitement tous les temps non nuls pour ces types.
- Un événement de visionnage représente une période distincte ; ne pas comptabiliser la même durée deux fois.
- Générer un UUID par nouvelle action (`crypto.randomUUID()` dans un contexte navigateur compatible). En cas de nouvelle tentative réseau, réutiliser exactement le même UUID et le même payload, timestamp compris.
- Un événement déjà enregistré et reconnu comme identique retourne `duplicate: true` sans appliquer de nouveau ses effets ; un UUID réutilisé de manière incompatible retourne 409. La vérification actuelle de doublon compare l'utilisateur, la vidéo, le type, le temps de visionnage et le timestamp normalisé ; elle ne compare pas séparément la durée déclarée lors d'une nouvelle tentative.
- Journal et mise à jour de l'état sont enregistrés dans une même transaction SQLite.
- Les likes et favoris représentent l'état actuel ; le journal conserve les actions successives, y compris les retraits.
- Les likes et favoris sont appliqués dans l'ordre de réception des événements par le backend. Le frontend doit envoyer les actions d'un même utilisateur dans l'ordre voulu.
- Erreurs : 401, 404, 409, 422.

## 15. Historique, likes, favoris et préférences

### GET `/api/users/me/history`

Pagination standard. Retour : liste de `HistoryResponse`, triée par `watched_at` décroissant puis identifiant décroissant.

```json
[
  {
    "id": 1,
    "video": {
      "video_id": "demo_001",
      "title": "Learn Python",
      "description": "Introduction à Python",
      "category": "Technology",
      "tags": ["python", "coding"],
      "duration": 30.0,
      "video_path": "/assets/videos/python.mp4",
      "thumbnail_path": null,
      "source_url": "https://example.com/video",
      "license": "LICENCE_EXEMPLE"
    },
    "watch_time": 25.0,
    "watch_ratio": 0.8333333333333334,
    "watched_at": "2026-12-01T18:30:00Z"
  }
]
```

Le ratio de l'historique utilise la durée actuelle de la vidéo ; le journal `interaction_events` conserve la durée et le ratio au moment de l'événement.

### GET `/api/users/me/likes` et GET `/api/users/me/favorites`

Pagination standard. Retour : liste de `VideoResponse` correspondant à l'état actuel, triée par date d'ajout décroissante puis identifiant décroissant. Pour modifier cet état, utiliser exclusivement `POST /api/interactions`.

### GET `/api/users/me/interests`

Retour : `InterestsResponse` avec les catégories préférées actuelles, triées.

```json
{"interests": ["Sport", "Technology"]}
```

### PUT `/api/users/me/interests`

Requête : `InterestsRequest`, même structure JSON que ci-dessus. Réponse 200 : `InterestsResponse` avec les catégories enregistrées, triées.

- Remplace l'ensemble des préférences de l'utilisateur.
- Au maximum 50 entrées en entrée ; chaînes non vides après suppression des espaces de bord, maximum 100 caractères, dédupliquées.
- Les catégories doivent exister dans le catalogue (comparaison exacte) ; catégorie inconnue : 422.
- `{"interests": []}` efface les préférences.
- Toutes ces routes sont isolées par utilisateur identifié via JWT.

## 16. Dashboard et statistiques

### GET `/api/dashboard/metrics`

JWT obligatoire. Statistiques globales agrégées de l'application, sans données personnelles individuelles. Dans la version actuelle, tout utilisateur authentifié peut les consulter ; aucun rôle administrateur n'est implémenté.

| Paramètre | Type | Défaut | Limites |
|---|---|---:|---|
| `days` | entier | 7 | 1 à 90 |
| `top_limit` | entier | 5 | 1 à 20 |

`days` concerne uniquement le graphique temporel ; les KPI et classements portent sur tout l'historique. Le graphique journalier utilise la date de réception serveur `received_at` en UTC, du premier au dernier jour inclus. Les jours sans activité sont retournés à zéro.

### Réponse 200 — `DashboardResponse`

Exemple fictif pour `days=2` :

```json
{
  "summary": {
    "total_users": 2,
    "total_videos": 3,
    "total_interactions": 6,
    "total_views": 3,
    "total_skips": 1,
    "total_replays": 1,
    "total_likes": 1,
    "total_favorites": 1,
    "total_watch_time_seconds": 80.0,
    "avg_watch_time_seconds": 20.0,
    "avg_watch_ratio": 0.75
  },
  "top_categories": [
    {"category": "Sport", "views": 2},
    {"category": "Technology", "views": 1}
  ],
  "top_videos": [
    {"video_id": "demo_001", "title": "Football Skills", "category": "Sport", "views": 2},
    {"video_id": "demo_002", "title": "Learn Python", "category": "Technology", "views": 1}
  ],
  "daily_interactions": [
    {"day": "2026-11-30", "interactions": 3, "views": 1, "skips": 1, "likes": 1, "unlikes": 0, "favorites": 0, "unfavorites": 0},
    {"day": "2026-12-01", "interactions": 3, "views": 2, "skips": 0, "likes": 0, "unlikes": 0, "favorites": 1, "unfavorites": 0}
  ],
  "period_days": 2,
  "start_date": "2026-11-30",
  "end_date": "2026-12-01"
}
```

### Définitions des KPI

| Champ de `summary` | Définition |
|---|---|
| `total_users` | Nombre de comptes |
| `total_videos` | Nombre de vidéos du catalogue |
| `total_interactions` | Nombre d'événements du journal, tous types confondus |
| `total_views` | Nombre d'événements `view` + `replay` |
| `total_skips` | Nombre d'événements `skip` |
| `total_replays` | Nombre d'événements `replay`, déjà inclus dans `total_views` |
| `total_likes` | Nombre de likes actifs (table `likes`) |
| `total_favorites` | Nombre de favoris actifs (table `favorites`) |
| `total_watch_time_seconds` | Somme des temps des événements `view`, `skip`, `replay` |
| `avg_watch_time_seconds` | Moyenne des temps des mêmes événements |
| `avg_watch_ratio` | Moyenne des ratios des mêmes événements |

- Les compteurs sont des entiers ; les durées et ratios sont des nombres décimaux. Les temps agrégés sont arrondis à deux décimales et le ratio moyen à quatre décimales.
- En l'absence d'événements de visionnage, les agrégats correspondants valent 0.
- Le ratio moyen est une moyenne des ratios individuels, pas le rapport des sommes des durées. Il peut dépasser 1. Pour l'afficher en pourcentage, multiplier par 100.
- `top_categories` et `top_videos` sont classés par nombre de visionnages (`view` + `replay`) décroissant, avec départage stable par catégorie ou identifiant vidéo. Les listes sont limitées à `top_limit` ; les catégories absentes du classement ne doivent pas être interprétées comme des catégories à zéro.
- `daily_interactions` compte les événements ; `likes` et `favorites` y désignent les ajouts, non l'état actif. Les retraits sont comptés séparément.
- Les statistiques online ne remplacent pas les métriques scientifiques d'évaluation offline.

### Utilisation dans Chart.js

| Composant | Données |
|---|---|
| Cartes KPI | `data.summary` |
| Classement des catégories | `data.top_categories` |
| Classement des vidéos | `data.top_videos` |
| Courbes temporelles | `data.daily_interactions` |

```javascript
const labels = data.daily_interactions.map(item => item.day);
const views = data.daily_interactions.map(item => item.views);
const likes = data.daily_interactions.map(item => item.likes);
```

Les graphiques et leur présentation appartiennent à Aya.

## 17. Moteur de recommandation dynamique

Fichier : `app/recommender.py` (Abdelhadi). Le backend appelle la fonction suivante sans modifier son implémentation :

```python
recommend_feed(
    user_id,
    catalogue,
    interactions,
    interests,
    limit=20
)
```

### Entrées

| Paramètre | Type | Source |
|---|---|---|
| `user_id` | int | Identifiant du compte SQLite connecté |
| `catalogue` | list[dict] | Catalogue complet, dictionnaires conformes à `VideoResponse` |
| `interactions` | list[dict] | Événements du seul utilisateur connecté, par ordre d'insertion |
| `interests` | list[str] | Catégories préférées du compte |
| `limit` | int | Nombre maximal de recommandations attendu |

Le catalogue transmis au moteur utilise les noms JSON `video_id`, `title`, `description`, `category`, `tags`, `duration`, `video_path`, `thumbnail_path`, `source_url`, `license`. Les tags sont déjà une liste de chaînes. Les chemins sont des URL locales relatives à l'origine du serveur.

Exemple d'interaction transmise (dictionnaire Python compatible JSON) :

```json
{
  "event_id": "550e8400-e29b-41d4-a716-446655440001",
  "user_id": 1,
  "video_id": "demo_001",
  "event_type": "view",
  "watch_time": 25.0,
  "video_duration": 30.0,
  "watch_ratio": 0.8333333333333334,
  "timestamp": "2026-12-01T18:30:00+00:00"
}
```

Le champ `user_id` ci-dessus est interne à l'échange backend-moteur ; il ne doit pas être fourni par le navigateur pour authentifier une interaction. `video_id` est toujours l'identifiant public, jamais la clé étrangère entière ni un identifiant KuaiRec. Les durées sont en secondes et le timestamp est en UTC.

### Sortie

Liste de dictionnaires déjà classés par le moteur :

```python
[
    {
        "video_id": "demo_005",
        "score": 0.95,
        "reason": "Correspond à vos intérêts"
    },
    {
        "video_id": "demo_012",
        "score": 0.87,
        "reason": "Similaire aux vidéos que vous aimez"
    }
]
```

Contraintes :

- Identifiants présents dans le catalogue transmis, uniques dans le résultat.
- Score fini dans [0, 1] et explication sous forme de chaîne.
- Longueur de la liste inférieure ou égale à `limit` ; une liste vide est autorisée.
- Le moteur définit l'ordre des recommandations ; le backend ne recalcule pas les scores.
- Exploiter les interactions récentes, temps de visionnage, skips, replays, likes, favoris et préférences. Prendre en compte les événements `unlike` et `unfavorite`.
- Prévoir diversité, cold start et réduction des répétitions ; traiter les listes d'interactions et de préférences vides.
- Ne pas réentraîner tous les modèles après chaque événement.

### Intégration avec FastAPI

`app/routes/videos.py` :

1. Identifie l'utilisateur à partir du JWT.
2. Récupère le catalogue et prépare les interactions et préférences de l'utilisateur.
3. Appelle `recommend_feed()` avec les arguments nommés ci-dessus.
4. Valide les résultats et enrichit chaque recommandation avec les métadonnées de la vidéo.
5. Applique la pagination : pour `offset` et `limit` demandés, le moteur reçoit au maximum `min(offset + limit, taille_du_catalogue)` ; le backend renvoie la tranche correspondante.

Le moteur doit donc accepter un `limit` éventuellement supérieur à 100 quand l'offset augmente, dans la limite du catalogue. La limite publique de 100 s'applique à la taille de page HTTP, pas nécessairement au classement demandé au moteur.

### Fallback et erreurs

| Situation | Réponse |
|---|---|
| Catalogue vide ou offset hors catalogue | `[]` |
| Module/fonction `recommend_feed` absent | Feed temporaire dans l'ordre du catalogue |
| Moteur actif et valide | Feed dynamique |
| Import du moteur en erreur (dépendance, etc.) | HTTP 503 |
| Exception du moteur ou sortie non conforme | HTTP 503 |

Feed temporaire : `score = 0.0`, `reason = "Catalogue temporaire non personnalise"`. Ce score n'est pas une prédiction ML. Les erreurs du moteur actif ne sont pas silencieusement masquées par le fallback.

### Séparation offline / online

Les modèles collaboratifs entraînés sur KuaiRec sont évalués dans l'univers historique. Ils ne peuvent pas, par simple réutilisation de leurs identifiants, recommander les nouvelles vidéos du catalogue de démonstration. Le moteur online utilise les interactions réelles de ScroliTok, les métadonnées et les méthodes ou composants effectivement transférables. Documenter toute stratégie de transfert ; ne pas prétendre qu'un modèle offline est intégré si ce n'est pas le cas.

## 18. Intégration frontend — backend

### Distribution des fichiers

- `/frontend/` : pages HTML, CSS, JS, servies par `StaticFiles(html=True)`.
- `/assets/` : vidéos et miniatures servies par `StaticFiles`.
- `/api/` : API REST.
- Le mode intégré partage l'origine `http://127.0.0.1:8000` ; CORS n'est pas nécessaire dans ce mode.
- Pour Live Server, origines locales autorisées par défaut via `.env` : `http://127.0.0.1:5500`, `http://localhost:5500`.
- Le middleware autorise `GET`, `POST`, `PUT`, `DELETE`, `OPTIONS` et les headers `Authorization`, `Content-Type`, sans cookies cross-origin (`allow_credentials=False`).
- Les fichiers frontend et médias sont publics. Ne jamais placer de secrets ou de données personnelles dans `frontend/`.

### Correspondance des pages

| Page | Endpoints utilisés |
|---|---|
| `register.html` | POST `/api/auth/register` |
| `login.html` | POST `/api/auth/login` |
| `index.html` | GET `/api/videos/feed` ; POST `/api/interactions` |
| `explore.html` | GET `/api/videos/explore`, `/api/videos/categories` |
| `favorites.html` | GET `/api/users/me/favorites` ; POST `/api/interactions` pour les changements |
| `history.html` | GET `/api/users/me/history` |
| `profile.html` | GET `/api/users/me`, `/api/users/me/likes`, `/api/users/me/interests` ; PUT `/api/users/me/interests` |
| `dashboard.html` | GET `/api/dashboard/metrics` |

### Exemples JavaScript de référence (à adapter par Aya)

```javascript
const API_BASE = window.location.port === "5500"
    ? "http://127.0.0.1:8000"
    : window.location.origin;

const token = sessionStorage.getItem("access_token");
const response = await fetch(`${API_BASE}/api/videos/feed?limit=20&offset=0`, {
    headers: { Authorization: `Bearer ${token}` }
});
if (!response.ok) throw new Error(`HTTP ${response.status}`);
const videos = await response.json();

// URL de lecture d'une vidéo reçue de l'API
const url = videos.length ? new URL(videos[0].video_path, API_BASE).href : null;
```

Gestion attendue :

- Centraliser les requêtes dans `frontend/js/api.js` et gérer les erreurs HTTP ; traiter le 401 en supprimant le token et en demandant une nouvelle connexion.
- Envoyer les interactions avec UUID, timestamp et unités conformes. Conserver le payload d'origine lors des retries.
- Mesurer la lecture effective, pas le temps passé sur la page : exclure pauses, chargements et déplacements manuels ; tenir compte de la visibilité. `IntersectionObserver` ou une logique équivalente identifie la vidéo active.
- Ne pas envoyer deux événements de visionnage pour la même période. Attendre si possible la confirmation de l'interaction avant de demander un nouveau feed.
- Prévoir la déduplication des vidéos entre les pages et le traitement d'une liste vide.
- Afficher les textes issus de l'API avec `textContent` ou un mécanisme d'échappement sûr, plutôt que d'injecter du HTML non fiable.
- Les scores et explications proviennent du moteur ; le frontend ne les recalcule pas.
- La logique HTML/CSS/JS relève d'Aya ; les exemples ne remplacent pas son implémentation sans coordination.

## 19. Tests et validation

| Fichier | Responsable / périmètre |
|---|---|
| `tests/test_data.py` | Douae — pipeline de données |
| `tests/test_recommender.py` | Abdelhadi — moteur et logique de recommandation, avec coordination ML si nécessaire |
| `tests/test_api.py` | Abderrahmane — API et intégration backend |

### Tests API

Utiliser Pytest et FastAPI TestClient avec une base SQLite temporaire par test. Remplacer les dépendances de session et le moteur utilisé par le lifespan et `/health` pour ne pas toucher à la base réelle. Insérer un petit catalogue fictif réservé aux tests.

Périmètre : disponibilité, inscription, connexion, JWT absent/invalide/expiré, validation des entrées, catalogue, filtres, pagination, sept événements, ratios, idempotence, likes, favoris, historique, préférences, isolation des utilisateurs, dashboard, fallback, appel du moteur simulé et rejet des sorties invalides.

```powershell
python -m pytest tests/test_api.py -v
python -m pytest tests/test_api.py --collect-only
New-Item -ItemType Directory -Force results/metrics
python -m pytest tests/test_api.py -v --junitxml=results/metrics/api_tests.xml
```

Le nombre de tests et leur résultat doivent provenir de l'exécution réelle. Les tests du moteur simulé vérifient l'intégration de l'interface, pas la pertinence des recommandations ML. Ils ne nécessitent ni corpus KuaiRec ni fichiers MP4.

### Validation finale collective

- Installer le projet dans un nouveau clone et un environnement Python 3.11 indépendant.
- Vérifier `/health`, Swagger et la disponibilité des sept tables.
- Importer le véritable catalogue et vérifier les médias ainsi que leurs licences.
- Vérifier l'import et les sorties de `recommend_feed()` avec le moteur réel.
- Tester deux comptes distincts, le cold start et la modification du classement après des interactions.
- Vérifier le frontend réel : inscription, connexion, lecture, enregistrement des événements, likes, favoris, historique, préférences et dashboard.
- Vérifier la comparaison scientifique offline avec les vrais résultats de Douae, Farah et Abdelhadi.
- Vérifier la reproductibilité des commandes, les secrets et les fichiers suivis par Git.

## 20. Collaboration GitHub

Une seule branche : `main`. Repository privé. Chaque membre modifie uniquement ses fichiers et coordonne toute évolution des interfaces communes.

Avant de commencer (dossier de travail propre) :

```powershell
git status
git pull --rebase origin main
```

Après chaque contribution :

```powershell
git add chemin_du_fichier
git diff --cached --name-only
git commit -m "description de la contribution"
git pull --rebase origin main
git push origin main
```

- Ne jamais utiliser `git push --force`.
- Ne pas écraser le travail des autres membres pour résoudre un conflit ; coordonner les résolutions.
- Utiliser des messages de commit explicites et limiter chaque commit aux fichiers concernés.
- Conserver les `.gitkeep` nécessaires aux dossiers vides.

### Éléments exclus du repository

Datasets volumineux, matrices générées, modèles entraînés, fichiers MP4 et autres vidéos, bases SQLite et sauvegardes, secrets et mots de passe, `.env`, environnements Python, caches et artefacts temporaires. `.env.example` sans véritable secret, code, documentation, petit catalogue CSV et rapports de métriques vérifiés peuvent être suivis.

Les fichiers volumineux sont reconstruits localement ou partagés séparément. Vérifier les fichiers déjà suivis avec `git ls-files` : `.gitignore` n'agit pas rétroactivement. Remplacer immédiatement tout secret effectivement publié.

## 21. Contraintes scientifiques et limites du prototype

- Aucun data leakage, aucune interaction historique artificielle, aucune métrique fictive.
- Aucun échantillonnage arbitraire de Big Matrix.
- Séparation des performances offline KuaiRec et des statistiques online du catalogue réel.
- Aucun rapprochement arbitraire des identifiants des deux univers.
- Respect des droits d'utilisation des médias et protection des données utilisateurs.
- Prototype académique local : le backend charge actuellement le catalogue et l'historique utilisateur pour calculer le feed à la demande ; la pagination dynamique peut entraîner des répétitions.
- La validation des durées côté serveur améliore la cohérence, mais ne prouve pas qu'un utilisateur a réellement regardé une vidéo. Les données déclarées par le navigateur restent des signaux de comportement.
- La mise en production nécessiterait des mesures supplémentaires : HTTPS, rôles et permissions adaptés, limitation de débit, gestion de la révocation des tokens, optimisation de la base et du moteur, validation sous charge et tests navigateur.
- Les schémas JSON, les conventions de pagination, les règles d'événements et les formats de données doivent être validés entre les responsables avant toute modification incompatible.

---

**ScroliTok — Scrolli 3la goustek**
