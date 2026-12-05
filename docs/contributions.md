## Aya — Frontend, catalogue de démonstration, médias et dashboard visuel

### Périmètre réalisé

1. **Interface utilisateur et architecture Frontend (`frontend/`) :**
   - Conception de l'interface web multi-pages en HTML5, CSS3 et JavaScript vanilla (`index.html`, `login.html`, `register.html`, `explore.html`, `favorites.html`, `history.html`, `profile.html`, `dashboard.html`) inspirée de TikTok (*« Scrolli 3la goustek »*), avec thème sombre et accents cyan (`#00f2fe` / `#00f2ea`) et rose (`#ff2e93` / `#ff0050`).
   - Centralisation des appels REST et de la gestion du JWT dans `frontend/js/api.js` (alignée sur `docs/CONTRACT.md`, gestion du `401` et résolution dynamique des URLs médias `/assets/...`).

2. **Lecteur vidéo vertical et collecte des interactions (`frontend/js/feed.js`) :**
   - Défilement vertical plein écran avec `IntersectionObserver` : lecture automatique uniquement de la vidéo visible, mise en pause des vidéos hors écran et contrôle global du son.
   - Mesure du **temps de visionnage effectif** (`watch_time` en secondes), excluant les périodes de pause, de chargement (*buffering*) et les changements d'onglet (`visibilitychange`).
   - Transmission conforme à `POST /api/interactions` (UUID unique `crypto.randomUUID()`, horodatage UTC) des **7 types d'événements** du contrat : `view` ($\ge 2\text{ s}$), `skip` ($< 2\text{ s}$), `replay` (boucle complète), `like`, `unlike`, `favorite` et `unfavorite` (avec `watch_time = 0` pour les actions d'état).
   - Affichage des métadonnées et des explications (`reason`) fournies par le moteur de recommandation sans recalcul des scores côté client, avec mise à jour non intrusive du flux et déduplication des vidéos déjà affichées.

3. **Gestion du Cold Start, préférences et navigation (`frontend/js/auth.js`, `frontend/js/pages.js`) :**
   - Sélection des centres d'intérêt lors de l'inscription (`login.html?mode=register`) et mise à jour dans le profil (`profile.html`) via `GET /api/users/me/interests` et `PUT /api/users/me/interests`, synchronisée avec `GET /api/videos/categories`.
   - Implémentation des vues *Explorer* (filtrage par catégorie), *Favoris* (`GET /api/users/me/favorites`) et *Historique* (`GET /api/users/me/history` avec affichage du temps visionné et du `watch_ratio`).

4. **Catalogue de démonstration et médias (`data/demo/videos.csv`, `scripts/download_videos.py`) :**
   - Création du script d'automatisation `scripts/download_videos.py` et constitution du catalogue `data/demo/videos.csv` couvrant **31 catégories** (62 vidéos MP4 courtes `demo_001` à `demo_062`, tags séparés par `|`, durées en secondes, URLs sources et licences vérifiées), prêt pour l'importation SQLite via `scripts/seed_database.py`.

5. **Dashboard visuel et suivi d'évaluation (`frontend/dashboard.html`, `frontend/js/dashboard.js`) :**
   - Réalisation d'un tableau de bord avec **Chart.js** distinguant explicitement trois niveaux :
     - **Activité personnelle** de l'utilisateur connecté (vidéos visionnées, temps cumulé, likes, favoris, ratio moyen et préférences actives) ;
     - **Statistiques globales Online** issues de `GET /api/dashboard/metrics` (KPI d'engagement, évolution journalière et classements des catégories/vidéos) ;
     - **Évaluation scientifique Offline** (KuaiRec Big Matrix), séparée des métriques en ligne et affichée comme indisponible tant que les résultats expérimentaux consolidés ne sont pas intégrés.


## Abderrahmane — Backend FastAPI, persistance SQLite et pipeline collaboratif Online

### Périmètre réalisé

1. **Architecture Backend, base de données et sécurité (`app/`, `scripts/seed_database.py`, `docs/CONTRACT.md`) :**
   - Conception du schéma relationnel SQLite avec SQLAlchemy (`app/database.py`, `app/models.py`) gérant les utilisateurs, le catalogue vidéo (`demo_XXX`), les préférences (*Cold Start*), les états (`like` / `favorite`) et le journal horodaté des événements (`interaction_events` avec déduplication stricte par `event_id` UUID).
   - Implémentation de l'authentification JWT et du hachage sécurisé des mots de passe (`app/security.py`, `app/routes/auth.py`), de la validation stricte des entrées/sorties Pydantic (`app/schemas.py`) et du peuplement automatisé de la base via `scripts/seed_database.py`.
   - Exposition de l'ensemble des routes REST (`app/main.py`, `app/routes/`) : authentification, gestion des préférences, favoris et historique (`users.py`), collecte idempotente des 7 types d'interactions (`interactions.py`), agrégation des métriques temps réel (`dashboard.py`) et service du catalogue/feed dynamique (`videos.py`).

2. **Extraction Online, normalisation et matrices creuses (`src/online_pipeline.py`) :**
   - Mise en place d'une extraction transactionnelle en lecture seule (`?mode=ro`) depuis `scrolitok.db`, filtrant exclusivement les signaux de visionnage (`view`, `skip`, `replay`) des utilisateurs réels de l'application (sans mélange avec les identifiants ou matrices KuaiRec).
   - Recalcul et validation du ratio de visionnage historique (`watch_time / video_duration`), normalisation continue $s = \frac{r}{1 + r} \in [0, 1[$ et agrégation par paire `(user_id, video_id)`.
   - Construction de matrices creuses SciPy alignées (`user_video_matrix.npz` en `float32` et masque `observed_matrix.npz` en `bool`) pour préserver la distinction entre une interaction observée de score nul et une vidéo non vue, accompagnées des tables Parquet et des index NumPy (`user_ids.npy`, `video_ids.npy`) dans `data/online/generations/`.

3. **Entraînement collaboratif Online, configuration Offline et publication atomique (`src/online_pipeline.py`) :**
   - Orchestration de l'entraînement des trois modèles collaboratifs (`UserKNNModel`, `ItemKNNModel`, `MatrixFactorizationModel`) avec vérification des dimensions, des scores finis et de la reproductibilité après sérialisation `.joblib` dans `artifacts/models/online/generations/`.
   - Intégration sécurisée du pont de configuration `artifacts/config/recommendation_config.json` (filtrage des hyperparamètres via `inspect.signature`, contrôle de `ready_for_online` et rejet explicite de toute réutilisation d'artefacts KuaiRec), avec repli automatique sur les constructeurs par défaut.
   - Implémentation d'un déploiement atomique sans interruption de service : écriture dans un répertoire temporaire `.staging-*`, contrôle d'intégrité par empreintes SHA-256 et bascule atomique du pointeur `CURRENT.json` (conservant la génération active précédente en cas d'erreur ou de données insuffisantes), complétée par les commandes CLI (`--inspect`, `--build-matrices`, `--train-models`, `--train-publish`, `--status`).

4. **Automatisation par planificateur et inférence hybride temps réel (`src/online_scheduler.py`, `app/online_predictor.py`, `app/routes/videos.py`) :**
   - Automatisation du réentraînement toutes les **5 minutes** via `APScheduler` au cycle de vie de FastAPI (`lifespan`), protégée par doubles verrous interprocessus `FileLock` (`online_scheduler_leader.lock` et `online_training.lock`) et conditionnée à un seuil d'au moins **5 nouvelles interactions valides** (`check_retrain_needed()`).
   - Développement de `OnlinePredictor` (`app/online_predictor.py`) : chargement *thread-safe* en mémoire de la génération référencée par `CURRENT.json`, rechargement à chaud lors d'une nouvelle publication, gestion transparente du *cold-start* et injection des `collaborative_scores` dans `recommend_feed()` (`app/routes/videos.py`).
   - Validation complète par les suites de tests automatisés (`tests/test_api.py`, `tests/test_online_pipeline.py`, `tests/test_online_predictor.py`).