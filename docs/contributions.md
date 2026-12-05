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

## Douae — Pipeline Data Science Offline, préparation des données, optimisation et évaluation scientifique

### Périmètre réalisé

1. **Analyse exploratoire et diagnostic du dataset (`src/eda.py`, `results/figures/`, `results/metrics/eda_stats.json`) :**
   - Analyse approfondie du dataset **KuaiRec Big Matrix**, composé de 12 530 806 interactions implicites, 7 176 utilisateurs, 10 728 vidéos et 31 tags utilisés pour la représentation des contenus.
   - Étude de la qualité des données : recherche des valeurs manquantes, identifiants invalides, anomalies temporelles, durées négatives et valeurs non finies. Conservation de la totalité des interactions après validation.
   - Analyse statistique du comportement de visionnage (`watch_ratio`), identification de 4 237 441 interactions présentant un ratio supérieur à 1 et de 240 151 interactions de ratio nul.
   - Analyse de la sparsité globale de la matrice User-Item (86,62 %), identification de 10 300 969 couples utilisateur-vidéo uniques et de 2 229 837 interactions supplémentaires sur des couples répétés.
   - Génération des visualisations statistiques relatives à la distribution du watch ratio, à l'activité des utilisateurs, à la popularité des vidéos et à la densité matricielle.

2. **Preprocessing et structuration des données (`src/preprocessing.py`, `src/config.py`) :**
   - Mise en place d'un pipeline de nettoyage, de validation et de standardisation des types de données : identifiants numériques, durées en `float32` et timestamps normalisés en UTC.
   - Exploitation des trois sources `big_matrix.csv`, `item_categories.csv` et `kuairec_caption_category.csv`, reliées logiquement par l'identifiant `video_id`.
   - Construction des descriptions textuelles à partir de `caption`, `manual_cover_text` et `topic_tag`, ainsi que préparation des catégories et tags nécessaires au modèle Content-Based.
   - Séparation des données préparées en deux tables Parquet : `interactions.parquet` pour les comportements utilisateurs et `items.parquet` pour les métadonnées vidéo, évitant la duplication des descriptions dans les millions de lignes d'interactions.
   - Centralisation des chemins, constantes et paramètres communs du pipeline Offline dans `src/config.py`.

3. **Transformation du feedback implicite et découpage chronologique (`src/split_data.py`) :**
   - Transformation du ratio de visionnage en score continu normalisé selon la formule **s = r / (1 + r)**, permettant de conserver l'ordre des préférences tout en réduisant l'influence des valeurs extrêmes.
   - Réalisation d'un split chronologique global **80 % Train / 10 % Validation / 10 % Test**, afin de respecter la temporalité des comportements et d'éviter les fuites d'informations.
   - Constitution des trois ensembles : 10 024 645 interactions pour Train, 1 253 079 pour Validation et 1 253 082 pour Test.
   - Définition d'un seuil de pertinence à partir du troisième quartile (Q3) des scores du Train : **0,5421081185340881**.
   - Création de la colonne booléenne `is_positive`, distinguant les interactions fortement engageantes des autres interactions, avec application du même seuil sur les trois ensembles.
   - Sauvegarde des données dans `train.parquet`, `validation.parquet` et `test.parquet`.

4. **Construction des matrices creuses et représentation User-Item (`src/build_matrix.py`) :**
   - Agrégation par moyenne des interactions répétées pour chaque couple `(user_id, video_id)` dans la matrice de référence.
   - Construction d'une matrice User-Item de dimensions **7 176 × 9 072**, représentant 65 100 672 cellules possibles, dont 8 516 046 couples observés et 56 584 626 couples inconnus.
   - Utilisation du format CSR (*Compressed Sparse Row*) de SciPy pour optimiser le stockage et les opérations matricielles, avec une sparsité finale du Train de 86,92 %.
   - Production de deux matrices alignées : `train_matrix.npz` pour les scores continus et `train_observed.npz` pour le masque d'observation booléen.
   - Préservation de la distinction entre les 80 846 couples réellement observés de score nul et les interactions inconnues.
   - Génération des mappings `user_ids.npy` et `video_ids.npy`, garantissant la cohérence des indices matriciels entre les différents algorithmes.

5. **Développement des modèles de référence Baseline et Recent Popularity :**
   - Implémentation du modèle non personnalisé `PopularityModel` (`src/models/baseline.py`), fondé sur la moyenne historique des scores d'engagement de chaque vidéo après agrégation des interactions répétées.
   - Développement d'un second modèle de référence, `RecentPopularityModel`, fondé sur la fréquence des interactions récentes dans une fenêtre temporelle calculée relativement au dernier timestamp du Train.
   - Comparaison expérimentale des fenêtres de popularité de 7, 3 et 1 jour sur Validation.
   - Sélection de la fenêtre de **24 heures**, obtenant un NDCG@10 de 0,110685214, contre 0,072317 pour les fenêtres de 3 et 7 jours.
   - Mise en évidence de l'importance de la récence pour les recommandations de vidéos courtes et intégration de Recent Popularity comme composante du modèle Hybrid.

6. **Amélioration et optimisation des modèles collaboratifs (`src/optimize.py`, `src/models/`, `tests/test_collaborative_improvements.py`) :**
   - Analyse des faibles performances initiales des modèles collaboratifs développés par Farah et contribution à leur amélioration méthodologique.
   - Introduction du lissage des scores de référence (`fallback_shrinkage`) et de la régularisation des prédictions fondées sur les voisins (`neighbor_shrinkage`).
   - Intégration d'une pondération temporelle exponentielle selon une demi-vie, permettant de privilégier les interactions récentes sans supprimer complètement les comportements anciens.
   - Recherche structurée des hyperparamètres en deux phases, avec sept configurations évaluées par modèle collaboratif, soit 21 configurations au total, sélectionnées exclusivement sur Validation selon NDCG@10.
   - Sélection des paramètres finaux :
     - User-KNN : 50 voisins, lissage de 20, régularisation des voisins de 2 et demi-vie de 1 jour.
     - Item-KNN : 10 voisins, lissage de 20, régularisation des voisins de 2 et demi-vie de 1 jour.
     - ALS : 32 facteurs latents, 10 itérations, régularisation de 1,0 et demi-vie de 1 jour.
   - Amélioration des performances NDCG@10 sur Validation :
     - User-KNN : de 0,000014 à 0,037396.
     - Item-KNN : de 0,004057 à 0,025187.
     - ALS : de 0,003525 à 0,067534.
   - Validation des améliorations collaboratives par une suite de 18 tests automatisés dédiés.

7. **Entraînement centralisé et protocole d'évaluation scientifique (`src/train.py`, `src/evaluation.py`) :**
   - Mise en place d'une orchestration commune de l'entraînement des sept modèles : Baseline, Recent Popularity, User-KNN, Item-KNN, ALS, Content-Based et Hybrid.
   - Exploitation d'une interface commune (`fit`, `score`, `save`, `load`) et sauvegarde des modèles entraînés au format `.joblib` dans `artifacts/models/`.
   - Définition d'un protocole d'évaluation Top-K homogène, excluant les vidéos déjà observées dans Train et utilisant un catalogue de référence commun de 9 072 vidéos.
   - Construction de la vérité terrain à partir des interactions positives de Validation et Test, avec filtrage des couples utilisateur-vidéo non éligibles.
   - Calcul des métriques **Precision@K, Recall@K, NDCG@K, F1@K et Coverage@K**, pour K ∈ {5, 10, 20, 50}, complété par MAE, RMSE lorsque disponibles, temps d'entraînement et temps d'inférence.
   - Évaluation sur 6 715 utilisateurs éligibles en Validation et 6 805 utilisateurs en Test.
   - Sélection de NDCG@10 comme critère principal d'optimisation, tenant compte à la fois de la pertinence et de la position des vidéos dans le classement.

8. **Consolidation des résultats et analyse comparative (`src/import_optimization_results.py`, `src/compare_models.py`, `src/plot_results.py`) :**
   - Développement d'un mécanisme de récupération des métriques déjà calculées pendant l'optimisation, avec contrôle de la concordance des hyperparamètres et du protocole, évitant les recalculs coûteux.
   - Génération des tableaux comparatifs CSV et JSON pour Validation et Test, ainsi que des graphiques de performance, de couverture et de coût computationnel.
   - Consolidation des résultats définitifs des sept modèles :
     - Meilleur modèle sur Validation : Hybrid, avec NDCG@10 = **0,133955018**.
     - Meilleur modèle sur Test : User-KNN, avec NDCG@10 = **0,031028657**.
     - NDCG@10 de Hybrid sur Test : **0,018554495**.
   - Analyse critique de la diminution des performances entre Validation et Test, notamment pour les modèles sensibles à la popularité temporelle.
   - Conservation du Test comme ensemble indépendant d'évaluation finale, sans nouvelle optimisation fondée sur ses résultats.

9. **Finalisation du transfert Offline → Online (`src/export_config.py`, `artifacts/config/recommendation_config.json`) :**
   - Construction et exportation d'une configuration finale regroupant les hyperparamètres optimisés des sept modèles, leurs métriques Validation et Test, la normalisation et les pondérations Hybrid.
   - Sélection de Hybrid sur Validation exclusivement, tout en conservant séparément les résultats du meilleur modèle observé sur Test.
   - Activation de `ready_for_online` après vérification de la complétude des résultats et de la cohérence des paramètres.
   - Définition d'une politique interdisant la réutilisation directe des identifiants, matrices et facteurs latents de KuaiRec dans l'application.
   - Préparation du transfert des hyperparamètres vers le pipeline Online d'Abderrahmane, avec obligation de les revalider sur les interactions réelles.
   - Publication finale du code, des métriques, des graphiques et de la configuration sur GitHub, sans inclusion des datasets ni des modèles volumineux.

---

## Farah — Filtrage collaboratif User-KNN, Item-KNN et factorisation matricielle ALS

### Périmètre réalisé

1. **Développement du modèle User-Based Collaborative Filtering (`src/models/user_knn.py`) :**
   - Implémentation de la classe `UserKNNModel`, exploitant les comportements historiques des utilisateurs afin d'identifier des profils présentant des préférences similaires.
   - Représentation de chaque utilisateur par son vecteur d'interactions dans la matrice User-Item, constitué des scores continus issus du feedback implicite.
   - Calcul de la similarité cosinus entre profils utilisateurs et sélection des K utilisateurs les plus similaires à l'utilisateur cible.
   - Prédiction des scores des vidéos candidates par agrégation pondérée des préférences des utilisateurs voisins, puis classement des recommandations.
   - Exploitation des matrices creuses SciPy et gestion des cas où aucun voisin suffisamment pertinent n'est disponible, avec mécanisme de repli vers un score de référence.
   - Mise à disposition des méthodes d'entraînement, de prédiction, de recommandation, de sérialisation et de chargement du modèle.
   - Paramètre final retenu après optimisation collaborative : **K = 50 voisins**.

2. **Développement du modèle Item-Based Collaborative Filtering (`src/models/item_knn.py`) :**
   - Implémentation de la classe `ItemKNNModel`, exploitant les similarités comportementales entre vidéos à partir des interactions des utilisateurs.
   - Représentation des vidéos par les colonnes de la matrice User-Item et calcul des similarités cosinus entre leurs profils d'interactions.
   - Identification, pour chaque vidéo candidate, des vidéos similaires présentes dans l'historique de l'utilisateur cible.
   - Prédiction des préférences par combinaison pondérée des scores historiques et des similarités entre vidéos.
   - Gestion des interactions inconnues, des voisinages insuffisants et des mécanismes de repli.
   - Distinction entre la similarité collaborative, fondée sur les comportements utilisateurs, et la similarité Content-Based, fondée sur les caractéristiques des vidéos.
   - Paramètre final retenu après optimisation collaborative : **K = 10 voisins**.

3. **Développement de la factorisation matricielle ALS (`src/models/matrix_factorization.py`) :**
   - Implémentation de la classe `MatrixFactorizationModel` selon une approche **Alternating Least Squares (ALS)** adaptée à la régression des scores continus dérivés du feedback implicite.
   - Décomposition de la matrice User-Item creuse en deux matrices de facteurs latents : une matrice P représentant les utilisateurs et une matrice Q représentant les vidéos.
   - Apprentissage de représentations latentes permettant de capturer des préférences et caractéristiques cachées à partir des interactions observées.
   - Optimisation alternée des facteurs utilisateurs et vidéos par résolution de problèmes de moindres carrés régularisés : fixation de Q pour optimiser P, puis fixation de P pour optimiser Q.
   - Prédiction d'un score à partir de la moyenne globale et du produit scalaire des vecteurs latents de l'utilisateur et de la vidéo.
   - Prise en compte des couples réellement observés, sans assimiler systématiquement les interactions inconnues à des préférences négatives.
   - Paramètres finaux retenus : 32 facteurs latents, 10 itérations, régularisation de 1,0 et demi-vie temporelle de 1 jour.
   - Dimensions finales des représentations Offline : **P = 7 176 × 32** et **Q = 9 072 × 32**.

4. **Recherche d'hyperparamètres et amélioration des performances collaboratives :**
   - Définition des paramètres configurables des trois modèles, notamment le nombre de voisins, la dimension des facteurs latents, le nombre d'itérations et la régularisation.
   - Contribution à la stratégie initiale de recherche d'hyperparamètres selon une approche Grid Search fondée sur NDCG@10.
   - Collaboration avec Douae pour la correction des mécanismes de prédiction, l'intégration du lissage, la régularisation des voisins et la pondération temporelle des interactions.
   - Étude de plusieurs valeurs de K pour User-KNN et Item-KNN : 10, 30 et 50 voisins.
   - Obtention, après les optimisations réalisées en collaboration avec Douae, des performances suivantes :

   | Modèle | NDCG@10 Validation | NDCG@10 Test |
   |---|---:|---:|
   | User-KNN | 0,037396 | 0,031029 |
   | Item-KNN | 0,025187 | 0,016892 |
   | ALS | 0,067534 | 0,030931 |

   - Identification d'ALS comme meilleur modèle collaboratif sur Validation et de User-KNN comme meilleur modèle global selon NDCG@10 sur Test.

5. **Compatibilité Offline, Online et Hybrid :**
   - Conception des modèles collaboratifs selon une interface commune permettant leur entraînement sur différentes sources d'interactions.
   - Prise en charge des données historiques KuaiRec dans le pipeline Offline et des interactions réelles SQLite préparées par le pipeline Online.
   - Adaptation des sorties collaboratives au format `collaborative_scores`, facilitant leur exploitation par le moteur Hybrid et le moteur dynamique d'Abdelhadi.
   - Gestion des situations de Cold Start et des identifiants inconnus à travers les mécanismes de repli des modèles.
   - Compatibilité avec le système de sauvegarde et de rechargement des modèles `.joblib` utilisé par le pipeline centralisé et le système de publication Online.
   - Séparation stricte des représentations apprises Offline et Online : les facteurs latents et similarités Online doivent être recalculés à partir des interactions des utilisateurs réels de ScroliTok.

6. **Tests unitaires et validation fonctionnelle (`tests/test_knn.py`, `tests/test_factorization.py`) :**
   - Mise en place de tests unitaires portant sur la construction des modèles, les calculs de similarité, les prédictions, les recommandations, les cas limites et les mécanismes de repli.
   - Vérification de la compatibilité des dimensions, de la gestion des données creuses et de la cohérence des scores générés.
   - Validation de la persistance des modèles par les opérations de sauvegarde et de chargement.
   - Contribution au passage des tests collaboratifs et à la préparation de leur intégration dans le pipeline d'entraînement Online.

---

## Abdelhadi — Content-Based Filtering, modèle Hybrid et moteur dynamique de recommandation

### Périmètre réalisé

1. **Représentation vectorielle des vidéos et Content-Based Filtering (`src/models/content_based.py`) :**
   - Implémentation de la classe `ContentBasedModel`, permettant de recommander des vidéos à partir de leurs caractéristiques intrinsèques et des préférences individuelles des utilisateurs.
   - Exploitation des métadonnées préparées dans `items.parquet`, comprenant les catégories, les tags et les descriptions textuelles des vidéos.
   - Transformation des catégories et tags en vecteurs numériques par **Multi-Hot Encoding**, permettant de représenter simultanément plusieurs caractéristiques pour une même vidéo.
   - Vectorisation des descriptions par **TF-IDF**, avec construction d'un vocabulaire commun et utilisation de n-grammes de caractères adaptés aux descriptions chinoises de KuaiRec, sans traduction préalable systématique.
   - Normalisation des deux blocs de caractéristiques et concaténation pondérée des vecteurs catégoriels et textuels.
   - Étude initiale d'une représentation combinant 60 % de caractéristiques catégorielles et 40 % de caractéristiques textuelles, avec application de la racine carrée des coefficients avant concaténation des blocs normalisés.
   - Construction d'un espace vectoriel commun garantissant des dimensions compatibles pour le calcul des similarités cosinus entre les vidéos et les profils utilisateurs.

2. **Construction du profil utilisateur et personnalisation Content-Based :**
   - Construction d'un vecteur de préférences utilisateur à partir des représentations des vidéos présentes dans son historique.
   - Pondération des caractéristiques par les scores d'engagement, permettant aux vidéos fortement appréciées d'exercer une influence plus importante sur le profil.
   - Exploitation des interactions positives (`is_positive`) dans la configuration optimisée, afin de concentrer la représentation utilisateur sur les comportements les plus engageants.
   - Prise en compte de la récence dans la construction des profils, avec une demi-vie temporelle retenue de 1 jour.
   - Calcul de la similarité cosinus entre le profil utilisateur et les vecteurs des vidéos candidates, puis classement selon les scores obtenus.
   - Optimisation des paramètres Content-Based sur Validation et obtention d'un NDCG@10 de **0,003979369**, contre environ 0,001256 pour la configuration initiale.
   - Obtention d'une Coverage@10 de 31,56 % sur Validation et de 32,11 % sur Test, correspondant à la meilleure couverture du catalogue parmi les sept modèles évalués.

3. **Conception du système hybride pondéré (`src/models/hybrid.py`) :**
   - Implémentation de la classe `HybridModel`, combinant les approches collaboratives, Content-Based et popularité récente dans un modèle de recommandation unifié.
   - Intégration de cinq sous-modèles : User-KNN, Item-KNN, Matrix Factorization ALS, Content-Based et Recent Popularity.
   - Calcul des scores de chaque sous-modèle sur un ensemble commun de vidéos candidates.
   - Application d'une normalisation **Min-Max** indépendante aux scores des sous-modèles afin de rendre leurs échelles compatibles avant fusion.
   - Combinaison pondérée des scores normalisés selon la formule :

     Score Hybrid = w₁ × User-KNN + w₂ × Item-KNN + w₃ × ALS + w₄ × Content-Based + w₅ × Recent Popularity.

   - Contrôle des pondérations, de leur positivité ou nullité et de leur normalisation, avec une somme totale égale à 1.
   - Gestion des scores constants, des utilisateurs inconnus et des situations dans lesquelles les prédictions personnalisées sont indisponibles.
   - Intégration des sous-modèles déjà entraînés sans réentraînement redondant lors de la construction du modèle Hybrid.

4. **Optimisation Content-Based et Hybrid (`src/optimize_content_hybrid.py`) :**
   - Mise en place d'une procédure de recherche des configurations de représentation Content-Based et des pondérations Hybrid, fondée exclusivement sur les performances obtenues sur Validation.
   - Évaluation de neuf configurations Hybrid combinant différentes proportions de filtrage collaboratif, de Content-Based et de popularité récente, dont une configuration de référence utilisant uniquement Recent Popularity.
   - Optimisation computationnelle du processus par réutilisation des prédictions normalisées des sous-modèles pour chaque utilisateur entre les différentes configurations, en collaboration avec l'équipe.
   - Sélection des meilleures pondérations :

   | Sous-modèle | Pondération optimale |
   |---|---:|
   | Recent Popularity | 50 % |
   | Content-Based | 25 % |
   | User-KNN | 8,333 % |
   | Item-KNN | 8,333 % |
   | Matrix Factorization ALS | 8,333 % |

   - Obtention d'un NDCG@10 de **0,133955018 sur Validation**, représentant une amélioration relative de 21,02 % par rapport à Recent Popularity.
   - Réalisation de la campagne finale d'optimisation Hybrid en environ 59 minutes et 25 secondes, avec calcul des prédictions des sous-modèles une seule fois par utilisateur éligible.
   - Sauvegarde des configurations, métriques et poids optimaux dans `optimization_content_based.json` et `optimization_hybrid.json`, ainsi que des modèles `.joblib`.
   - Conservation des pondérations sélectionnées sur Validation lors de l'évaluation indépendante sur Test, où Hybrid obtient un NDCG@10 de 0,018554495.

5. **Développement du moteur dynamique de recommandation Online (`app/recommender.py`) :**
   - Développement de la fonction centrale `recommend_feed()`, chargée de produire un flux personnalisé à partir des informations disponibles sur chaque utilisateur.
   - Exploitation des centres d'intérêt, des métadonnées du catalogue, de l'historique de visionnage et des signaux d'engagement enregistrés dans l'application.
   - Gestion du Cold Start utilisateur à partir des catégories sélectionnées lors de l'inscription, permettant de proposer des recommandations avant la constitution d'un historique suffisant.
   - Construction et adaptation progressive du profil de préférences selon les comportements réels de l'utilisateur, notamment le temps de visionnage et les interactions d'engagement.
   - Intégration des prédictions collaboratives via `collaborative_scores`, fournies par le pipeline Online d'Abderrahmane lorsque des modèles entraînés sont disponibles.
   - Classement et réordonnancement dynamique des vidéos candidates en combinant les informations de préférence disponibles, avec des mécanismes de repli lorsque certains signaux sont absents.
   - Production de recommandations accompagnées d'explications (`reason`), exploitables directement par le Frontend sans recalcul des scores côté client.

6. **Articulation entre recommandation dynamique et apprentissage Online :**
   - Distinction entre la personnalisation immédiate du feed à partir des interactions disponibles et le réentraînement périodique des modèles collaboratifs.
   - Utilisation du catalogue réel de démonstration (`demo_XXX`) et des utilisateurs enregistrés dans ScroliTok, indépendamment des identifiants de KuaiRec.
   - Préparation de la compatibilité avec le service `OnlinePredictor`, développé par Abderrahmane, pour l'exploitation des nouvelles générations de modèles collaboratifs.
   - Exploitation de la configuration Offline optimisée comme référence méthodologique pour l'intégration Online, avec nécessité de revalidation des paramètres sur les données réelles.
   - Maintien d'un fonctionnement basé sur les intérêts et le contenu lorsque les données collaboratives sont insuffisantes.

7. **Tests et validation du moteur de recommandation (`tests/test_recommender.py`) :**
   - Mise en place de tests automatisés portant sur la représentation vectorielle, la normalisation, la fusion Hybrid, la génération de recommandations et la gestion des cas limites.
   - Vérification de la cohérence des scores, des pondérations et des mécanismes de repli, notamment en situation de Cold Start.
   - Validation des interfaces entre le moteur de recommandation, les modèles collaboratifs et le catalogue vidéo.
   - Validation initiale de **33 tests unitaires réussis** sur les composants Content-Based, Hybrid et moteur dynamique.
   - Publication des implémentations et scripts d'optimisation dans le dépôt GitHub commun pour leur intégration dans l'application ScroliTok.