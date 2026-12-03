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