"""
ScroliTok - Dynamic Recommendation Engine
Responsable : Abdelhadi Amiri

Moteur de recommandation du catalogue reel.
Reutilisation methodologique de KuaiRec : TF-IDF, cosinus,
normalisation du watch ratio. Identifiants et donnees independants.
"""

import hashlib
import math

from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# ==========================================
# 1. CONFIGURATION
# ==========================================

RECENCY_HALF_LIFE = 7.0
REPETITION_HALF_LIFE = 2.0

EXPLORATION_RATE = 0.20
RECENT_VIDEO_MINUTES = 30

CATEGORY_WEIGHT = 0.30
TAG_WEIGHT = 0.15

# Parametres initiaux, a valider sur les donnees Online.
CONTENT_BLEND = 0.30
CONTENT_CONFIDENCE = 3.0
CONTENT_MAX_FEATURES = 4096

# Hybrid Online: valeurs initiales, non optimisees sur KuaiRec.
# Aucun modele collaboratif n'est reimplemente ici.
ONLINE_TREND_MAX_WEIGHT = 0.15
ONLINE_CF_MAX_WEIGHT = 0.35
ONLINE_CF_MIN_HISTORY = 3
ONLINE_CF_FULL_HISTORY = 10
ONLINE_CF_MODEL_WEIGHTS = {
    "user_knn": 1.0,
    "item_knn": 1.0,
    "matrix_factorization": 1.0,
}

EVENT_WEIGHTS = {
    "skip": -1.5,
    "like": 3.0,
    "favorite": 4.0,
    "replay": 2.5,
}

SUPPORTED_EVENTS = {
    "view",
    "skip",
    "like",
    "unlike",
    "favorite",
    "unfavorite",
    "replay",
}


# ==========================================
# 2. FONCTIONS UTILITAIRES
# ==========================================

def _normalize_text(value):

    return str(value or "").strip().casefold()


def _extract_tags(value):

    if isinstance(value, str):
        value = value.split("|")

    if not isinstance(value, (list, tuple, set)):
        return []

    return sorted({
        _normalize_text(tag)
        for tag in value
        if _normalize_text(tag)
    })


def _safe_float(value, default=0.0):

    try:
        number = float(value)

        return number if math.isfinite(number) else default

    except (TypeError, ValueError):
        return default


def _parse_timestamp(value):

    try:

        if isinstance(value, datetime):
            timestamp = value

        else:
            timestamp = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(
                tzinfo=timezone.utc
            )

        return timestamp.astimezone(timezone.utc)

    except (TypeError, ValueError, OverflowError):
        return None


def _age_days(timestamp, now):

    return max(
        0.0,
        (now - timestamp).total_seconds() / 86400.0
    )


def _time_decay(timestamp, now, half_life):

    age = _age_days(timestamp, now)

    return 0.5 ** (age / half_life)


def _stable_tiebreak(user_id, video_id):

    value = f"42:{user_id}:{video_id}"

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


# ==========================================
# 3. ANALYSE DU TEMPS DE VISIONNAGE
# ==========================================

def _watch_weight(interaction, video):

    watch_time = _safe_float(
        interaction.get("watch_time"),
        default=-1.0,
    )

    duration = _safe_float(
        interaction.get("video_duration")
    )

    if duration <= 0:

        duration = _safe_float(
            video.get("duration_seconds", video.get("duration"))
        )

    if duration > 0 and watch_time >= 0:

        watch_ratio = watch_time / duration

    else:

        watch_ratio = _safe_float(
            interaction.get("watch_ratio"),
            default=-1.0,
        )

    if watch_ratio < 0:
        return 0.0

    # Meme normalisation que dans le pipeline KuaiRec.
    normalized_score = watch_ratio / (1.0 + watch_ratio)

    # Conversion en signal comportemental signe.
    # Ce coefficient Online est heuristique, pas optimise sur KuaiRec.
    return 6.0 * normalized_score - 1.0


# ==========================================
# 4. PREPARATION DU CATALOGUE
# ==========================================

def _prepare_catalogue(catalogue):

    videos = {}

    for video in catalogue:

        video_id = str(
            video.get("video_id") or ""
        ).strip()

        if not video_id:
            continue

        videos[video_id] = {
            **video,
            "video_id": video_id,
            "category": _normalize_text(
                video.get("category")
            ),
            "tags": _extract_tags(
                video.get("tags")
            ),
        }

    return videos


# ==========================================
# 5. PREPARATION DES INTERACTIONS
# ==========================================

def _prepare_interactions(
    user_id,
    interactions,
    videos,
):

    events = []

    seen_event_ids = set()

    for event in interactions:

        # Le backend doit fournir les interactions
        # de l'utilisateur authentifie.
        # Verification supplementaire si user_id existe.

        event_user = event.get("user_id")

        if (
            event_user is not None
            and str(event_user) != str(user_id)
        ):
            continue

        video_id = str(
            event.get("video_id") or ""
        )

        if video_id not in videos:
            continue

        event_type = _normalize_text(
            event.get("event_type")
        )

        if event_type not in SUPPORTED_EVENTS:
            continue

        timestamp = _parse_timestamp(
            event.get("timestamp")
        )

        if timestamp is None:
            continue

        event_id = event.get("event_id")

        # Eviter de compter deux fois un meme evenement.
        if event_id:

            event_id = str(event_id)

            if event_id in seen_event_ids:
                continue

            seen_event_ids.add(event_id)

        events.append({
            **event,
            "video_id": video_id,
            "event_type": event_type,
            "timestamp": timestamp,
        })

    # Important pour like/unlike et favorite/unfavorite.
    events.sort(
        key=lambda event: event["timestamp"]
    )

    return events


# ==========================================
# 6. MISE A JOUR DU PROFIL
# ==========================================

def _update_preferences(
    video,
    weight,
    category_preferences,
    tag_preferences,
    content_score=0.0,
):

    category = video["category"]

    tags = video["tags"]

    if category:
        category_preferences[category] += weight

    if tags:

        # Eviter de favoriser artificiellement les
        # videos possedant beaucoup de tags.

        tag_weight = weight / math.sqrt(len(tags))

        for tag in tags:
            tag_preferences[tag] += tag_weight


# ==========================================
# 7. CONSTRUCTION DU PROFIL DYNAMIQUE
# ==========================================

def _build_user_profile(
    videos,
    events,
    interests,
    now,
    recency_half_life_days=RECENCY_HALF_LIFE,
):

    category_preferences = defaultdict(float)
    tag_preferences = defaultdict(float)

    exposure = defaultdict(float)
    last_seen = {}
    item_preferences = defaultdict(float)

    like_states = {}
    favorite_states = {}

    # --------------------------------------
    # A. Centres d'interet declares
    # --------------------------------------

    for interest in {
        _normalize_text(value)
        for value in interests
        if _normalize_text(value)
    }:

        category_preferences[interest] += 1.5

    # --------------------------------------
    # B. Interactions comportementales
    # --------------------------------------

    for event in events:

        video_id = event["video_id"]
        video = videos[video_id]

        event_type = event["event_type"]
        timestamp = event["timestamp"]

        # Les likes et favoris representent des etats,
        # et non une accumulation infinie.

        if event_type == "like":

            like_states[video_id] = timestamp
            continue

        if event_type == "unlike":

            like_states.pop(video_id, None)
            continue

        if event_type == "favorite":

            favorite_states[video_id] = timestamp
            continue

        if event_type == "unfavorite":

            favorite_states.pop(video_id, None)
            continue

        # ----------------------------------
        # Visionnage, skip et replay
        # ----------------------------------

        if event_type == "view":

            weight = _watch_weight(event, video)

        else:

            weight = EVENT_WEIGHTS.get(
                event_type,
                0.0,
            )

        decay = _time_decay(
            timestamp,
            now,
            recency_half_life_days,
        )

        item_preferences[video_id] += weight * decay

        _update_preferences(
            video,
            weight * decay,
            category_preferences,
            tag_preferences,
        )

        # ----------------------------------
        # Historique des expositions
        # ----------------------------------

        exposure[video_id] += _time_decay(
            timestamp,
            now,
            REPETITION_HALF_LIFE,
        )

        last_seen[video_id] = timestamp

    # --------------------------------------
    # C. Likes encore actifs
    # --------------------------------------

    for video_id, timestamp in like_states.items():

        weight = (
            EVENT_WEIGHTS["like"]
            * _time_decay(
                timestamp,
                now,
                recency_half_life_days,
            )
        )

        item_preferences[video_id] += weight

        _update_preferences(
            videos[video_id],
            weight,
            category_preferences,
            tag_preferences,
        )

    # --------------------------------------
    # D. Favoris encore actifs
    # --------------------------------------

    for video_id, timestamp in favorite_states.items():

        weight = (
            EVENT_WEIGHTS["favorite"]
            * _time_decay(
                timestamp,
                now,
                recency_half_life_days,
            )
        )

        item_preferences[video_id] += weight

        _update_preferences(
            videos[video_id],
            weight,
            category_preferences,
            tag_preferences,
        )

    return (
        category_preferences,
        tag_preferences,
        exposure,
        last_seen,
        item_preferences,
    )


# ==========================================
# CONTENT-BASED ONLINE : TF-IDF + COSINUS
# ==========================================

@lru_cache(maxsize=4)
def _fit_catalogue_vectors(signature):
    """Cache des vecteurs publics du catalogue, jamais des profils users."""
    documents = [text for _, text in signature]
    if not any(documents):
        return None

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        max_features=CONTENT_MAX_FEATURES,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    return vectorizer.fit_transform(documents).tocsr()


def _content_scores(videos, item_preferences):
    """Affinite cosinus signee, attenuee si peu de preuves recentes."""
    signature = tuple(
        (
            video_id,
            " ".join(filter(None, (
                _normalize_text(video.get("title")),
                _normalize_text(video.get("description")),
                video["category"],
                " ".join(video["tags"]),
            ))),
        )
        for video_id, video in sorted(videos.items())
    )
    if not signature:
        return {}

    weights = np.array([
        item_preferences.get(video_id, 0.0)
        for video_id, _ in signature
    ], dtype=np.float64)

    if not np.any(weights):
        return {}

    matrix = _fit_catalogue_vectors(signature)
    if matrix is None:
        return {}

    # Somme des vecteurs ponderee par les signaux reels et leur recence.
    profile = np.asarray(matrix.T @ weights).ravel()
    norm = float(np.linalg.norm(profile))
    if norm <= 1e-12:
        return {}

    # Les vecteurs items sont deja normalises L2 par TF-IDF.
    # La confiance conserve l'effet de la recence meme avec un seul item.
    cosine = np.asarray(matrix @ (profile / norm)).ravel()
    confidence = norm / (norm + CONTENT_CONFIDENCE)
    scores = np.clip(cosine * confidence, -1.0, 1.0)

    return {
        video_id: float(score)
        for (video_id, _), score in zip(signature, scores)
        if score != 0.0
    }


# ==========================================
# 8. CALCUL DU SCORE PERSONNALISE
# ==========================================

def _score_video(
    video,
    category_preferences,
    tag_preferences,
    exposure,
    content_score=None,
):

    video_id = video["video_id"]

    category = video["category"]

    tags = video["tags"]

    # --------------------------------------
    # A. Affinite avec la categorie
    # --------------------------------------

    category_score = math.tanh(
        category_preferences.get(category, 0.0)
        / 3.0
    )

    # --------------------------------------
    # B. Affinite avec les tags
    # --------------------------------------

    if tags:

        tag_score = sum(
            math.tanh(
                tag_preferences.get(tag, 0.0) / 3.0
            )
            for tag in tags
        ) / len(tags)

    else:

        tag_score = 0.0

    # --------------------------------------
    # C. Penalisation des repetitions
    # --------------------------------------

    repetition_penalty = min(
        0.45,
        0.12 * exposure.get(video_id, 0.0),
    )

    # --------------------------------------
    # D. Score final
    # --------------------------------------

    affinity = (
        CATEGORY_WEIGHT * category_score
        + TAG_WEIGHT * tag_score
    )

    if content_score is not None:
        affinity = (
            (1.0 - CONTENT_BLEND) * affinity
            + CONTENT_BLEND * (CATEGORY_WEIGHT + TAG_WEIGHT) * content_score
        )

    score = 0.50 + affinity - repetition_penalty

    return max(0.0, min(1.0, score))


# ==========================================
# 9. EXPLICATION DES RECOMMANDATIONS
# ==========================================

def _recommendation_reason(
    video,
    category_preferences,
    tag_preferences,
    content_score=0.0,
):

    category = video["category"]

    if category_preferences.get(category, 0.0) > 0:

        return f"Correspond a vos interets : {category}"

    matching_tags = [
        tag
        for tag in video["tags"]
        if tag_preferences.get(tag, 0.0) > 0
    ]

    if matching_tags:

        return (
            "Similaire aux contenus apprecies : "
            + ", ".join(matching_tags[:3])
        )

    if content_score > 0.05:
        return "Similaire au contenu des videos appreciees"

    if not category_preferences and not tag_preferences:

        return "Decouverte de nouveaux contenus"

    return "Suggestion complementaire"


# ==========================================
# 10. DIVERSIFICATION DU FLUX
# ==========================================

def _rerank(candidates, limit):

    remaining = list(candidates)

    feed = []

    exploration_interval = max(
        1,
        round(1.0 / EXPLORATION_RATE),
    )

    while remaining and len(feed) < limit:

        recent_categories = [
            video["category"]
            for video in feed[-4:]
        ]

        # Prioriser les videos non visionnees recemment.
        pool = [
            video
            for video in remaining
            if not video["recently_seen"]
        ]

        # Si le catalogue est presque epuise,
        # autoriser les anciennes videos.
        if not pool:
            pool = remaining

        def ranking_key(video):

            repetition = recent_categories.count(
                video["category"]
            )

            adjusted_score = (
                video["score"]
                - 0.025 * repetition
            )

            return (
                adjusted_score,
                video["tiebreak"],
            )

        best = max(
            pool,
            key=ranking_key,
        )

        exploration = False

        # Une opportunite d'exploration toutes
        # les cinq recommandations.
        if (
            (len(feed) + 1)
            % exploration_interval == 0
        ):

            alternatives = [

                video

                for video in pool

                if video["category"]
                and video["category"]
                not in recent_categories
                and video["score"]
                >= best["score"] - 0.25

            ]

            if alternatives:

                best = max(
                    alternatives,
                    key=ranking_key,
                )

                exploration = True

        selected = dict(best)

        if exploration:

            selected["reason"] = (
                "Decouverte d'une categorie differente"
            )

        feed.append(selected)

        remaining.remove(best)

    return [
        {
            "video_id": video["video_id"],
            "score": round(video["score"], 6),
            "reason": video["reason"],
        }
        for video in feed
    ]


# ==========================================
# HYBRID ONLINE : COMBINAISON DES MODELES DE FARAH
# ==========================================

def _combine_collaborative_scores(videos, collaborative_scores):
    """Fusionne les predictions Online valides, par video publique.

    Le fournisseur des predictions doit omettre les videos pour lesquelles
    il ne dispose pas de signal collaboratif fiable. Un zero observe est
    accepte; une prediction absente n'est pas remplacee par un zero.
    Les scores sont normalises sur les candidats du catalogue courant.
    """
    if not isinstance(collaborative_scores, Mapping):
        return {}

    sums = defaultdict(float)
    totals = defaultdict(float)

    for model_name, model_weight in ONLINE_CF_MODEL_WEIGHTS.items():
        predictions = collaborative_scores.get(model_name)
        if model_weight <= 0 or not isinstance(predictions, Mapping):
            continue

        valid = {}
        for video_id, value in predictions.items():
            if video_id not in videos:
                continue
            score = _safe_float(value, default=float("nan"))
            if math.isfinite(score):
                valid[video_id] = score

        if len(valid) < 2:
            continue

        # Meme principe Min-Max que le Hybrid Offline.
        minimum, maximum = min(valid.values()), max(valid.values())
        span = maximum - minimum
        if not math.isfinite(span) or span <= 1e-12:
            continue

        for video_id, score in valid.items():
            sums[video_id] += model_weight * (score - minimum) / span
            totals[video_id] += model_weight

    return {vid: sums[vid] / totals[vid] for vid in sums}


def _normalize_recent_popularity(videos, predictions):
    """Comptages reels Online sur une fenetre recente (24h recommandee).

    Une absence de score est inconnue; le backend doit envoyer un zero explicite
    pour une video sans evenement. Aucune donnee KuaiRec n'est utilisee.
    """
    if not isinstance(predictions, Mapping):
        return {}
    valid = {}
    for video_id, value in predictions.items():
        if video_id not in videos:
            continue
        score = _safe_float(value, default=float("nan"))
        if math.isfinite(score) and score >= 0:
            valid[video_id] = score
    if len(valid) < 2:
        return {}
    low, high = min(valid.values()), max(valid.values())
    if high - low <= 1e-12:
        return {}
    return {vid: (score - low) / (high - low) for vid, score in valid.items()}


def _online_cf_weight(item_preferences):
    """Poids conservateur selon le nombre de videos avec signal individuel."""
    count = sum(abs(value) > 1e-8 for value in item_preferences.values())
    if count < ONLINE_CF_MIN_HISTORY:
        return 0.0
    return ONLINE_CF_MAX_WEIGHT * min(1.0, count / ONLINE_CF_FULL_HISTORY)


# ==========================================
# 11. INTERFACE PUBLIQUE
# ==========================================

def recommend_feed(
    user_id,
    catalogue,
    interactions,
    interests,
    limit=20,
    *,
    collaborative_scores=None,
    recent_popularity_scores=None,
    recency_half_life_days=RECENCY_HALF_LIFE,
):
    """
    Genere un flux personnalise de videos.

    Parameters
    ----------
    user_id : int ou str
        Identifiant de l'utilisateur.

    catalogue : list[dict]
        Catalogue des videos de demonstration.

    interactions : list[dict]
        Interactions reelles de l'utilisateur.

    interests : list[str]
        Categories preferees.

    limit : int
        Nombre maximal de recommandations.

    collaborative_scores : dict ou None, optionnel
        Predictions pour l'utilisateur courant, issues uniquement de modeles
        entraines sur les interactions reelles de ScroliTok.
        Format : {nom_modele: {video_id_public: score}}.
        Noms : user_knn, item_knn, matrix_factorization.
        Omettre les predictions non fiables et les utilisateurs inconnus.
        Sans predictions, le moteur conserve exactement son comportement
        Content-Based. Ne jamais transmettre de scores KuaiRec historiques.

    recent_popularity_scores : dict ou None
        Comptages de visionnages/replays reels recents du catalogue Online,
        par identifiant public, calcules par le backend sur les dernieres 24h.
        Envoyer des zeros explicites pour les videos sans evenement.
        Sans tendance valide, aucun changement de comportement.

    recency_half_life_days : float
        Demi-vie des preferences individuelles. Par defaut 7 jours;
        a comparer sur donnees Online, jamais sur KuaiRec pour ce moteur.

    Returns
    -------
    list[dict]
        video_id, score et reason.
    """

    if limit <= 0:
        return []

    if not catalogue:
        return []

    recency_half_life_days = float(recency_half_life_days)
    if not math.isfinite(recency_half_life_days) or recency_half_life_days <= 0:
        raise ValueError("Demi-vie Online invalide.")
    now = datetime.now(timezone.utc)

    videos = _prepare_catalogue(catalogue)

    events = _prepare_interactions(
        user_id,
        interactions or [],
        videos,
    )

    (
        category_preferences,
        tag_preferences,
        exposure,
        last_seen,
        item_preferences,
    ) = _build_user_profile(
        videos,
        events,
        interests or [],
        now,
        recency_half_life_days,
    )

    content_scores = _content_scores(videos, item_preferences)
    cf_weight = _online_cf_weight(item_preferences)
    cf_scores = (
        _combine_collaborative_scores(videos, collaborative_scores)
        if cf_weight > 0 else {}
    )

    trends = _normalize_recent_popularity(videos, recent_popularity_scores)

    candidates = []

    for video_id, video in videos.items():

        score = _score_video(
            video,
            category_preferences,
            tag_preferences,
            exposure,
            content_scores.get(video_id, 0.0) if content_scores else None,
        )

        # Les composantes absentes ne prennent aucun poids.
        # La penalite de repetition est appliquee apres la fusion.
        use_cf = video_id in cf_scores
        use_trend = video_id in trends
        if use_cf or use_trend:
            base_score = _score_video(
                video, category_preferences, tag_preferences, {},
                content_scores.get(video_id, 0.0) if content_scores else None,
            )
            w_cf = cf_weight if use_cf else 0.0
            w_trend = ONLINE_TREND_MAX_WEIGHT if use_trend else 0.0
            penalty = min(0.45, 0.12 * exposure.get(video_id, 0.0))
            score = float(np.clip(
                (1.0 - w_cf - w_trend) * base_score
                + w_cf * cf_scores.get(video_id, 0.0)
                + w_trend * trends.get(video_id, 0.0) - penalty,
                0.0, 1.0,
            ))

        recently_seen = False

        if video_id in last_seen:

            elapsed_minutes = (
                now - last_seen[video_id]
            ).total_seconds() / 60.0

            recently_seen = (
                elapsed_minutes < RECENT_VIDEO_MINUTES
            )

        candidates.append({
            "video_id": video_id,
            "category": video["category"],
            "score": score,
            "recently_seen": recently_seen,
            "tiebreak": _stable_tiebreak(
                user_id,
                video_id,
            ),
            "reason": (
                "Recommandation hybride : contenu, comportements collectifs et tendance recente"
                if use_cf and use_trend else
                "Recommandation hybride : contenu et comportements collectifs"
                if use_cf else
                "Tendance recente de ScroliTok et affinite personnelle"
                if use_trend else _recommendation_reason(
                    video,
                    category_preferences,
                    tag_preferences,
                    content_scores.get(video_id, 0.0),
                )
            ),
        })

    return _rerank(
        candidates,
        min(limit, len(candidates)),
    )
