"""
ScroliTok - Dynamic Recommendation Engine
Responsable : Abdelhadi Amiri

Moteur de recommandation du catalogue reel.
Independant des identifiants et interactions KuaiRec.
"""

import hashlib
import math

from collections import defaultdict
from datetime import datetime, timezone


# ==========================================
# 1. CONFIGURATION
# ==========================================

RECENCY_HALF_LIFE = 7.0
REPETITION_HALF_LIFE = 2.0

EXPLORATION_RATE = 0.20
RECENT_VIDEO_MINUTES = 30

CATEGORY_WEIGHT = 0.30
TAG_WEIGHT = 0.15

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
            video.get("duration")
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

    if watch_ratio < 0.20:
        return -1.0

    if watch_ratio < 0.50:
        return 0.2

    if watch_ratio < 0.80:
        return 1.0

    if watch_ratio < 1.0:
        return 2.0

    return 3.0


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
):

    category_preferences = defaultdict(float)
    tag_preferences = defaultdict(float)

    exposure = defaultdict(float)
    last_seen = {}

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
            RECENCY_HALF_LIFE,
        )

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
                RECENCY_HALF_LIFE,
            )
        )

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
                RECENCY_HALF_LIFE,
            )
        )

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
    )


# ==========================================
# 8. CALCUL DU SCORE PERSONNALISE
# ==========================================

def _score_video(
    video,
    category_preferences,
    tag_preferences,
    exposure,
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

    score = (
        0.50
        + CATEGORY_WEIGHT * category_score
        + TAG_WEIGHT * tag_score
        - repetition_penalty
    )

    return max(0.0, min(1.0, score))


# ==========================================
# 9. EXPLICATION DES RECOMMANDATIONS
# ==========================================

def _recommendation_reason(
    video,
    category_preferences,
    tag_preferences,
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
# 11. INTERFACE PUBLIQUE
# ==========================================

def recommend_feed(
    user_id,
    catalogue,
    interactions,
    interests,
    limit=20,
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

    Returns
    -------
    list[dict]
        video_id, score et reason.
    """

    if limit <= 0:
        return []

    if not catalogue:
        return []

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
    ) = _build_user_profile(
        videos,
        events,
        interests or [],
        now,
    )

    candidates = []

    for video_id, video in videos.items():

        score = _score_video(
            video,
            category_preferences,
            tag_preferences,
            exposure,
        )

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
            "reason": _recommendation_reason(
                video,
                category_preferences,
                tag_preferences,
            ),
        })

    return _rerank(
        candidates,
        min(limit, len(candidates)),
    )
