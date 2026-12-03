import inspect
import logging

from datetime import timezone
from importlib import import_module

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, or_
from sqlalchemy.orm import Session, joinedload

from app.database import get_db

from app.models import (
    Video,
    User,
    InteractionEvent,
    Preference
)

from app.schemas import (
    VideoResponse,
    FeedVideoResponse
)

from app.security import get_current_user


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/videos",
    tags=["Videos"]
)


# ==========================================
# Catalogue et exploration
# ==========================================

@router.get(
    "",
    response_model=list[VideoResponse]
)
@router.get(
    "/explore",
    response_model=list[VideoResponse]
)
def explore_videos(
    category: str | None = None,
    search: str | None = Query(
        default=None,
        max_length=100
    ),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = select(Video)

    if category:
        query = query.where(
            Video.category == category
        )

    if search and search.strip():

        term = search.strip()

        query = query.where(
            or_(
                Video.title.icontains(
                    term, autoescape=True
                ),
                Video.description.icontains(
                    term, autoescape=True
                )
            )
        )

    query = (
        query.order_by(Video.id)
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(query).all()


# ==========================================
# Liste des catégories
# ==========================================

@router.get(
    "/categories",
    response_model=list[str]
)
def get_categories(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = (
        select(Video.category)
        .distinct()
        .order_by(Video.category)
    )

    return db.scalars(query).all()


# ==========================================
# Préparer le catalogue
# ==========================================

def build_catalogue(videos):

    return [
        VideoResponse.model_validate(
            video
        ).model_dump()
        for video in videos
    ]


# ==========================================
# Préparer les interactions
# ==========================================

def build_interactions(
    db: Session,
    user_id: int
):

    query = (
        select(InteractionEvent)
        .options(
            joinedload(InteractionEvent.video)
        )
        .where(
            InteractionEvent.user_id == user_id
        )
        .order_by(InteractionEvent.id.asc())
    )

    events = db.scalars(query).all()

    interactions = []

    for event in events:

        interactions.append({

            "event_id": event.event_id,

            "user_id": event.user_id,

            # Identifiant public de la vidéo
            "video_id": event.video.video_id,

            "event_type": event.event_type,

            "watch_time": event.watch_time,

            "video_duration": event.video_duration,

            "watch_ratio": event.watch_ratio,

            "timestamp": event.timestamp.replace(
                tzinfo=timezone.utc
            ).isoformat()
        })

    return interactions


# ==========================================
# Préparer les préférences
# ==========================================

def build_interests(
    db: Session,
    user_id: int
):

    query = (
        select(Preference.category)
        .where(
            Preference.user_id == user_id
        )
        .order_by(Preference.category)
    )

    return list(db.scalars(query).all())


# ==========================================
# Charger le moteur de recommandation
# ==========================================

def load_recommender():

    try:

        module = import_module("app.recommender")

    except ModuleNotFoundError as exc:

        # Le fichier recommender.py est absent
        if exc.name == "app.recommender":

            return None

        # Une dépendance du moteur est absente
        logger.exception(
            "Dependance du moteur indisponible"
        )

        raise HTTPException(
            status_code=503,
            detail="Moteur de recommandation indisponible"
        ) from exc

    except Exception as exc:

        logger.exception(
            "Impossible de charger le moteur"
        )

        raise HTTPException(
            status_code=503,
            detail="Moteur de recommandation indisponible"
        ) from exc

    recommender = getattr(
        module,
        "recommend_feed",
        None
    )

    # Le moteur n'est pas encore développé
    if not callable(recommender):

        return None

    return recommender


# ==========================================
# Charger les prédictions collaboratives Online
# ==========================================

def load_collaborative_scores(
    user_id: int,
    catalogue: list[dict]
):

    try:

        module = import_module("app.online_predictor")

    except ModuleNotFoundError as exc:

        if exc.name == "app.online_predictor":
            return None

        logger.warning(
            "Dependance du predictor Online indisponible : %s",
            exc
        )
        return None

    except Exception as exc:

        logger.warning(
            "Impossible de charger le predictor Online : %s",
            exc
        )
        return None

    predictor_fn = getattr(
        module,
        "get_collaborative_scores",
        None
    )

    if not callable(predictor_fn):
        return None

    try:

        candidate_ids = [
            video["video_id"]
            for video in catalogue
            if video.get("video_id")
        ]

        return predictor_fn(
            user_id=user_id,
            candidate_video_ids=candidate_ids
        )

    except Exception as exc:

        logger.warning(
            "Prediction collaborative Online ignoree : %s",
            exc
        )
        return None


def _supports_collaborative_scores(recommender) -> bool:

    try:
        parameters = inspect.signature(recommender).parameters
    except (TypeError, ValueError):
        return False

    return (
        "collaborative_scores" in parameters
        or any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in parameters.values()
        )
    )


# ==========================================
# Feed temporaire de secours
# ==========================================

def build_fallback_feed(
    videos,
    limit: int,
    offset: int
):

    selected_videos = videos[
        offset:offset + limit
    ]

    return [
        FeedVideoResponse(
            **VideoResponse.model_validate(
                video
            ).model_dump(),

            score=0.0,

            reason=(
                "Catalogue temporaire non personnalise"
            )
        )
        for video in selected_videos
    ]


# ==========================================
# Feed dynamique
# ==========================================

@router.get(
    "/feed",
    response_model=list[FeedVideoResponse]
)
def get_feed(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    # 1. Récupérer le catalogue complet
    videos = db.scalars(
        select(Video).order_by(Video.id)
    ).all()

    if not videos or offset >= len(videos):

        return []

    # 2. Charger le moteur d'Abdelhadi
    recommender = load_recommender()

    # Moteur pas encore développé
    if recommender is None:

        logger.warning(
            "Utilisation du feed temporaire"
        )

        return build_fallback_feed(
            videos,
            limit,
            offset
        )

    # 3. Préparer les données
    catalogue = build_catalogue(videos)

    interactions = build_interactions(
        db,
        current_user.id
    )

    interests = build_interests(
        db,
        current_user.id
    )

    # Index pour retrouver rapidement une vidéo
    videos_by_id = {
        video.video_id: video
        for video in videos
    }

    # Nombre de recommandations nécessaires
    ranking_limit = min(
        offset + limit,
        len(videos)
    )

    # 4. Appeler le moteur (hybride Online si disponible)
    try:

        if _supports_collaborative_scores(recommender):

            collaborative_scores = load_collaborative_scores(
                current_user.id,
                catalogue
            )

            recommendations = recommender(
                user_id=current_user.id,
                catalogue=catalogue,
                interactions=interactions,
                interests=interests,
                limit=ranking_limit,
                collaborative_scores=collaborative_scores
            )

        else:

            recommendations = recommender(
                user_id=current_user.id,
                catalogue=catalogue,
                interactions=interactions,
                interests=interests,
                limit=ranking_limit
            )

        # Vérifier le résultat du moteur
        if not isinstance(recommendations, list):

            raise ValueError(
                "Le moteur doit retourner une liste"
            )

        if len(recommendations) > ranking_limit:

            raise ValueError(
                "Le moteur ne respecte pas limit"
            )

        feed = []
        seen_ids = set()

        # 5. Enrichir les recommandations
        for item in recommendations:

            if not isinstance(item, dict):

                raise ValueError(
                    "Recommandation invalide"
                )

            video_id = item["video_id"]

            if video_id not in videos_by_id:

                raise ValueError(
                    "Identifiant absent du catalogue"
                )

            if video_id in seen_ids:

                raise ValueError(
                    "Video recommandee en double"
                )

            seen_ids.add(video_id)

            video = videos_by_id[video_id]

            # Métadonnées complètes
            video_data = VideoResponse.model_validate(
                video
            ).model_dump()

            # Ajout du score et de l'explication
            response = FeedVideoResponse(
                **video_data,
                score=item["score"],
                reason=item["reason"]
            )

            feed.append(response)

        # 6. Appliquer la pagination
        return feed[offset:offset + limit]

    except Exception as exc:

        logger.exception(
            "Erreur pendant la recommandation"
        )

        raise HTTPException(
            status_code=503,
            detail="Erreur du moteur de recommandation"
        ) from exc


# ==========================================
# Détails d'une vidéo
# ==========================================

@router.get(
    "/{video_id}",
    response_model=VideoResponse
)
def get_video(
    video_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    video = db.scalar(
        select(Video).where(
            Video.video_id == video_id
        )
    )

    if video is None:

        raise HTTPException(
            status_code=404,
            detail="Video introuvable"
        )

    return video