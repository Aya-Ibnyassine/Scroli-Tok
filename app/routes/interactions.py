from datetime import timezone

from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from sqlalchemy import select, delete
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import Session

from app.database import get_db

from app.models import (
    User,
    Video,
    WatchHistory,
    Like,
    Favorite,
    InteractionEvent
)

from app.schemas import (
    InteractionRequest,
    InteractionResponse
)

from app.security import get_current_user


router = APIRouter(
    prefix="/api/interactions",
    tags=["Interactions"]
)


WATCH_EVENTS = {"view", "skip", "replay"}


# Réponse pour un événement déjà enregistré
def duplicate_response(
    event,
    data,
    user_id,
    video_id,
    timestamp
):

    # Empêcher la réutilisation d'un UUID
    # pour une interaction différente
    if (
        event.user_id != user_id
        or event.video_id != video_id
        or event.event_type != data.event_type
        or event.watch_time != data.watch_time
        or event.timestamp != timestamp
    ):
        raise HTTPException(
            status_code=409,
            detail="event_id deja utilise"
        )

    return InteractionResponse(
        event_id=data.event_id,
        video_id=data.video_id,
        event_type=event.event_type,
        watch_ratio=event.watch_ratio,
        duplicate=True
    )


@router.post(
    "",
    response_model=InteractionResponse
)
def register_interaction(
    data: InteractionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    # 1. Rechercher la vidéo
    video = db.scalar(
        select(Video).where(
            Video.video_id == data.video_id
        )
    )

    if video is None:
        raise HTTPException(
            status_code=404,
            detail="Video introuvable"
        )

    # Conversion en UTC pour le stockage SQLite
    timestamp = data.timestamp.astimezone(
        timezone.utc
    ).replace(tzinfo=None)

    event_id = str(data.event_id)

    # 2. Vérifier si l'événement existe déjà
    existing_event = db.scalar(
        select(InteractionEvent).where(
            InteractionEvent.event_id == event_id
        )
    )

    if existing_event is not None:

        return duplicate_response(
            existing_event,
            data,
            current_user.id,
            video.id,
            timestamp
        )

    # 3. Utiliser la durée officielle du catalogue
    duration = video.duration_seconds

    # Tolérance pour les arrondis du navigateur
    if abs(data.video_duration - duration) > 1.0:
        raise HTTPException(
            status_code=422,
            detail="Duree incompatible avec le catalogue"
        )

    # 4. Calculer le Watch Ratio
    watch_ratio = 0.0

    if data.event_type in WATCH_EVENTS:

        watch_ratio = data.watch_time / duration

    # 5. Enregistrer l'événement
    # ON CONFLICT empêche les doublons simultanés
    statement = insert(InteractionEvent).values(
        event_id=event_id,
        user_id=current_user.id,
        video_id=video.id,
        event_type=data.event_type,
        watch_time=data.watch_time,
        video_duration=duration,
        watch_ratio=watch_ratio,
        timestamp=timestamp
    ).on_conflict_do_nothing(
        index_elements=["event_id"]
    )

    result = db.execute(statement)

    if result.rowcount == 0:

        existing_event = db.scalar(
            select(InteractionEvent).where(
                InteractionEvent.event_id == event_id
            )
        )

        return duplicate_response(
            existing_event,
            data,
            current_user.id,
            video.id,
            timestamp
        )

    # 6. Appliquer l'action correspondante

    # Visionnage, skip ou replay
    if data.event_type in WATCH_EVENTS:

        history = WatchHistory(
            user_id=current_user.id,
            video_id=video.id,
            watch_time_seconds=data.watch_time,
            watched_at=timestamp
        )

        db.add(history)

    # Ajouter un like
    elif data.event_type == "like":

        statement = insert(Like).values(
            user_id=current_user.id,
            video_id=video.id
        ).on_conflict_do_nothing(
            index_elements=["user_id", "video_id"]
        )

        db.execute(statement)

    # Retirer un like
    elif data.event_type == "unlike":

        db.execute(
            delete(Like).where(
                Like.user_id == current_user.id,
                Like.video_id == video.id
            )
        )

    # Ajouter un favori
    elif data.event_type == "favorite":

        statement = insert(Favorite).values(
            user_id=current_user.id,
            video_id=video.id
        ).on_conflict_do_nothing(
            index_elements=["user_id", "video_id"]
        )

        db.execute(statement)

    # Retirer un favori
    elif data.event_type == "unfavorite":

        db.execute(
            delete(Favorite).where(
                Favorite.user_id == current_user.id,
                Favorite.video_id == video.id
            )
        )

    # 7. Valider toutes les modifications ensemble
    db.commit()

    return InteractionResponse(
        event_id=data.event_id,
        video_id=data.video_id,
        event_type=data.event_type,
        watch_ratio=watch_ratio,
        duplicate=False
    )