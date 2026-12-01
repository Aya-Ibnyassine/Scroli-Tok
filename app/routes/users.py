from datetime import timezone

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, delete
from sqlalchemy.orm import Session, joinedload

from app.database import get_db

from app.models import (
    User,
    Video,
    Like,
    Favorite,
    WatchHistory,
    Preference
)

from app.schemas import (
    UserResponse,
    VideoResponse,
    HistoryResponse,
    InterestsRequest,
    InterestsResponse
)

from app.security import get_current_user


router = APIRouter(
    prefix="/api/users",
    tags=["Users"]
)


# ==========================================
# Profil utilisateur
# ==========================================

@router.get(
    "/me",
    response_model=UserResponse
)
def get_profile(
    current_user: User = Depends(get_current_user)
):

    return current_user


# ==========================================
# Historique
# ==========================================

@router.get(
    "/me/history",
    response_model=list[HistoryResponse]
)
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = (
        select(WatchHistory)
        .options(joinedload(WatchHistory.video))
        .where(
            WatchHistory.user_id == current_user.id
        )
        .order_by(
            WatchHistory.watched_at.desc(),
            WatchHistory.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    records = db.scalars(query).all()

    return [
        HistoryResponse(
            id=record.id,
            video=VideoResponse.model_validate(
                record.video
            ),
            watch_time=record.watch_time_seconds,
            watch_ratio=(
                record.watch_time_seconds
                / record.video.duration_seconds
            ),
            watched_at=record.watched_at.replace(
                tzinfo=timezone.utc
            )
        )
        for record in records
    ]


# ==========================================
# Favoris
# ==========================================

@router.get(
    "/me/favorites",
    response_model=list[VideoResponse]
)
def get_favorites(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = (
        select(Video)
        .join(
            Favorite,
            Favorite.video_id == Video.id
        )
        .where(
            Favorite.user_id == current_user.id
        )
        .order_by(
            Favorite.created_at.desc(),
            Favorite.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(query).all()


# ==========================================
# Likes
# ==========================================

@router.get(
    "/me/likes",
    response_model=list[VideoResponse]
)
def get_likes(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = (
        select(Video)
        .join(
            Like,
            Like.video_id == Video.id
        )
        .where(
            Like.user_id == current_user.id
        )
        .order_by(
            Like.created_at.desc(),
            Like.id.desc()
        )
        .offset(offset)
        .limit(limit)
    )

    return db.scalars(query).all()


# ==========================================
# Consulter les centres d'intérêt
# ==========================================

@router.get(
    "/me/interests",
    response_model=InterestsResponse
)
def get_interests(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    query = (
        select(Preference.category)
        .where(
            Preference.user_id == current_user.id
        )
        .order_by(Preference.category)
    )

    interests = db.scalars(query).all()

    return InterestsResponse(
        interests=list(interests)
    )


# ==========================================
# Modifier les centres d'intérêt
# ==========================================

@router.put(
    "/me/interests",
    response_model=InterestsResponse
)
def update_interests(
    data: InterestsRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):

    # Récupérer les catégories réellement disponibles
    categories = set(
        db.scalars(
            select(Video.category).distinct()
        ).all()
    )

    unknown_categories = (
        set(data.interests) - categories
    )

    if unknown_categories:

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Categories inconnues",
                "categories": sorted(unknown_categories)
            }
        )

    # Supprimer les anciennes préférences
    db.execute(
        delete(Preference).where(
            Preference.user_id == current_user.id
        )
    )

    # Enregistrer les nouvelles préférences
    for category in data.interests:

        preference = Preference(
            user_id=current_user.id,
            category=category
        )

        db.add(preference)

    db.commit()

    return InterestsResponse(
        interests=sorted(data.interests)
    )