from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query
)

from sqlalchemy import select, or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Video, User

from app.schemas import (
    VideoResponse,
    FeedVideoResponse
)

from app.security import get_current_user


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

    # Filtrage par catégorie
    if category:
        query = query.where(
            Video.category == category
        )

    # Recherche dans le titre et la description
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

    # Pagination
    query = (
        query.order_by(Video.id)
        .offset(offset)
        .limit(limit)
    )

    videos = db.scalars(query).all()

    return videos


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

    categories = db.scalars(query).all()

    return categories


# ==========================================
# Feed temporaire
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

    # TEMPORAIRE :
    # Catalogue non personnalisé.
    # Sera remplacé par app/recommender.py

    query = (
        select(Video)
        .order_by(Video.id)
        .offset(offset)
        .limit(limit)
    )

    videos = db.scalars(query).all()

    feed = []

    for video in videos:

        video_data = VideoResponse.model_validate(
            video
        ).model_dump()

        feed.append(
            FeedVideoResponse(
                **video_data,
                score=0.0,
                reason="Catalogue temporaire non personnalise"
            )
        )

    return feed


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