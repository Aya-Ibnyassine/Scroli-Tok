from datetime import (
    datetime,
    timedelta,
    timezone,
    time
)

from fastapi import APIRouter, Depends, Query

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from app.database import get_db

from app.models import (
    User,
    Video,
    Like,
    Favorite,
    InteractionEvent
)

from app.schemas import (
    DashboardSummary,
    CategoryStats,
    PopularVideoStats,
    DailyInteractionStats,
    DashboardResponse
)

from app.security import get_current_user


router = APIRouter(
    prefix="/api/dashboard",
    tags=["Dashboard"]
)


WATCH_EVENTS = ("view", "skip", "replay")

VIEW_EVENTS = ("view", "replay")


# ==========================================
# Compter les lignes d'une table
# ==========================================

def count_rows(db, model):

    return db.scalar(
        select(func.count()).select_from(model)
    ) or 0


# ==========================================
# Statistiques générales
# ==========================================

def build_summary(db: Session):

    # Nombre d'événements par type
    query = (
        select(
            InteractionEvent.event_type,
            func.count(InteractionEvent.id)
        )
        .group_by(InteractionEvent.event_type)
    )

    event_counts = dict(
        db.execute(query).all()
    )

    # Statistiques de visionnage
    query = select(

        func.coalesce(
            func.sum(InteractionEvent.watch_time),
            0
        ),

        func.coalesce(
            func.avg(InteractionEvent.watch_time),
            0
        ),

        func.coalesce(
            func.avg(InteractionEvent.watch_ratio),
            0
        )

    ).where(
        InteractionEvent.event_type.in_(WATCH_EVENTS)
    )

    total_time, avg_time, avg_ratio = (
        db.execute(query).one()
    )

    return DashboardSummary(

        total_users=count_rows(db, User),

        total_videos=count_rows(db, Video),

        total_interactions=sum(
            event_counts.values()
        ),

        total_views=(
            event_counts.get("view", 0)
            + event_counts.get("replay", 0)
        ),

        total_skips=event_counts.get("skip", 0),

        total_replays=event_counts.get("replay", 0),

        total_likes=count_rows(db, Like),

        total_favorites=count_rows(db, Favorite),

        total_watch_time_seconds=round(
            float(total_time), 2
        ),

        avg_watch_time_seconds=round(
            float(avg_time), 2
        ),

        avg_watch_ratio=round(
            float(avg_ratio), 4
        )
    )


# ==========================================
# Catégories les plus consultées
# ==========================================

def build_top_categories(
    db: Session,
    limit: int
):

    view_count = func.count(
        InteractionEvent.id
    )

    query = (
        select(
            Video.category,
            view_count.label("views")
        )
        .select_from(InteractionEvent)
        .join(
            Video,
            InteractionEvent.video_id == Video.id
        )
        .where(
            InteractionEvent.event_type.in_(
                VIEW_EVENTS
            )
        )
        .group_by(Video.category)
        .order_by(
            view_count.desc(),
            Video.category.asc()
        )
        .limit(limit)
    )

    rows = db.execute(query).all()

    return [
        CategoryStats(
            category=row.category,
            views=row.views
        )
        for row in rows
    ]


# ==========================================
# Vidéos les plus populaires
# ==========================================

def build_top_videos(
    db: Session,
    limit: int
):

    view_count = func.count(
        InteractionEvent.id
    )

    query = (
        select(
            Video.video_id,
            Video.title,
            Video.category,
            view_count.label("views")
        )
        .select_from(InteractionEvent)
        .join(
            Video,
            InteractionEvent.video_id == Video.id
        )
        .where(
            InteractionEvent.event_type.in_(
                VIEW_EVENTS
            )
        )
        .group_by(
            Video.video_id,
            Video.title,
            Video.category
        )
        .order_by(
            view_count.desc(),
            Video.video_id.asc()
        )
        .limit(limit)
    )

    rows = db.execute(query).all()

    return [
        PopularVideoStats(
            video_id=row.video_id,
            title=row.title,
            category=row.category,
            views=row.views
        )
        for row in rows
    ]


# ==========================================
# Évolution journalière des interactions
# ==========================================

def build_daily_interactions(
    db: Session,
    days: int
):

    today = datetime.now(
        timezone.utc
    ).date()

    start_date = today - timedelta(
        days=days - 1
    )

    start_datetime = datetime.combine(
        start_date,
        time.min
    )

    end_datetime = datetime.combine(
        today + timedelta(days=1),
        time.min
    )

    # Initialiser tous les jours à zéro
    daily_stats = {}

    for i in range(days):

        day = (
            start_date + timedelta(days=i)
        ).isoformat()

        daily_stats[day] = (
            DailyInteractionStats(day=day)
        )

    # Regroupement par date et type
    day_column = func.date(
        InteractionEvent.received_at
    )

    query = (
        select(
            day_column.label("day"),
            InteractionEvent.event_type,
            func.count(
                InteractionEvent.id
            ).label("total")
        )
        .where(
            InteractionEvent.received_at
            >= start_datetime,

            InteractionEvent.received_at
            < end_datetime
        )
        .group_by(
            day_column,
            InteractionEvent.event_type
        )
        .order_by(day_column)
    )

    rows = db.execute(query).all()

    # Compléter les statistiques
    for row in rows:

        stats = daily_stats.get(row.day)

        if stats is None:
            continue

        stats.interactions += row.total

        if row.event_type in VIEW_EVENTS:

            stats.views += row.total

        elif row.event_type == "skip":

            stats.skips += row.total

        elif row.event_type == "like":

            stats.likes += row.total

        elif row.event_type == "unlike":

            stats.unlikes += row.total

        elif row.event_type == "favorite":

            stats.favorites += row.total

        elif row.event_type == "unfavorite":

            stats.unfavorites += row.total

    return (
        list(daily_stats.values()),
        start_date.isoformat(),
        today.isoformat()
    )


# ==========================================
# Endpoint principal du dashboard
# ==========================================

@router.get(
    "/metrics",
    response_model=DashboardResponse
)
def get_dashboard_metrics(

    days: int = Query(
        default=7,
        ge=1,
        le=90
    ),

    top_limit: int = Query(
        default=5,
        ge=1,
        le=20
    ),

    db: Session = Depends(get_db),

    current_user: User = Depends(
        get_current_user
    )
):

    summary = build_summary(db)

    top_categories = build_top_categories(
        db,
        top_limit
    )

    top_videos = build_top_videos(
        db,
        top_limit
    )

    daily, start_date, end_date = (
        build_daily_interactions(db, days)
    )

    return DashboardResponse(

        summary=summary,

        top_categories=top_categories,

        top_videos=top_videos,

        daily_interactions=daily,

        period_days=days,

        start_date=start_date,

        end_date=end_date
    )