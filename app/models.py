from datetime import datetime

from sqlalchemy import (
    String, Integer, Float, Text, DateTime,
    ForeignKey, UniqueConstraint, CheckConstraint,
    JSON, func
)

from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class User(Base):

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )
    username: Mapped[str] = mapped_column(
        String(50), unique=True, index=True
    )
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True
    )
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


class Video(Base):

    __tablename__ = "videos"

    __table_args__ = (
        CheckConstraint(
            "duration_seconds > 0",
            name="check_video_duration"
        ),
    )

    # Identifiant interne SQLite
    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    # Identifiant public du catalogue : demo_001
    video_id: Mapped[str] = mapped_column(
        String(50), unique=True, index=True
    )

    title: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    category: Mapped[str] = mapped_column(
        String(100), index=True
    )
    tags: Mapped[list[str]] = mapped_column(
        JSON, default=list
    )

    video_url: Mapped[str] = mapped_column(Text)
    thumbnail_url: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    duration_seconds: Mapped[float] = mapped_column(Float)

    source_url: Mapped[str] = mapped_column(Text)
    license: Mapped[str] = mapped_column(String(255))

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


class WatchHistory(Base):

    __tablename__ = "watch_history"

    __table_args__ = (
        CheckConstraint(
            "watch_time_seconds >= 0",
            name="check_watch_time"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True
    )
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"),
        index=True
    )
    watch_time_seconds: Mapped[float] = mapped_column(Float)
    watched_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()
    video: Mapped["Video"] = relationship()


class Like(Base):

    __tablename__ = "likes"

    __table_args__ = (
        UniqueConstraint(
            "user_id", "video_id",
            name="unique_user_like"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True
    )
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"),
        index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()
    video: Mapped["Video"] = relationship()


class Favorite(Base):

    __tablename__ = "favorites"

    __table_args__ = (
        UniqueConstraint(
            "user_id", "video_id",
            name="unique_user_favorite"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True
    )
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"),
        index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()
    video: Mapped["Video"] = relationship()


class Preference(Base):

    __tablename__ = "preferences"

    __table_args__ = (
        UniqueConstraint(
            "user_id", "category",
            name="unique_user_preference"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True
    )
    category: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()

class InteractionEvent(Base):

    __tablename__ = "interaction_events"

    __table_args__ = (
        CheckConstraint(
            "watch_time >= 0",
            name="check_event_watch_time"
        ),
        CheckConstraint(
            "video_duration > 0",
            name="check_event_video_duration"
        ),
        CheckConstraint(
            "watch_ratio >= 0",
            name="check_event_watch_ratio"
        ),
        CheckConstraint(
            "event_type IN ('view', 'skip', 'like', "
            "'unlike', 'favorite', 'unfavorite', 'replay')",
            name="check_event_type"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    event_id: Mapped[str] = mapped_column(
        String(36), unique=True, index=True
    )

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True
    )

    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"),
        index=True
    )

    event_type: Mapped[str] = mapped_column(
        String(20)
    )

    watch_time: Mapped[float] = mapped_column(Float)

    video_duration: Mapped[float] = mapped_column(Float)

    watch_ratio: Mapped[float] = mapped_column(Float)

    timestamp: Mapped[datetime] = mapped_column(
        DateTime, index=True
    )

    received_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()
    video: Mapped["Video"] = relationship()