from datetime import datetime

from sqlalchemy import (
    String,
    Integer,
    Float,
    Text,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    CheckConstraint,
    JSON,
    func
)

from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


# ==========================================
# Utilisateurs
# ==========================================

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

    password_hash: Mapped[str] = mapped_column(
        String(255)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


# ==========================================
# Catalogue vidéo
# ==========================================

class Video(Base):

    __tablename__ = "videos"

    __table_args__ = (
        CheckConstraint(
            "duration_seconds > 0",
            name="check_video_duration"
        ),
    )

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True
    )

    title: Mapped[str] = mapped_column(
        String(255)
    )

    description: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    category: Mapped[str] = mapped_column(
        String(100), index=True
    )

    tags: Mapped[list[str]] = mapped_column(
        JSON, default=list
    )

    video_url: Mapped[str] = mapped_column(
        Text
    )

    thumbnail_url: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )

    duration_seconds: Mapped[float] = mapped_column(
        Float
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )


# ==========================================
# Historique de visionnage
# ==========================================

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

    watch_time_seconds: Mapped[float] = mapped_column(
        Float
    )

    watched_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()
    video: Mapped["Video"] = relationship()


# ==========================================
# Likes
# ==========================================

class Like(Base):

    __tablename__ = "likes"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "video_id",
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


# ==========================================
# Favoris
# ==========================================

class Favorite(Base):

    __tablename__ = "favorites"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "video_id",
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


# ==========================================
# Préférences utilisateurs
# ==========================================

class Preference(Base):

    __tablename__ = "preferences"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "category",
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

    category: Mapped[str] = mapped_column(
        String(100)
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now()
    )

    user: Mapped["User"] = relationship()