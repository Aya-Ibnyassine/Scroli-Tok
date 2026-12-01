from datetime import datetime

from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    ConfigDict,
    field_validator
)


# ==========================================
# Authentification
# ==========================================

class UserRegister(BaseModel):

    username: str = Field(
        min_length=3,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_]+$"
    )

    email: EmailStr

    password: str = Field(
        min_length=8,
        max_length=128
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        return value.lower()


class UserLogin(BaseModel):

    email: EmailStr

    password: str = Field(
        min_length=1,
        max_length=128
    )

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        return value.lower()


class UserResponse(BaseModel):

    id: int
    username: str
    email: EmailStr
    created_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class TokenResponse(BaseModel):

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse


# ==========================================
# Catalogue vidéo
# ==========================================

class VideoResponse(BaseModel):

    video_id: str
    title: str
    description: str | None
    category: str
    tags: list[str]

    duration: float = Field(
        validation_alias="duration_seconds"
    )

    video_path: str = Field(
        validation_alias="video_url"
    )

    thumbnail_path: str | None = Field(
        validation_alias="thumbnail_url"
    )

    source_url: str
    license: str

    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True
    )


class FeedVideoResponse(VideoResponse):

    score: float = Field(ge=0, le=1)
    reason: str

from typing import Literal
from uuid import UUID
from pydantic import AwareDatetime


EventType = Literal[
    "view",
    "skip",
    "like",
    "unlike",
    "favorite",
    "unfavorite",
    "replay"
]


# Données reçues depuis le frontend
class InteractionRequest(BaseModel):

    event_id: UUID

    video_id: str = Field(
        pattern=r"^demo_\d+$",
        max_length=50
    )

    event_type: EventType

    watch_time: float = Field(
        ge=0,
        le=86400,
        allow_inf_nan=False
    )

    video_duration: float = Field(
        gt=0,
        allow_inf_nan=False
    )

    timestamp: AwareDatetime


# Réponse après enregistrement
class InteractionResponse(BaseModel):

    event_id: UUID
    video_id: str
    event_type: EventType
    watch_ratio: float
    duplicate: bool = False


# Préférences utilisateur
class InterestsRequest(BaseModel):

    interests: list[str] = Field(max_length=50)

    @field_validator("interests")
    @classmethod
    def validate_interests(cls, values):

        cleaned = []

        for value in values:

            value = value.strip()

            if not value or len(value) > 100:
                raise ValueError(
                    "Categorie invalide"
                )

            if value not in cleaned:
                cleaned.append(value)

        return cleaned


class InterestsResponse(BaseModel):

    interests: list[str]


# Historique de visionnage
class HistoryResponse(BaseModel):

    id: int
    video: VideoResponse
    watch_time: float
    watch_ratio: float
    watched_at: datetime