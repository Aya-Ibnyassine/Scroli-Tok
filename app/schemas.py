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