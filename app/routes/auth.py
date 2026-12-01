from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    status
)

from sqlalchemy import select, or_
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from app.database import get_db
from app.models import User

from app.schemas import (
    UserRegister,
    UserLogin,
    UserResponse,
    TokenResponse
)

from app.security import (
    hash_password,
    verify_password,
    create_access_token,
    ACCESS_TOKEN_EXPIRE_MINUTES,
    DUMMY_HASH
)


router = APIRouter(
    prefix="/api/auth",
    tags=["Authentication"]
)


# ==========================================
# Inscription
# ==========================================

@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register(
    data: UserRegister,
    db: Session = Depends(get_db)
):

    # Vérifier si le compte existe déjà
    existing_user = db.scalar(
        select(User).where(
            or_(
                User.email == data.email,
                User.username == data.username
            )
        )
    )

    if existing_user is not None:

        raise HTTPException(
            status_code=409,
            detail="Email ou username déjà utilisé"
        )

    # Créer un nouvel utilisateur
    new_user = User(
        username=data.username,
        email=data.email,
        password_hash=hash_password(data.password)
    )

    try:

        db.add(new_user)
        db.commit()

    except IntegrityError:

        db.rollback()

        raise HTTPException(
            status_code=409,
            detail="Email ou username déjà utilisé"
        )

    db.refresh(new_user)

    return new_user


# ==========================================
# Connexion
# ==========================================

@router.post(
    "/login",
    response_model=TokenResponse
)
def login(
    data: UserLogin,
    db: Session = Depends(get_db)
):

    # Rechercher l'utilisateur
    user = db.scalar(
        select(User).where(
            User.email == data.email
        )
    )

    # Vérifier le mot de passe
    stored_hash = (
        user.password_hash
        if user is not None
        else DUMMY_HASH
    )

    password_valid = verify_password(
        data.password,
        stored_hash
    )

    if user is None or not password_valid:

        raise HTTPException(
            status_code=401,
            detail="Email ou mot de passe incorrect"
        )

    # Générer le JWT
    token = create_access_token(user.id)

    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user=UserResponse.model_validate(user)
    )