import os

from datetime import datetime, timedelta, timezone

import jwt

from dotenv import load_dotenv
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash

from fastapi import Depends, HTTPException, status
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)

from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User


load_dotenv()


# Configuration JWT
SECRET_KEY = os.getenv("SECRET_KEY", "")
ALGORITHM = os.getenv("ALGORITHM", "HS256")

ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
)


# Vérification de la configuration
if (
    len(SECRET_KEY) < 32
    or SECRET_KEY == "REPLACE_WITH_A_SECURE_RANDOM_KEY"
):
    raise RuntimeError(
        "Configurez une clé secrète sécurisée dans .env"
    )

if ALGORITHM != "HS256":
    raise RuntimeError("Algorithme JWT non autorisé")

if ACCESS_TOKEN_EXPIRE_MINUTES <= 0:
    raise RuntimeError("Durée du token invalide")


# Configuration du hachage Argon2
password_hasher = PasswordHash.recommended()

# Hash utilisé pour limiter les différences de temps
# de réponse quand un utilisateur n'existe pas
DUMMY_HASH = password_hasher.hash(
    "scrolitok-dummy-password"
)


# Lecture du token Bearer
bearer_scheme = HTTPBearer(auto_error=False)


# ==========================================
# Hachage du mot de passe
# ==========================================

def hash_password(password: str) -> str:

    return password_hasher.hash(password)


# ==========================================
# Vérification du mot de passe
# ==========================================

def verify_password(
    password: str,
    hashed_password: str
) -> bool:

    return password_hasher.verify(
        password,
        hashed_password
    )


# ==========================================
# Création du token JWT
# ==========================================

def create_access_token(user_id: int) -> str:

    now = datetime.now(timezone.utc)

    expiration = now + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": expiration
    }

    token = jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM
    )

    return token


# ==========================================
# Identifier l'utilisateur connecté
# ==========================================

def get_current_user(
    credentials: HTTPAuthorizationCredentials | None
    = Depends(bearer_scheme),

    db: Session = Depends(get_db)
) -> User:

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Token invalide ou expiré",
        headers={
            "WWW-Authenticate": "Bearer"
        }
    )

    if credentials is None:
        raise credentials_exception

    token = credentials.credentials

    try:

        payload = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={
                "require": ["sub", "iat", "exp"]
            }
        )

        user_id = int(payload["sub"])

        if user_id <= 0:
            raise credentials_exception

    except (InvalidTokenError, ValueError, TypeError):

        raise credentials_exception

    user = db.get(User, user_id)

    if user is None:
        raise credentials_exception

    return user