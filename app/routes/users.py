from fastapi import APIRouter, Depends

from app.models import User
from app.schemas import UserResponse
from app.security import get_current_user


router = APIRouter(
    prefix="/api/users",
    tags=["Users"]
)


# Profil de l'utilisateur connecté
@router.get(
    "/me",
    response_model=UserResponse
)
def get_profile(
    current_user: User = Depends(get_current_user)
):

    return current_user