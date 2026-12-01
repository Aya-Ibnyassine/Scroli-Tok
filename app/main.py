import os

from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy import text

from app.database import Base, engine
from app import models

from app.routes import (
    auth,
    users,
    videos,
    interactions,
    dashboard
)


load_dotenv()


# ==========================================
# Chemins du projet
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FRONTEND_DIR = ROOT / "frontend"

ASSETS_DIR = FRONTEND_DIR / "assets"


# ==========================================
# Configuration CORS
# ==========================================

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", ""
    ).split(",")
    if origin.strip()
]


# ==========================================
# Cycle de vie de l'application
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    Base.metadata.create_all(bind=engine)

    print("Base de donnees ScroliTok initialisee.")
    print("Frontend : http://127.0.0.1:8000/frontend/")
    print("Swagger : http://127.0.0.1:8000/docs")

    try:
        yield

    finally:
        engine.dispose()


# ==========================================
# Application FastAPI
# ==========================================

app = FastAPI(
    title="ScroliTok API",
    description="Scrolli 3la goustek",
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# Middleware CORS
# ==========================================

if CORS_ORIGINS:

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=[
            "GET",
            "POST",
            "PUT",
            "DELETE",
            "OPTIONS"
        ],
        allow_headers=[
            "Authorization",
            "Content-Type"
        ]
    )


# ==========================================
# Routes API
# ==========================================

app.include_router(auth.router)
app.include_router(users.router)
app.include_router(videos.router)
app.include_router(interactions.router)
app.include_router(dashboard.router)


# ==========================================
# Endpoints généraux
# ==========================================

@app.get("/")
def home():

    return {
        "application": "ScroliTok",
        "slogan": "Scrolli 3la goustek",
        "version": "1.0.0",
        "frontend": "/frontend/",
        "documentation": "/docs"
    }


@app.get("/health")
def health():

    with engine.connect() as connection:

        connection.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": "connected"
    }


# ==========================================
# Distribution des fichiers multimédias
# ==========================================

app.mount(
    "/assets",
    StaticFiles(
        directory=str(ASSETS_DIR)
    ),
    name="assets"
)


# ==========================================
# Distribution du frontend
# ==========================================

app.mount(
    "/frontend",
    StaticFiles(
        directory=str(FRONTEND_DIR),
        html=True
    ),
    name="frontend"
)