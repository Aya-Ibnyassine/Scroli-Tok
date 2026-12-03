
import os
import logging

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

# Scheduler du pipeline collaboratif Online
from src.online_scheduler import (
    start_online_scheduler,
    stop_online_scheduler,
)


# ==========================================
# Configuration
# ==========================================

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger("scrolitok.api")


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

    scheduler_state = None

    try:
        # 1. Initialisation de la base de données
        Base.metadata.create_all(bind=engine)

        logger.info("Base de donnees ScroliTok initialisee.")
        logger.info("Frontend : http://127.0.0.1:8000/frontend/")
        logger.info("Swagger : http://127.0.0.1:8000/docs")

        # 2. Démarrage du scheduler Online
        scheduler_state = start_online_scheduler()

        app.state.online_scheduler = scheduler_state

        if scheduler_state["is_leader"]:
            logger.info(
                "Scheduler Online actif : execution toutes les 5 minutes."
            )
        else:
            logger.info(
                "Ce processus FastAPI n'est pas responsable du scheduler."
            )

        # 3. Application disponible
        yield

    finally:
        # 4. Arrêt propre du scheduler
        if scheduler_state is not None:
            stop_online_scheduler(scheduler_state)

        # 5. Fermeture des connexions SQLAlchemy
        engine.dispose()

        logger.info("Application ScroliTok arretee proprement.")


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
        "database": "connected",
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
