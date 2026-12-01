from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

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


ROOT = Path(__file__).resolve().parents[1]

ASSETS_DIR = ROOT / "frontend" / "assets"


@asynccontextmanager
async def lifespan(app: FastAPI):

    Base.metadata.create_all(bind=engine)

    print("Base de donnees ScroliTok initialisee.")

    try:
        yield

    finally:
        engine.dispose()


app = FastAPI(
    title="ScroliTok API",
    description="Scrolli 3la goustek",
    version="1.0.0",
    lifespan=lifespan
)


# Intégration des routers
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(videos.router)
app.include_router(interactions.router)
app.include_router(dashboard.router)


# Fichiers multimédias
app.mount(
    "/assets",
    StaticFiles(directory=str(ASSETS_DIR)),
    name="assets"
)


@app.get("/")
def home():

    return {
        "application": "ScroliTok",
        "slogan": "Scrolli 3la goustek",
        "version": "1.0.0"
    }


@app.get("/health")
def health():

    with engine.connect() as connection:

        connection.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": "connected"
    }