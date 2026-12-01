from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import text

from app.database import Base, engine

# Importation nécessaire pour enregistrer les modèles
from app import models


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Création automatique des tables au démarrage
    Base.metadata.create_all(bind=engine)

    print("Base de donnees ScroliTok initialisee.")

    yield

    # Libération des connexions à l'arrêt
    engine.dispose()


app = FastAPI(
    title="ScroliTok API",
    description="Scrolli 3la goustek",
    version="1.0.0",
    lifespan=lifespan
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