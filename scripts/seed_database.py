import argparse
import csv
import math
import re

from pathlib import Path
from urllib.parse import quote

from sqlalchemy import select, inspect, text

from app.database import Base, engine, SessionLocal
from app.models import Video


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "demo" / "videos.csv"

REQUIRED_COLUMNS = {
    "video_id",
    "title",
    "description",
    "category",
    "tags",
    "duration",
    "video_path",
    "thumbnail_path",
    "source_url",
    "license"
}


# ==========================================
# Mise à jour du schéma SQLite
# ==========================================

def ensure_video_schema():

    Base.metadata.create_all(bind=engine)

    columns = {
        column["name"]
        for column in inspect(engine).get_columns("videos")
    }

    required = {"video_id", "source_url", "license"}

    if required.issubset(columns):
        return

    # L'ancien catalogue doit être vide
    with engine.begin() as connection:

        count = connection.execute(
            text("SELECT COUNT(*) FROM videos")
        ).scalar_one()

        if count != 0:
            raise RuntimeError(
                "Ancien catalogue non vide. "
                "Migration manuelle nécessaire."
            )

        # Recréer uniquement la table videos vide
        Video.__table__.drop(connection)
        Video.__table__.create(connection)

    print("Schema videos mis a jour.")


# ==========================================
# Normalisation des chemins locaux
# ==========================================

def asset_path(value, folder):

    value = value.strip().replace("\\", "/")

    if not value:
        raise ValueError("Chemin de fichier vide")

    prefixes = (
        f"frontend/assets/{folder}/",
        f"/assets/{folder}/",
        f"assets/{folder}/"
    )

    for prefix in prefixes:
        if value.startswith(prefix):
            value = value[len(prefix):]
            break

    parts = value.split("/")

    if (
        any(part in ("", ".", "..") for part in parts)
        or ":" in value
        or "?" in value
        or "#" in value
        or "%" in value
    ):
        raise ValueError(f"Chemin invalide : {value}")

    directory = (
        ROOT / "frontend" / "assets" / folder
    ).resolve()

    local_file = (directory / value).resolve()

    if not local_file.is_relative_to(directory):
        raise ValueError("Chemin hors du dossier autorise")

    if not local_file.is_file():
        print(f"ATTENTION : fichier absent : {local_file}")

    return f"/assets/{folder}/{quote(value, safe='/')}"


# ==========================================
# Importation du catalogue
# ==========================================

def seed_videos():

    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Catalogue introuvable : {CSV_PATH}"
        )

    inserted = 0
    updated = 0
    seen_ids = set()

    with SessionLocal() as db:

        with CSV_PATH.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            missing = REQUIRED_COLUMNS - set(
                reader.fieldnames or []
            )

            if missing:
                raise ValueError(
                    f"Colonnes manquantes : {sorted(missing)}"
                )

            for line_number, row in enumerate(reader, start=2):

                try:

                    video_id = row["video_id"].strip()

                    if not re.fullmatch(
                        r"demo_\d+", video_id
                    ):
                        raise ValueError(
                            f"Identifiant invalide : {video_id}"
                        )

                    if video_id in seen_ids:
                        raise ValueError(
                            f"Identifiant duplique : {video_id}"
                        )

                    seen_ids.add(video_id)

                    duration = float(row["duration"])

                    if (
                        not math.isfinite(duration)
                        or duration <= 0
                    ):
                        raise ValueError("Duree invalide")

                    tags = [
                        tag.strip()
                        for tag in row["tags"].split("|")
                        if tag.strip()
                    ]

                    title = row["title"].strip()
                    category = row["category"].strip()
                    source_url = row["source_url"].strip()
                    license_name = row["license"].strip()

                    if not all([
                        title,
                        category,
                        source_url,
                        license_name
                    ]):
                        raise ValueError(
                            "Metadonnees obligatoires manquantes"
                        )

                    thumbnail = row["thumbnail_path"].strip()

                    values = {
                        "title": title,
                        "description": (
                            row["description"].strip() or None
                        ),
                        "category": category,
                        "tags": tags,
                        "duration_seconds": duration,
                        "video_url": asset_path(
                            row["video_path"],
                            "videos"
                        ),
                        "thumbnail_url": (
                            asset_path(thumbnail, "thumbnails")
                            if thumbnail else None
                        ),
                        "source_url": source_url,
                        "license": license_name
                    }

                    video = db.scalar(
                        select(Video).where(
                            Video.video_id == video_id
                        )
                    )

                    if video is None:

                        video = Video(
                            video_id=video_id,
                            **values
                        )

                        db.add(video)
                        inserted += 1

                    else:

                        for key, value in values.items():
                            setattr(video, key, value)

                        updated += 1

                except (ValueError, TypeError, AttributeError) as exc:

                    raise ValueError(
                        f"Erreur CSV ligne {line_number}: {exc}"
                    ) from exc

        if not seen_ids:
            print("Catalogue vide : aucune video importee.")
            return

        db.commit()

    print("Importation terminee.")
    print(f"Videos ajoutees : {inserted}")
    print(f"Videos mises a jour : {updated}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--schema-only",
        action="store_true"
    )

    args = parser.parse_args()

    ensure_video_schema()

    if not args.schema_only:
        seed_videos()