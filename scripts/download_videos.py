import csv
import os
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "")
VIDEOS_DIR = Path("frontend/assets/videos")
CSV_PATH = Path("data/demo/videos.csv")

# Les 31 catégories alignées exactement avec auth.js et pages.js
CATEGORIES = {
    "Technology": "coding computer technology",
    "Cooking": "cooking kitchen food",
    "Sport": "fitness workout sport",
    "Football": "football soccer match",
    "Travel": "nature landscape travel",
    "Music": "music guitar piano",
    "Comedy": "funny cat dog",
    "Cinema": "cinema movie film camera",
    "Education": "study books classroom science",
    "Gaming": "video game gaming controller",
    "Nature": "forest mountain waterfall nature",
    "Animals": "wildlife animals birds",
    "Fashion": "fashion style clothing model",
    "Beauty": "makeup skincare beauty",
    "Fitness": "gym running yoga exercise",
    "Health": "healthy food meditation wellness",
    "Science": "laboratory chemistry space science",
    "Finance": "business money finance chart",
    "Automotive": "car driving road vehicle",
    "Art": "painting drawing sculpture art",
    "Photography": "camera photography lens studio",
    "Dance": "dancing hip hop ballet dance",
    "Books": "reading library books pages",
    "DIY": "crafts woodworking handmade diy",
    "Parenting": "family baby playing park",
    "Home": "interior design modern house",
    "News": "city traffic world globe",
    "Lifestyle": "coffee morning routine lifestyle",
    "Animation": "3d animation abstract motion",
    "Culture": "architecture museum traditional culture",
    "History": "ancient ruins castle monument",
}

# 2 vidéos par catégorie x 31 catégories = 62 vidéos (cible 40 à 80 vidéos)
# Note : l'API Pixabay exige per_page >= 3 ; on prend les 2 premiers résultats valides.
VIDEOS_PER_CATEGORY = 2


def clean_existing_videos():
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    for mp4_file in VIDEOS_DIR.glob("demo_*.mp4"):
        mp4_file.unlink()


def download_from_pixabay():
    if not PIXABAY_API_KEY:
        print("Ajoute PIXABAY_API_KEY dans ton fichier .env")
        return

    clean_existing_videos()
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    counter = 1

    for category, query in CATEGORIES.items():
        url = "https://pixabay.com/api/videos/"
        params = {
            "key": PIXABAY_API_KEY,
            "q": query,
            "per_page": max(3, VIDEOS_PER_CATEGORY + 1),
        }
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        hits = res.json().get("hits", [])

        added_for_category = 0
        for hit in hits:
            if added_for_category >= VIDEOS_PER_CATEGORY:
                break

            videos_dict = hit.get("videos", {})
            chosen = videos_dict.get("medium") or videos_dict.get("small") or videos_dict.get("tiny")
            if not chosen or not chosen.get("url"):
                continue

            video_id = f"demo_{counter:03d}"
            filename = f"{video_id}.mp4"
            local_path = VIDEOS_DIR / filename

            v_res = requests.get(chosen["url"], timeout=30)
            v_res.raise_for_status()
            local_path.write_bytes(v_res.content)

            duration = float(hit.get("duration") or 15.0)
            if duration <= 0:
                duration = 15.0

            tags_raw = hit.get("tags", "")
            tags_formatted = "|".join(
                [t.strip().lower().replace(" ", "_") for t in tags_raw.split(",") if t.strip()]
            ) or f"{category.lower()}|demo"

            rows.append({
                "video_id": video_id,
                "title": f"{category} Clip #{added_for_category + 1}",
                "description": f"Vidéo de démonstration {category} ({hit.get('user', 'Pixabay')})",
                "category": category,
                "tags": tags_formatted,
                "duration": duration,
                "video_path": f"frontend/assets/videos/{filename}",
                "thumbnail_path": "",
                "source_url": hit.get("pageURL", "https://pixabay.com/videos/"),
                "license": "Pixabay Content License",
            })
            counter += 1
            added_for_category += 1

        print(f"[{category}] {added_for_category} vidéo(s) téléchargée(s)")

    fieldnames = [
        "video_id", "title", "description", "category", "tags",
        "duration", "video_path", "thumbnail_path", "source_url", "license",
    ]
    with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Terminé : {len(rows)} vidéos sur {len(CATEGORIES)} catégories enregistrées dans {CSV_PATH}")


if __name__ == "__main__":
    download_from_pixabay()