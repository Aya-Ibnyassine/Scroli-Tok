import csv
import os
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()

PIXABAY_API_KEY = os.getenv("PIXABAY_API_KEY", "")
VIDEOS_DIR = Path("frontend/assets/videos")
CSV_PATH = Path("data/demo/videos.csv")

CATEGORIES = {
    "Technology": "coding computer technology",
    "Cooking": "cooking kitchen food",
    "Sport": "fitness workout sport",
    "Travel": "nature landscape travel",
    "Music": "music guitar piano",
    "Comedy": "funny cat dog"
}

VIDEOS_PER_CATEGORY = 5


def download_from_pixabay():
    if not PIXABAY_API_KEY:
        print("Ajoute PIXABAY_API_KEY dans ton fichier .env")
        return

    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    counter = 1

    for category, query in CATEGORIES.items():
        url = "https://pixabay.com/api/videos/"
        params = {
            "key": PIXABAY_API_KEY,
            "q": query,
            "per_page": VIDEOS_PER_CATEGORY
        }
        res = requests.get(url, params=params, timeout=20)
        res.raise_for_status()
        hits = res.json().get("hits", [])

        for hit in hits:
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
            tags_raw = hit.get("tags", "")
            tags_formatted = "|".join(
                [t.strip().lower().replace(" ", "_") for t in tags_raw.split(",") if t.strip()]
            ) or f"{category.lower()}|demo"

            rows.append({
                "video_id": video_id,
                "title": f"{category} Clip #{counter}",
                "description": f"Vidéo de démonstration {category} ({hit.get('user', 'Pixabay')})",
                "category": category,
                "tags": tags_formatted,
                "duration": duration,
                "video_path": f"frontend/assets/videos/{filename}",
                "thumbnail_path": "",
                "source_url": hit.get("pageURL", "https://pixabay.com/videos/"),
                "license": "Pixabay Content License"
            })
            counter += 1

    fieldnames = [
        "video_id", "title", "description", "category", "tags",
        "duration", "video_path", "thumbnail_path", "source_url", "license"
    ]
    with open(CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Terminé : {len(rows)} vidéos enregistrées dans {CSV_PATH}")


if __name__ == "__main__":
    download_from_pixabay()