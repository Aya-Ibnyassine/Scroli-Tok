import ast
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from tqdm import tqdm

from src.config import (
    BIG_MATRIX_PATH,
    ITEM_CATEGORIES_PATH,
    CAPTION_CATEGORY_PATH,
    INTERACTIONS_PATH,
    ITEMS_PATH,
    DATASET_STATS_PATH,
    create_directories,
)

CHUNK_SIZE = 500_000

INTERACTION_COLUMNS = [
    "user_id",
    "video_id",
    "timestamp",
    "play_duration",
    "video_duration",
    "watch_ratio",
]

SCHEMA = pa.schema([
    ("user_id", pa.int64()),
    ("video_id", pa.int64()),
    ("timestamp", pa.timestamp("ns", tz="UTC")),
    ("play_duration", pa.float32()),
    ("video_duration", pa.float32()),
    ("watch_ratio", pa.float32()),
])


# ==================================================
# 1. VALIDATION DES IDENTIFIANTS
# ==================================================

def valid_ids(values):

    return (
        values.notna()
        & np.isfinite(values)
        & (values >= 0)
        & (values < 2**32)
        & (values % 1 == 0)
    )


# ==================================================
# 2. NETTOYAGE DES INTERACTIONS
# ==================================================

def preprocess_interactions():

    print("\n1. Nettoyage des interactions...")

    total_rows = 0
    valid_rows = 0

    user_ids = set()
    video_ids = set()

    temp_path = INTERACTIONS_PATH.with_suffix(".tmp")

    reader = pd.read_csv(
        BIG_MATRIX_PATH,
        usecols=INTERACTION_COLUMNS,
        chunksize=CHUNK_SIZE,
    )

    with pq.ParquetWriter(
        temp_path,
        SCHEMA,
        compression="snappy",
    ) as writer:

        for chunk in tqdm(reader, desc="Preprocessing"):

            total_rows += len(chunk)

            # Conversion numerique
            chunk = chunk.apply(
                pd.to_numeric,
                errors="coerce",
            )

            # Conversion du timestamp
            dates = pd.to_datetime(
                chunk["timestamp"],
                unit="s",
                utc=True,
                errors="coerce",
            )

            # Verification des interactions
            mask = (
                np.isfinite(chunk.to_numpy()).all(axis=1)
                & valid_ids(chunk["user_id"])
                & valid_ids(chunk["video_id"])
                & (chunk["video_duration"] > 0)
                & (chunk["play_duration"] >= 0)
                & (chunk["watch_ratio"] >= 0)
                & dates.notna()
            )

            chunk = chunk.loc[mask].copy()

            if chunk.empty:
                continue

            chunk["timestamp"] = dates.loc[mask]

            # Types des colonnes
            chunk = chunk.astype({
                "user_id": "int64",
                "video_id": "int64",
                "play_duration": "float32",
                "video_duration": "float32",
                "watch_ratio": "float32",
            })

            valid_rows += len(chunk)

            user_ids.update(
                chunk["user_id"].unique().tolist()
            )

            video_ids.update(
                chunk["video_id"].unique().tolist()
            )

            # Conversion et sauvegarde Parquet
            table = pa.Table.from_pandas(
                chunk[INTERACTION_COLUMNS],
                schema=SCHEMA,
                preserve_index=False,
            )

            writer.write_table(table)

    if valid_rows == 0:
        raise ValueError("Aucune interaction valide.")

    temp_path.replace(INTERACTIONS_PATH)

    stats = {
        "total_interactions": total_rows,
        "valid_interactions": valid_rows,
        "removed_interactions": total_rows - valid_rows,
        "users": len(user_ids),
        "videos": len(video_ids),
    }

    print("\nInteractions conservees :", valid_rows)
    print("Interactions supprimees :", total_rows - valid_rows)
    print("Utilisateurs :", len(user_ids))
    print("Videos :", len(video_ids))

    return stats, video_ids


# ==================================================
# 3. NETTOYAGE DES IDENTIFIANTS DE METADONNEES
# ==================================================

def clean_metadata_ids(df):

    ids = pd.to_numeric(
        df["video_id"],
        errors="coerce",
    )

    mask = valid_ids(ids)

    removed = int((~mask).sum())

    df = df.loc[mask].copy()

    df["video_id"] = ids.loc[mask].astype("int64")

    return df, removed


# ==================================================
# 4. PREPARATION DES CATEGORIES NUMERIQUES
# ==================================================

def preprocess_categories():

    print("\n2. Preparation des categories numeriques...")

    df = pd.read_csv(ITEM_CATEGORIES_PATH)

    df, invalid_ids = clean_metadata_ids(df)

    categories = defaultdict(set)

    for row in df.itertuples(index=False):

        tags = ast.literal_eval(str(row.feat))

        if not isinstance(tags, list):
            raise ValueError(
                f"Tags invalides pour la video {row.video_id}"
            )

        if any(
            type(tag) is not int or tag < 0
            for tag in tags
        ):
            raise ValueError(
                f"Identifiant de tag invalide : {row.video_id}"
            )

        categories[row.video_id].update(tags)

    all_tags = set()

    for tags in categories.values():
        all_tags.update(tags)

    print("Nombre de tags distincts :", len(all_tags))
    print("Identifiants invalides :", invalid_ids)

    return categories


# ==================================================
# 5. PREPARATION DES METADONNEES TEXTUELLES
# ==================================================

def unique_values(values):

    return sorted({
        str(value).strip()
        for value in values.dropna()
        if str(value).strip()
    })


def preprocess_captions():

    print("\n3. Preparation des descriptions...")

    df = pd.read_csv(
        CAPTION_CATEGORY_PATH,
        engine="python",
        encoding="utf-8",
        on_bad_lines="error",
    )

    df, invalid_ids = clean_metadata_ids(df)

    duplicate_ids = int(
        df["video_id"].duplicated().sum()
    )

    text_columns = [
        "caption",
        "manual_cover_text",
        "topic_tag",
        "first_level_category_name",
        "second_level_category_name",
        "third_level_category_name",
    ]

    # Regroupement des metadonnees par video
    grouped = (
        df.groupby("video_id")[text_columns]
        .agg(unique_values)
    )

    print("Identifiants invalides :", invalid_ids)
    print("Lignes supplementaires dupliquees :", duplicate_ids)
    print("Videos avec metadonnees :", len(grouped))

    return grouped.to_dict(orient="index")


# ==================================================
# 6. FUSION DES METADONNEES
# ==================================================

def build_items(video_ids, numeric_categories, captions):

    print("\n4. Construction du catalogue des videos...")

    records = []

    for video_id in tqdm(
        sorted(video_ids),
        desc="Preparation videos",
    ):

        metadata = captions.get(video_id, {})

        tags = sorted(
            numeric_categories.get(video_id, set())
        )

        first = metadata.get(
            "first_level_category_name", []
        )

        second = metadata.get(
            "second_level_category_name", []
        )

        third = metadata.get(
            "third_level_category_name", []
        )

        caption = " ".join(
            metadata.get("caption", [])
        )

        cover_text = " ".join(
            metadata.get("manual_cover_text", [])
        )

        topic_tag = " ".join(
            metadata.get("topic_tag", [])
        )

        # Combinaison des informations textuelles
        description = " ".join(
            part
            for part in [caption, cover_text, topic_tag]
            if part
        )

        # Representation commune des categories
        categories = [
            f"tag:{tag}" for tag in tags
        ]

        for level, values in [
            ("level1", first),
            ("level2", second),
            ("level3", third),
        ]:

            categories.extend(
                f"{level}:{value}"
                for value in values
                if value.upper() != "UNKNOWN"
            )

        records.append({
            "video_id": video_id,
            "categories": categories,
            "description": description,
            "numeric_tags": tags,
            "caption": caption,
            "manual_cover_text": cover_text,
            "topic_tag": topic_tag,
            "first_level_category_name": " | ".join(first),
            "second_level_category_name": " | ".join(second),
            "third_level_category_name": " | ".join(third),
        })

    items = pd.DataFrame(records)

    items.to_parquet(
        ITEMS_PATH,
        index=False,
        compression="snappy",
    )

    print("\nNombre de videos preparees :", len(items))

    print(
        "Descriptions vides :",
        int(items["description"].eq("").sum())
    )

    print(
        "Videos sans categories :",
        int(items["categories"].map(len).eq(0).sum())
    )

    return items


# ==================================================
# 7. PROGRAMME PRINCIPAL
# ==================================================

def main():

    create_directories()

    stats, video_ids = preprocess_interactions()

    numeric_categories = preprocess_categories()

    captions = preprocess_captions()

    items = build_items(
        video_ids,
        numeric_categories,
        captions,
    )

    stats["items"] = len(items)

    stats["numeric_tags"] = len({
        tag
        for tags in numeric_categories.values()
        for tag in tags
    })

    stats["empty_descriptions"] = int(
        items["description"].eq("").sum()
    )

    stats["items_without_categories"] = int(
        items["categories"].map(len).eq(0).sum()
    )

    # Sauvegarde des statistiques
    with open(
        DATASET_STATS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            stats,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 55)
    print("PREPROCESSING TERMINE AVEC SUCCES")
    print("=" * 55)

    print(json.dumps(
        stats,
        indent=4,
        ensure_ascii=False,
    ))

    print("\nFichiers generes :")
    print(INTERACTIONS_PATH)
    print(ITEMS_PATH)
    print(DATASET_STATS_PATH)


if __name__ == "__main__":
    main()
