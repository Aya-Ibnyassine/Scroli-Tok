"""
app.py
======
Application web interactive Streamlit du système de recommandation
"CHNO NTIYB ?" ("Qu'est-ce qu'on mange ?" en darija marocaine).

Lancement :
    streamlit run app.py

Prérequis : avoir exécuté au préalable, dans l'ordre :
    1. python -m src.preprocessing
    2. python -m src.content_based
    3. python -m src.collaborative
(voir le README pour le détail complet du pipeline).
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.collaborative import CollaborativeRecommender
from src.content_based import ContentBasedRecommender
from src.hybrid_recommender import HybridRecommender

st.set_page_config(
    page_title="CHNO NTIYB ?",
    page_icon="🍲",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------- #
# CHARGEMENT DES DONNEES ET DES MODELES (mis en cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _load_dataframes():
    recipes_df = pd.read_parquet(config.RECIPES_CLEAN_PATH)
    train_df = pd.read_parquet(config.TRAIN_INTERACTIONS_PATH)
    popularity_df = joblib.load(config.POPULARITY_SCORES_PATH)
    return recipes_df, train_df, popularity_df


@st.cache_resource(show_spinner=False)
def _load_models():
    content_model = ContentBasedRecommender.load()
    collab_model = CollaborativeRecommender.load()
    return content_model, collab_model


def _artifacts_missing() -> list[str]:
    """Liste les artefacts requis qui n'existent pas encore sur disque."""
    required = [
        config.RECIPES_CLEAN_PATH,
        config.TRAIN_INTERACTIONS_PATH,
        config.POPULARITY_SCORES_PATH,
        config.CONTENT_MODEL_PATH,
        config.COLLAB_MODEL_PATH,
    ]
    return [str(p) for p in required if not p.exists()]


@st.cache_resource(show_spinner=False)
def _build_hybrid_engine():
    recipes_df, train_df, popularity_df = _load_dataframes()
    content_model, collab_model = _load_models()
    engine = HybridRecommender(content_model, collab_model, recipes_df, popularity_df, train_df)
    return engine, recipes_df, train_df


# --------------------------------------------------------------------------- #
# COMPOSANTS D'AFFICHAGE
# --------------------------------------------------------------------------- #
def _render_recipe_card(row: pd.Series, rank: int) -> None:
    with st.container(border=True):
        col_main, col_score = st.columns([4, 1])

        with col_main:
            st.markdown(f"### {rank}. {row['name'].title()}")
            tag_badges = " ".join(f"`{t}`" for t in (row["tags"][:5] if isinstance(row["tags"], list) else []))
            st.markdown(f"⏱️ **{int(row['minutes'])} min**  &nbsp;|&nbsp; {tag_badges}")

            if row["n_missing_ingredients"] == 0:
                st.success("✅ Vous avez déjà tous les ingrédients nécessaires !")
            else:
                missing = ", ".join(row["missing_ingredients"])
                st.warning(f"🛒 Ingrédients manquants ({row['n_missing_ingredients']}) : {missing}")

        with col_score:
            st.metric("Score global", f"{row['hybrid_score'] * 100:.0f}%")
            st.progress(min(max(row["hybrid_score"], 0.0), 1.0))

        with st.expander("Détails du score et des ingrédients"):
            c1, c2, c3 = st.columns(3)
            c1.metric("🥘 Ingrédients", f"{row['coverage_score'] * 100:.0f}%")
            c2.metric("🤝 Historique perso.", f"{row['collaborative_score'] * 100:.0f}%")
            c3.metric("⭐ Popularité", f"{row['popularity_score'] * 100:.0f}%")
            st.caption("Liste complète des ingrédients de la recette :")
            st.write(", ".join(row.get("all_ingredients", [])) or "Non disponible")


# --------------------------------------------------------------------------- #
# APPLICATION PRINCIPALE
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("🍲 CHNO NTIYB ?")
    st.caption(
        "*« Qu'est-ce qu'on mange ? »* — Dites-nous ce qu'il y a dans votre frigo, "
        "on s'occupe du reste."
    )

    missing = _artifacts_missing()
    if missing:
        st.error(
            "⚠️ Certains fichiers nécessaires n'ont pas été trouvés. "
            "Exécutez d'abord le pipeline d'entraînement complet :\n\n"
            "```bash\npython -m src.preprocessing\npython -m src.content_based\n"
            "python -m src.collaborative\n```"
        )
        with st.expander("Fichiers manquants"):
            for m in missing:
                st.code(m)
        st.stop()

    engine, recipes_df, train_df = _build_hybrid_engine()
    known_user_counts = train_df.groupby("user_id").size()

    # --------------------------------------------------------------------- #
    # SIDEBAR : SAISIE UTILISATEUR
    # --------------------------------------------------------------------- #
    with st.sidebar:
        st.header("👤 Votre profil")
        user_mode = st.radio(
            "Qui êtes-vous ?",
            options=["Nouvel utilisateur (découverte)", "Utilisateur existant (ID connu)"],
            index=0,
        )
        if user_mode == "Utilisateur existant (ID connu)":
            user_id = st.number_input("Votre identifiant utilisateur", min_value=0, step=1, value=0)
        else:
            user_id = -1  # sentinel garanti absent du train set -> cold start forcé

        st.divider()
        st.header("🧊 Votre frigo")
        ingredients_raw = st.text_area(
            "Vos ingrédients disponibles (séparés par des virgules, FR ou EN accepté)",
            placeholder="ex: poulet, oignon, ail, tomate, riz",
            height=100,
        )
        preference_text = st.text_input(
            "Envie particulière (optionnel)",
            placeholder="ex: plat marocain épicé, dessert rapide, léger...",
        )

        st.divider()
        st.header("⚙️ Contraintes")
        max_time = st.slider("Temps de préparation maximum (minutes)", 5, 180, 60, step=5)
        max_missing = st.slider("Ingrédients manquants tolérés", 0, 5, config.DEFAULT_MAX_MISSING_INGREDIENTS)
        top_k = st.slider("Nombre de recommandations", 3, 20, config.DEFAULT_TOP_K)

        st.divider()
        st.header("🍽️ Préférences alimentaires")
        halal_only = st.checkbox("Halal uniquement")
        diet_options = ["vegetarian", "vegan", "gluten-free", "dairy-free", "low-carb"]
        selected_diet_tags = st.multiselect("Régimes spécifiques (tags recette)", options=diet_options)

        search_clicked = st.button("🔎 Trouver mes recettes", type="primary", use_container_width=True)

    # --------------------------------------------------------------------- #
    # STATUT UTILISATEUR (cold start ou non)
    # --------------------------------------------------------------------- #
    n_interactions = int(known_user_counts.get(user_id, 0))
    is_cold = n_interactions < config.COLD_START_MIN_INTERACTIONS
    status_col1, status_col2 = st.columns(2)
    with status_col1:
        if is_cold:
            st.info("🆕 **Mode découverte** : recommandations basées sur vos ingrédients et la popularité générale.")
        else:
            st.success(f"✨ **Recommandations personnalisées** (basées sur {n_interactions} interactions passées).")
    with status_col2:
        st.metric("Recettes au catalogue", f"{len(recipes_df):,}".replace(",", " "))

    # --------------------------------------------------------------------- #
    # RECOMMANDATIONS
    # --------------------------------------------------------------------- #
    if search_clicked:
        user_ingredients = [tok.strip() for tok in ingredients_raw.split(",") if tok.strip()]
        if not user_ingredients:
            st.warning("Veuillez saisir au moins un ingrédient.")
            st.stop()

        with st.spinner("Recherche des meilleures recettes..."):
            results = engine.recommend(
                user_id=int(user_id),
                user_ingredients=user_ingredients,
                max_time=max_time,
                preference_text=preference_text,
                halal_only=halal_only,
                required_tags=selected_diet_tags or None,
                max_missing_ingredients=max_missing,
                top_k=top_k,
            )

        if results.empty:
            st.error(
                "😕 Aucune recette ne correspond à vos critères. "
                "Essayez d'augmenter le temps disponible, le nombre d'ingrédients "
                "manquants tolérés, ou d'ajouter des ingrédients."
            )
        else:
            ingredient_lookup = recipes_df.set_index("recipe_id")["ingredients"].to_dict()
            results["all_ingredients"] = results["recipe_id"].map(ingredient_lookup)

            st.subheader(f"🏆 {len(results)} recettes recommandées pour vous")
            for rank, (_, row) in enumerate(results.iterrows(), start=1):
                _render_recipe_card(row, rank)
    else:
        st.markdown(
            "👈 Renseignez votre frigo et vos contraintes dans le panneau de gauche, "
            "puis cliquez sur **Trouver mes recettes**."
        )


if __name__ == "__main__":
    main()
