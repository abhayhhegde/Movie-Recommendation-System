"""
Streamlit Web UI for the Movie Recommendation System.

A multi-tab application providing:
  - 🏆 Top Movies: Bayesian-ranked movie charts
  - 🎯 Recommendations: Personalised picks via Item-CF or SVD
  - 🔍 Similar Movies: Find movies like one you love
  - 📊 Dataset Explorer: Interactive data visualisations

Usage:
    streamlit run app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── Project setup ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from recommender.data_loader import DataLoader
from recommender.item_cf import ItemBasedCF
from recommender.svd_model import SVDRecommender
from recommender.utils import GENRE_NAMES, bayesian_average

# ── Paths ────────────────────────────────────────────────────────────────────
MODELS_DIR = PROJECT_ROOT / "models"
ITEM_CF_PATH = MODELS_DIR / "item_cf.pkl"
SVD_MODEL_PATH = MODELS_DIR / "svd_model.pkl"


# ══════════════════════════════════════════════════════════════════════════════
#  DATA & MODEL LOADING (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading dataset …")
def load_data():
    """Load and cache all dataset DataFrames."""
    dl = DataLoader()
    dl.download()
    ratings = dl.load_ratings()
    movies = dl.load_movies()
    users = dl.load_users()
    stats = dl.get_stats()
    return ratings, movies, users, stats


@st.cache_resource(show_spinner="Loading Item-CF model …")
def load_item_cf():
    """Load the pre-trained Item-CF model."""
    try:
        return ItemBasedCF.load(ITEM_CF_PATH)
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner="Loading SVD model …")
def load_svd():
    """Load the pre-trained SVD model."""
    try:
        return SVDRecommender.load(SVD_MODEL_PATH)
    except FileNotFoundError:
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=" Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        border: 1px solid #475569;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #f1f5f9 !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(30, 41, 59, 0.5);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
        color: white !important;
    }

    /* Card container */
    .movie-card {
        background: linear-gradient(135deg, #1e293b, #334155);
        border: 1px solid #475569;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.2);
    }

    .movie-title {
        color: #f1f5f9;
        font-size: 1.1em;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .movie-meta {
        color: #94a3b8;
        font-size: 0.85em;
    }
    .movie-rating {
        color: #fbbf24;
        font-size: 1.2em;
        font-weight: 700;
    }
    .movie-genres {
        display: inline-block;
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75em;
        margin: 2px 2px;
    }

    /* Stats card */
    .stat-card {
        background: linear-gradient(135deg, #1e293b, #334155);
        border: 1px solid #475569;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .stat-value {
        font-size: 2.2em;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        color: #94a3b8;
        font-size: 0.9em;
        margin-top: 4px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        border-right: 1px solid #334155;
    }
    section[data-testid="stSidebar"] .stMarkdown h1 {
        background: linear-gradient(135deg, #6366f1, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Divider */
    hr {
        border-color: #334155;
    }

    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA & MODELS
# ══════════════════════════════════════════════════════════════════════════════

ratings, movies, users, stats = load_data()
item_cf_model = load_item_cf()
svd_model = load_svd()

models_loaded = item_cf_model is not None and svd_model is not None


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("# 🎬 Movie Recommender")
    st.markdown(
        "Discover great movies with AI-powered recommendations "
        "using **Item-Based CF** and **SVD** models."
    )
    st.divider()

    if models_loaded:
        st.success(" Models Loaded")
    else:
        st.warning(" Models not found. Run `python train.py` first.")

    st.divider()
    n_recs = st.slider("Number of recommendations", 5, 20, 10, key="n_recs_slider")

    st.divider()
    st.caption("💡 **Tip:** For dark/light theme, go to Settings → Theme")
    st.caption(f" Dataset: MovieLens 100K · {stats['n_ratings']:,} ratings")


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def render_movie_card(title: str, year: int, genres: str, rating: float, label: str = "Predicted Rating") -> None:
    """Render a styled movie card using HTML."""
    genre_badges = "".join(
        f'<span class="movie-genres">{g.strip()}</span>'
        for g in genres.split("|") if g.strip()
    )
    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-title">{title}</div>
        <div class="movie-meta">{year} · {genre_badges}</div>
        <div class="movie-rating">⭐ {rating:.2f} <span style="color:#94a3b8;font-size:0.6em">/ 5 ({label})</span></div>
    </div>
    """, unsafe_allow_html=True)


def render_stat_card(value: str, label: str) -> None:
    """Render a styled stat card using HTML."""
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def get_bayesian_rankings(genre_filter=None):
    """Compute Bayesian-ranked movie list with optional genre filter."""
    movie_stats = ratings.groupby("movie_id").agg(
        n_ratings=("rating", "count"),
        avg_rating=("rating", "mean"),
    ).reset_index()

    merged = movie_stats.merge(movies, on="movie_id", how="left")
    global_mean = ratings["rating"].mean()
    merged["bayesian_avg"] = merged.apply(
        lambda r: bayesian_average(r["n_ratings"], r["avg_rating"], m=50, C=global_mean),
        axis=1,
    )

    if genre_filter:
        mask = merged["genres"].apply(
            lambda g: any(gf in g for gf in genre_filter)
        )
        merged = merged[mask]

    return merged.sort_values("bayesian_avg", ascending=False).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 Top Movies",
    "🎯 Recommendations",
    "🔍 Similar Movies",
    "📊 Dataset Explorer",
])


# ── Tab 1: Top Movies ───────────────────────────────────────────────────────
with tab1:
    st.header("🏆 Top Rated Movies")
    st.caption("Ranked by Bayesian-adjusted average rating (minimum 50 ratings)")

    # Genre filter in sidebar context
    all_genres = sorted(set(
        g for genres_str in movies["genres"].dropna()
        for g in genres_str.split("|") if g and g != "Unknown"
    ))
    selected_genres = st.multiselect(
        " Filter by genre", all_genres, key="top_genre_filter"
    )

    ranked = get_bayesian_rankings(selected_genres if selected_genres else None)
    top_20 = ranked.head(20).copy()
    top_20.insert(0, "Rank", range(1, len(top_20) + 1))

    # Display table
    display_df = top_20[["Rank", "title", "year", "genres", "avg_rating", "n_ratings", "bayesian_avg"]].copy()
    display_df.columns = ["Rank", "Title", "Year", "Genres", "Avg Rating", "# Ratings", "Bayesian Avg"]
    display_df["Avg Rating"] = display_df["Avg Rating"].round(2)
    display_df["Bayesian Avg"] = display_df["Bayesian Avg"].round(2)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=600,
    )

    # Bar chart of top 10
    st.subheader("📊 Top 10 Movies by Bayesian Rating")
    chart_data = top_20.head(10).set_index("title")["bayesian_avg"]
    st.bar_chart(chart_data, use_container_width=True)


# ── Tab 2: Recommendations ──────────────────────────────────────────────────
with tab2:
    st.header("🎯 Recommendations For You")

    if not models_loaded:
        st.error("⚠️ Models not loaded. Run `python train.py` to train the models first.")
    else:
        col_user, col_model = st.columns([1, 1])

        with col_user:
            user_id = st.selectbox(
                "👤 Select User ID",
                options=sorted(users["user_id"].tolist()),
                index=0,
                key="rec_user_id",
            )

        with col_model:
            model_choice = st.radio(
                "🤖 Select Model",
                ["Item-Based CF", "SVD"],
                horizontal=True,
                key="rec_model",
            )

        # User profile
        user_info = users[users["user_id"] == user_id].iloc[0]
        st.divider()

        prof_cols = st.columns(4)
        with prof_cols[0]:
            st.metric("👤 User ID", user_id)
        with prof_cols[1]:
            st.metric("🎂 Age", user_info["age"])
        with prof_cols[2]:
            st.metric("⚧ Gender", "Male" if user_info["gender"] == "M" else "Female")
        with prof_cols[3]:
            st.metric("💼 Occupation", user_info["occupation"])

        # Watch history
        st.subheader("📺 Your Watch History")
        user_ratings = ratings[ratings["user_id"] == user_id].sort_values("rating", ascending=False)
        top_rated = user_ratings.head(8).merge(movies, on="movie_id", how="left")

        history_cols = st.columns(4)
        for i, (_, row) in enumerate(top_rated.iterrows()):
            with history_cols[i % 4]:
                render_movie_card(
                    row["title"], row.get("year", ""), row.get("genres", ""),
                    row["rating"], "Your Rating"
                )

        # Recommendations
        st.divider()
        st.subheader(f"🎯 Top {n_recs} Recommendations — {model_choice}")

        with st.spinner("Generating recommendations …"):
            if model_choice == "Item-Based CF":
                recs = item_cf_model.recommend(user_id, n=n_recs)
            else:
                recs = svd_model.recommend(user_id, n=n_recs, all_movies_df=movies)

        if recs.empty:
            st.info("No recommendations available for this user.")
        else:
            rec_cols = st.columns(2)
            for i, (_, row) in enumerate(recs.iterrows()):
                with rec_cols[i % 2]:
                    render_movie_card(
                        row.get("title", f"Movie {row['movie_id']}"),
                        row.get("year", ""),
                        row.get("genres", ""),
                        row["predicted_rating"],
                    )


# ── Tab 3: Similar Movies ───────────────────────────────────────────────────
with tab3:
    st.header("🔍 Find Similar Movies")

    if not models_loaded:
        st.error("⚠️ Models not loaded. Run `python train.py` to train the models first.")
    else:
        movie_titles = movies["title"].sort_values().tolist()
        selected_movie = st.selectbox(
            "🎬 Search for a movie",
            options=movie_titles,
            index=None,
            placeholder="Type to search ...",
            key="similar_search",
        )

        if selected_movie:
            # Show selected movie details
            movie_row = movies[movies["title"] == selected_movie].iloc[0]
            st.divider()

            st.markdown(f"""
            <div class="movie-card" style="border-left: 4px solid #6366f1;">
                <div class="movie-title" style="font-size:1.4em;">🎬 {movie_row['title']}</div>
                <div class="movie-meta" style="font-size:1em;">
                    Year: {movie_row['year']} · Genres: {movie_row['genres']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Similar movies
            st.subheader("🎯 Most Similar Movies")
            try:
                similar = item_cf_model.similar_movies(int(movie_row["movie_id"]), n=10)
                for _, row in similar.iterrows():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        title = row.get("title", f"Movie {row['movie_id']}")
                        genres = row.get("genres", "")
                        st.markdown(f"**{title}**")
                        st.caption(genres)
                    with col2:
                        sim_pct = max(0.0, min(1.0, row["similarity"]))
                        st.progress(sim_pct, text=f"{row['similarity']:.3f}")
            except (ValueError, KeyError) as e:
                st.error(f"Could not find similar movies: {e}")


# ── Tab 4: Dataset Explorer ─────────────────────────────────────────────────
with tab4:
    st.header("📊 Dataset Explorer")

    # Stats cards
    stat_cols = st.columns(4)
    with stat_cols[0]:
        render_stat_card(f"{stats['n_users']:,}", "Users")
    with stat_cols[1]:
        render_stat_card(f"{stats['n_movies']:,}", "Movies")
    with stat_cols[2]:
        render_stat_card(f"{stats['n_ratings']:,}", "Ratings")
    with stat_cols[3]:
        render_stat_card(f"{stats['matrix_sparsity']:.1f}%", "Sparsity")

    st.divider()

    # Rating distribution
    st.subheader("⭐ Rating Distribution")
    rating_dist = ratings["rating"].value_counts().sort_index()
    st.bar_chart(rating_dist, use_container_width=True)

    # Ratings per genre
    st.subheader("🎭 Ratings per Genre")
    genre_counts = {}
    for _, row in movies.iterrows():
        if pd.isna(row["genres"]):
            continue
        for g in row["genres"].split("|"):
            g = g.strip()
            if g and g != "Unknown":
                movie_ratings = ratings[ratings["movie_id"] == row["movie_id"]]
                genre_counts[g] = genre_counts.get(g, 0) + len(movie_ratings)

    if genre_counts:
        genre_df = pd.DataFrame(
            sorted(genre_counts.items(), key=lambda x: x[1], reverse=True),
            columns=["Genre", "Ratings"],
        ).set_index("Genre")
        st.bar_chart(genre_df, use_container_width=True)

    # Top 10 most active users
    st.subheader("👥 Top 10 Most Active Users")
    active_users = (
        ratings.groupby("user_id")
        .size()
        .reset_index(name="n_ratings")
        .sort_values("n_ratings", ascending=False)
        .head(10)
    )
    active_users["user_id"] = active_users["user_id"].astype(str)
    chart_active = active_users.set_index("user_id")
    st.bar_chart(chart_active, use_container_width=True)

    # Genre heatmap — average rating by genre
    st.subheader("🌡️ Average Rating by Genre")
    genre_ratings = []
    for _, row in movies.iterrows():
        if pd.isna(row["genres"]):
            continue
        movie_avg = ratings[ratings["movie_id"] == row["movie_id"]]["rating"].mean()
        for g in row["genres"].split("|"):
            g = g.strip()
            if g and g != "Unknown":
                genre_ratings.append({"genre": g, "avg_rating": movie_avg})

    if genre_ratings:
        genre_rating_df = pd.DataFrame(genre_ratings)
        genre_avg = genre_rating_df.groupby("genre")["avg_rating"].mean().sort_values(ascending=False)
        genre_heatmap = pd.DataFrame(genre_avg).T

        st.dataframe(
            genre_heatmap.style.background_gradient(cmap="YlOrRd", axis=1).format("{:.2f}"),
            use_container_width=True,
        )
