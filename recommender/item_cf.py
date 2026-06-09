"""
Item-Based Collaborative Filtering model.

Computes item-item cosine similarity from a user-movie ratings matrix
and uses it to predict ratings and generate recommendations.

Algorithm overview:
  1. Mean-center the user-movie matrix (subtract each user's average)
  2. Compute cosine similarity between every pair of movies
  3. To predict a rating: weighted average of the user's existing ratings,
     weighted by similarity to the target movie
  4. To recommend: predict ratings for all unrated movies, return top-n
"""

import pickle
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ItemBasedCF:
    """
    Item-Based Collaborative Filtering recommender.

    Uses cosine similarity between item rating vectors to find
    similar movies, predict ratings, and generate personalised
    recommendations.

    Attributes:
        item_sim_df:       DataFrame of item-item cosine similarities.
        user_movie_matrix: The original (users × movies) rating matrix.
        movies_df:         Movie metadata (movie_id, title, year, genres).
        user_means:        Per-user average rating, used for mean-centering.
        K:                 Number of similar-item neighbours to consider.
    """

    def __init__(self, K: int = 20) -> None:
        self.K: int = K
        self.item_sim_df: Optional[pd.DataFrame] = None
        self.user_movie_matrix: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.user_means: Optional[pd.Series] = None
        self._mean_centered: Optional[pd.DataFrame] = None

    # ── 1. Fit ───────────────────────────────────────────────────────────────

    def fit(self, user_movie_matrix: pd.DataFrame, movies_df: pd.DataFrame) -> None:
        """
        Compute the item-item cosine similarity matrix.

        Steps:
          1. Store the raw matrix and movie metadata.
          2. Mean-center per user (subtract each user's average rating).
          3. Compute cosine similarity between all item-pair vectors.

        Args:
            user_movie_matrix: (users × movies) pivot matrix (0 = unrated).
            movies_df:         Movie metadata DataFrame.
        """
        print("🔧 Fitting Item-Based CF model ...")
        start = time.time()

        self.user_movie_matrix = user_movie_matrix
        self.movies_df = movies_df

        # Mean-center: replace 0 with NaN, compute per-user mean, subtract
        matrix = user_movie_matrix.replace(0, np.nan)
        self.user_means = matrix.mean(axis=1)
        self._mean_centered = matrix.sub(self.user_means, axis=0).fillna(0)

        # Cosine similarity (items are columns → transpose to make items rows)
        print("   Computing cosine similarity matrix ...")
        item_vectors = self._mean_centered.T.values  # shape: (n_movies, n_users)
        sim_matrix = cosine_similarity(item_vectors)

        self.item_sim_df = pd.DataFrame(
            sim_matrix,
            index=user_movie_matrix.columns,
            columns=user_movie_matrix.columns,
        )

        elapsed = time.time() - start
        n_items = len(user_movie_matrix.columns)
        print(f"   ✅ Similarity matrix computed: {n_items} × {n_items}")
        print(f"   ⏱  Elapsed: {elapsed:.1f}s")

    # ── 2. Predict Rating ────────────────────────────────────────────────────

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """
        Predict a user's rating for a specific movie.

        Uses a weighted average of the user's existing ratings for the
        top-K most similar movies, weighted by cosine similarity.

        Args:
            user_id:  The user to predict for.
            movie_id: The target movie.

        Returns:
            Predicted rating (clipped to 1–5 range).

        Raises:
            ValueError: If user_id or movie_id is not in the matrix.
        """
        self._ensure_fitted()

        if user_id not in self.user_movie_matrix.index:
            raise ValueError(f"User {user_id} not found in the matrix.")
        if movie_id not in self.user_movie_matrix.columns:
            raise ValueError(f"Movie {movie_id} not found in the matrix.")

        # User's actual ratings (non-zero entries)
        user_ratings = self.user_movie_matrix.loc[user_id]
        rated_mask = user_ratings > 0
        rated_movies = user_ratings[rated_mask]

        if rated_movies.empty:
            # Cold-start: return global average
            return float(self.user_means.mean())

        # Similarities between target movie and all rated movies
        sims = self.item_sim_df.loc[movie_id, rated_movies.index]

        # Take top-K most similar
        top_k_idx = sims.abs().nlargest(self.K).index
        top_k_sims = sims[top_k_idx]
        top_k_ratings = rated_movies[top_k_idx]

        denom = top_k_sims.abs().sum()
        if denom == 0:
            return float(self.user_means.get(user_id, 3.0))

        prediction = (top_k_sims * top_k_ratings).sum() / denom
        return float(np.clip(prediction, 1.0, 5.0))

    # ── 3. Recommend ─────────────────────────────────────────────────────────

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Generate top-n movie recommendations for a user.

        Scores all unrated movies and returns the highest predicted ratings.

        Args:
            user_id: The user to recommend for.
            n:       Number of recommendations to return.

        Returns:
            DataFrame with columns: movie_id, title, genres, predicted_rating.
        """
        self._ensure_fitted()

        if user_id not in self.user_movie_matrix.index:
            raise ValueError(f"User {user_id} not found in the matrix.")

        user_ratings = self.user_movie_matrix.loc[user_id]
        unrated = user_ratings[user_ratings == 0].index.tolist()

        if not unrated:
            print(f"   ⚠️  User {user_id} has rated every movie!")
            return pd.DataFrame(columns=["movie_id", "title", "genres", "predicted_rating"])

        # Predict ratings for all unrated movies
        predictions = []
        for mid in unrated:
            try:
                pred = self.predict_rating(user_id, mid)
                predictions.append({"movie_id": mid, "predicted_rating": pred})
            except ValueError:
                continue

        if not predictions:
            return pd.DataFrame(columns=["movie_id", "title", "genres", "predicted_rating"])

        result = pd.DataFrame(predictions)
        result = result.sort_values("predicted_rating", ascending=False).head(n)

        # Merge with movie metadata
        if self.movies_df is not None:
            result = result.merge(
                self.movies_df[["movie_id", "title", "genres"]],
                on="movie_id",
                how="left",
            )

        result = result[["movie_id", "title", "genres", "predicted_rating"]].reset_index(drop=True)
        return result

    # ── 4. Similar Movies ────────────────────────────────────────────────────

    def similar_movies(self, movie_id_or_title: Union[int, str], n: int = 10) -> pd.DataFrame:
        """
        Find the most similar movies to a given movie.

        Args:
            movie_id_or_title: Either an integer movie_id or a title
                               substring to search for.
            n:                 Number of similar movies to return.

        Returns:
            DataFrame with columns: movie_id, title, genres, similarity.
        """
        self._ensure_fitted()

        movie_id = self._resolve_movie(movie_id_or_title)

        if movie_id not in self.item_sim_df.index:
            raise ValueError(f"Movie {movie_id} not found in the similarity matrix.")

        sims = self.item_sim_df[movie_id].drop(movie_id).sort_values(ascending=False).head(n)

        result = pd.DataFrame({
            "movie_id": sims.index,
            "similarity": sims.values,
        })

        if self.movies_df is not None:
            result = result.merge(
                self.movies_df[["movie_id", "title", "genres"]],
                on="movie_id",
                how="left",
            )

        result = result[["movie_id", "title", "genres", "similarity"]].reset_index(drop=True)
        return result

    # ── 5. Save / Load ───────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """
        Save the model artifacts to a pickle file.

        Args:
            path: File path to save to (e.g. models/item_cf.pkl).
        """
        self._ensure_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "item_sim_df": self.item_sim_df,
            "user_movie_matrix": self.user_movie_matrix,
            "movies_df": self.movies_df,
            "user_means": self.user_means,
            "K": self.K,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"💾 Item-CF model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "ItemBasedCF":
        """
        Load a previously saved model from disk.

        Args:
            path: Path to the saved pickle file.

        Returns:
            A fitted ItemBasedCF instance.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, "rb") as f:
            data = pickle.load(f)

        model = cls(K=data.get("K", 20))
        model.item_sim_df = data["item_sim_df"]
        model.user_movie_matrix = data["user_movie_matrix"]
        model.movies_df = data["movies_df"]
        model.user_means = data["user_means"]
        return model

    # ── Private helpers ──────────────────────────────────────────────────────

    def _ensure_fitted(self) -> None:
        """Raise RuntimeError if the model has not been fitted yet."""
        if self.item_sim_df is None:
            raise RuntimeError(
                "Model not fitted. Call .fit(user_movie_matrix, movies_df) first."
            )

    def _resolve_movie(self, movie_id_or_title: Union[int, str]) -> int:
        """
        Resolve a movie identifier to a movie_id.

        Accepts an integer (used directly) or a string (matched as a
        case-insensitive substring against movie titles).

        Args:
            movie_id_or_title: Integer movie_id or title substring.

        Returns:
            The resolved movie_id.

        Raises:
            ValueError: If no matching movie is found.
        """
        if isinstance(movie_id_or_title, (int, np.integer)):
            return int(movie_id_or_title)

        if self.movies_df is None:
            raise ValueError("Movie metadata not available. Cannot search by title.")

        query = str(movie_id_or_title).lower()
        matches = self.movies_df[
            self.movies_df["title"].str.lower().str.contains(query, na=False)
        ]

        if matches.empty:
            raise ValueError(f"No movie found matching '{movie_id_or_title}'.")

        # Return the first match
        movie_id = int(matches.iloc[0]["movie_id"])
        print(f"   🔍 Matched: '{matches.iloc[0]['title']}' (ID: {movie_id})")
        return movie_id
