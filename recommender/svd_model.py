"""
SVD-based recommender using scikit-surprise.

Uses Singular Value Decomposition (SVD) to learn latent factor
representations for users and movies. The learned factors capture
hidden preferences (e.g., a user's affinity for action movies) and
are used to predict ratings for unseen user-movie pairs.

scikit-surprise handles the heavy lifting: data loading, cross-validation,
training, and prediction.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.dump import dump as surprise_dump
from surprise.dump import load as surprise_load
from surprise.model_selection import cross_validate


class SVDRecommender:
    """
    SVD recommender powered by scikit-surprise.

    Trains an SVD matrix factorisation model on the MovieLens 100K
    ratings and produces personalised top-n recommendations.

    Attributes:
        model:      The trained surprise SVD model.
        trainset:   The full surprise Trainset used for training.
        cv_results: Dict of cross-validation metrics (RMSE, MAE).
        ratings_df: The raw ratings DataFrame used for fitting.
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all

        self.model: Optional[SVD] = None
        self.trainset = None
        self.cv_results: Optional[Dict] = None
        self.ratings_df: Optional[pd.DataFrame] = None

    # ── 1. Fit ───────────────────────────────────────────────────────────────

    def fit(self, ratings_df: pd.DataFrame) -> None:
        """
        Train the SVD model on the ratings data.

        Steps:
          1. Convert the DataFrame into a surprise Dataset.
          2. Run 5-fold cross-validation and record RMSE/MAE.
          3. Train on the full dataset for use in predictions.

        Args:
            ratings_df: DataFrame with columns ``user_id``, ``movie_id``,
                        ``rating``.
        """
        print("🔧 Fitting SVD model ...")
        start = time.time()

        self.ratings_df = ratings_df

        # Convert to surprise format
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            ratings_df[["user_id", "movie_id", "rating"]], reader
        )

        # Cross-validation
        print("   Running 5-fold cross-validation ...")
        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=42,
        )
        cv = cross_validate(self.model, data, measures=["RMSE", "MAE"], cv=5, verbose=True)
        self.cv_results = {
            "rmse": float(np.mean(cv["test_rmse"])),
            "mae": float(np.mean(cv["test_mae"])),
            "rmse_std": float(np.std(cv["test_rmse"])),
            "mae_std": float(np.std(cv["test_mae"])),
        }

        # Train on full dataset
        print("   Training on full dataset ...")
        self.trainset = data.build_full_trainset()
        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=42,
        )
        self.model.fit(self.trainset)

        elapsed = time.time() - start
        print(f"   ✅ SVD model trained")
        print(f"   📊 CV RMSE: {self.cv_results['rmse']:.4f} (± {self.cv_results['rmse_std']:.4f})")
        print(f"   📊 CV MAE:  {self.cv_results['mae']:.4f} (± {self.cv_results['mae_std']:.4f})")
        print(f"   ⏱  Elapsed: {elapsed:.1f}s")

    # ── 2. Recommend ─────────────────────────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        all_movies_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate top-n movie recommendations for a user.

        Predicts ratings for all movies the user hasn't rated and
        returns the top-n highest predictions.

        Args:
            user_id:       The user to recommend for.
            n:             Number of recommendations.
            all_movies_df: Movie metadata DataFrame with columns
                           ``movie_id``, ``title``, ``genres``.

        Returns:
            DataFrame with columns: movie_id, title, genres, predicted_rating.
        """
        self._ensure_fitted()

        if self.ratings_df is None:
            raise RuntimeError("No ratings data available. Call .fit() first.")

        # Movies the user has already rated
        rated = set(
            self.ratings_df.loc[
                self.ratings_df["user_id"] == user_id, "movie_id"
            ].tolist()
        )

        if not rated:
            print(f"   ⚠️  User {user_id} has no rating history (cold start).")

        # All movie IDs in the training set
        if all_movies_df is not None:
            all_movie_ids = all_movies_df["movie_id"].tolist()
        else:
            all_movie_ids = list(
                set(self.ratings_df["movie_id"].tolist())
            )

        # Predict for unrated movies
        predictions: List[Dict] = []
        for mid in all_movie_ids:
            if mid in rated:
                continue
            pred = self.model.predict(user_id, mid)
            predictions.append({
                "movie_id": mid,
                "predicted_rating": pred.est,
            })

        if not predictions:
            return pd.DataFrame(columns=["movie_id", "title", "genres", "predicted_rating"])

        result = pd.DataFrame(predictions)
        result = result.sort_values("predicted_rating", ascending=False).head(n)

        # Merge with movie metadata
        if all_movies_df is not None:
            result = result.merge(
                all_movies_df[["movie_id", "title", "genres"]],
                on="movie_id",
                how="left",
            )

        result = result[["movie_id", "title", "genres", "predicted_rating"]].reset_index(drop=True)
        return result

    # ── 3. Evaluate ──────────────────────────────────────────────────────────

    def evaluate(self) -> Dict:
        """
        Return evaluation metrics from cross-validation.

        Returns:
            Dictionary with keys: ``rmse``, ``mae``, ``rmse_std``, ``mae_std``.

        Raises:
            RuntimeError: If the model hasn't been fitted yet.
        """
        self._ensure_fitted()

        if self.cv_results is None:
            raise RuntimeError("No CV results available. Call .fit() first.")

        return self.cv_results

    # ── 4. Save / Load ───────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        """
        Save the model to disk using surprise's dump utility.

        Args:
            path: File path to save to (e.g. models/svd_model.pkl).
        """
        self._ensure_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        surprise_dump(str(path), algo=self.model, verbose=0)

        # Save additional metadata alongside
        import pickle
        meta_path = path.with_suffix(".meta.pkl")
        meta = {
            "cv_results": self.cv_results,
            "ratings_df": self.ratings_df,
            "n_factors": self.n_factors,
            "n_epochs": self.n_epochs,
        }
        with open(meta_path, "wb") as f:
            pickle.dump(meta, f)

        print(f"💾 SVD model saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "SVDRecommender":
        """
        Load a previously saved model from disk.

        Args:
            path: Path to the saved model file.

        Returns:
            A fitted SVDRecommender instance.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        _, algo = surprise_load(str(path))

        instance = cls()
        instance.model = algo

        # Load metadata if available
        import pickle
        meta_path = path.with_suffix(".meta.pkl")
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            instance.cv_results = meta.get("cv_results")
            instance.ratings_df = meta.get("ratings_df")
            instance.n_factors = meta.get("n_factors", 100)
            instance.n_epochs = meta.get("n_epochs", 20)

        return instance

    # ── Private helpers ──────────────────────────────────────────────────────

    def _ensure_fitted(self) -> None:
        """Raise RuntimeError if the model has not been fitted yet."""
        if self.model is None:
            raise RuntimeError(
                "Model not fitted. Call .fit(ratings_df) first."
            )
