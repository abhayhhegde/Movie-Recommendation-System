"""
Data Loader for the MovieLens 100K dataset.

Handles downloading, extracting, and parsing the MovieLens 100K dataset
from GroupLens Research. Provides clean DataFrames for ratings, movies,
and users, as well as a user-movie interaction matrix.

Dataset source: https://grouplens.org/datasets/movielens/100k/
"""

import io
import re
import zipfile
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests

from recommender.utils import GENRE_NAMES, parse_genres

# ── Constants ────────────────────────────────────────────────────────────────
_DATASET_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DataLoader:
    """
    Download, extract, and load the MovieLens 100K dataset.

    Usage::

        dl = DataLoader()
        dl.download()                  # downloads + extracts (skips if present)
        ratings = dl.load_ratings()    # 100 000 ratings
        movies  = dl.load_movies()     # 1 682 movies
        users   = dl.load_users()      #   943 users
        matrix  = dl.build_user_movie_matrix()
        stats   = dl.get_stats()

    Args:
        data_dir: Directory where the dataset will be stored.
                  Defaults to ``<project_root>/data/``.
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir: Path = Path(data_dir) if data_dir else _DEFAULT_DATA_DIR
        self.dataset_dir: Path = self.data_dir / "ml-100k"

        # Caches —— populated lazily on first load
        self._ratings: Optional[pd.DataFrame] = None
        self._movies: Optional[pd.DataFrame] = None
        self._users: Optional[pd.DataFrame] = None

    # ── 1. Download ──────────────────────────────────────────────────────────

    def download(self) -> None:
        """
        Download and extract the MovieLens 100K ZIP archive.

        Skips the download if the dataset directory already exists.
        Creates the data directory if it does not exist.
        """
        if self.dataset_dir.exists() and any(self.dataset_dir.iterdir()):
            print(f" Dataset already exists at {self.dataset_dir}")
            return

        self.data_dir.mkdir(parents=True, exist_ok=True)

        print(f" Downloading MovieLens 100K from {_DATASET_URL} ...")
        response = requests.get(_DATASET_URL, stream=True, timeout=120)
        response.raise_for_status()

        # Read entire content for extraction
        total_size = int(response.headers.get("content-length", 0))
        data = b""
        downloaded = 0
        chunk_size = 8192

        for chunk in response.iter_content(chunk_size=chunk_size):
            data += chunk
            downloaded += len(chunk)
            if total_size > 0:
                pct = downloaded / total_size * 100
                print(f"\r   Progress: {pct:5.1f}% ({downloaded:,} / {total_size:,} bytes)", end="")
        print()  # newline after progress

        print("📦 Extracting archive ...")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(self.data_dir)

        print(f" Dataset extracted to {self.dataset_dir}")

    # ── 2. Load Ratings ──────────────────────────────────────────────────────

    def load_ratings(self) -> pd.DataFrame:
        """
        Parse the ``u.data`` file and return a ratings DataFrame.

        Returns:
            DataFrame with columns: ``user_id``, ``movie_id``, ``rating``,
            ``timestamp``.
        """
        if self._ratings is not None:
            return self._ratings

        filepath = self.dataset_dir / "u.data"
        self._ensure_file_exists(filepath)

        print("📄 Loading ratings from u.data ...")
        self._ratings = pd.read_csv(
            filepath,
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
            engine="python",
        )
        print(f"   → {len(self._ratings):,} ratings loaded")
        return self._ratings

    # ── 3. Load Movies ───────────────────────────────────────────────────────

    def load_movies(self) -> pd.DataFrame:
        """
        Parse the ``u.item`` file and return a movies DataFrame.

        Extracts the release year from the title and converts the 19 binary
        genre columns into a single pipe-separated genre string.

        Returns:
            DataFrame with columns: ``movie_id``, ``title``, ``year``,
            ``genres``.
        """
        if self._movies is not None:
            return self._movies

        filepath = self.dataset_dir / "u.item"
        self._ensure_file_exists(filepath)

        print(" Loading movies from u.item ...")

        # u.item has 24 columns: movie_id | title | release_date | video_date | url | 19 genre flags
        col_names = ["movie_id", "title", "release_date", "video_date", "url"] + GENRE_NAMES
        df = pd.read_csv(
            filepath,
            sep="|",
            names=col_names,
            encoding="latin-1",
            engine="python",
        )

        # Extract year from title like "Toy Story (1995)"
        df["year"] = df["title"].apply(self._extract_year)

        # Build genre string from the 19 binary columns
        genre_cols = df[GENRE_NAMES]
        df["genres"] = genre_cols.apply(parse_genres, axis=1)

        # Keep only useful columns
        self._movies = df[["movie_id", "title", "year", "genres"]].copy()
        print(f"   → {len(self._movies):,} movies loaded")
        return self._movies

    # ── 4. Load Users ────────────────────────────────────────────────────────

    def load_users(self) -> pd.DataFrame:
        """
        Parse the ``u.user`` file and return a users DataFrame.

        Returns:
            DataFrame with columns: ``user_id``, ``age``, ``gender``,
            ``occupation``, ``zip_code``.
        """
        if self._users is not None:
            return self._users

        filepath = self.dataset_dir / "u.user"
        self._ensure_file_exists(filepath)

        print(" Loading users from u.user ...")
        self._users = pd.read_csv(
            filepath,
            sep="|",
            names=["user_id", "age", "gender", "occupation", "zip_code"],
            engine="python",
        )
        print(f"   → {len(self._users):,} users loaded")
        return self._users

    # ── 5. Build User-Movie Matrix ───────────────────────────────────────────

    def build_user_movie_matrix(self) -> pd.DataFrame:
        """
        Build a (users × movies) pivot matrix from the ratings data.

        Each cell contains the user's rating for that movie, with
        unrated movies filled as 0.

        Returns:
            DataFrame with ``user_id`` as index and ``movie_id`` as columns.
        """
        ratings = self.load_ratings()

        print(" Building user-movie matrix ...")
        matrix = ratings.pivot_table(
            index="user_id",
            columns="movie_id",
            values="rating",
            fill_value=0,
        )
        n_users, n_movies = matrix.shape
        sparsity = 1 - (np.count_nonzero(matrix.values) / (n_users * n_movies))
        print(f"   → Matrix shape: {n_users} users × {n_movies} movies")
        print(f"   → Sparsity: {sparsity:.2%}")
        return matrix

    # ── 6. Get Stats ─────────────────────────────────────────────────────────

    def get_stats(self) -> Dict:
        """
        Compute and return summary statistics for the loaded dataset.

        Returns:
            Dictionary containing:
            - ``n_users``: number of unique users
            - ``n_movies``: number of unique movies
            - ``n_ratings``: total number of ratings
            - ``avg_rating``: mean rating
            - ``matrix_sparsity``: percentage of empty cells in user-movie matrix
            - ``rating_distribution``: dict mapping rating values to counts
        """
        ratings = self.load_ratings()
        movies = self.load_movies()
        users = self.load_users()

        n_users = users["user_id"].nunique()
        n_movies = movies["movie_id"].nunique()
        n_ratings = len(ratings)
        avg_rating = ratings["rating"].mean()

        # Sparsity: fraction of the user×movie matrix that is empty
        matrix_sparsity = 1 - (n_ratings / (n_users * n_movies))

        # Rating distribution: how many 1s, 2s, 3s, 4s, 5s
        rating_distribution = (
            ratings["rating"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        stats = {
            "n_users": n_users,
            "n_movies": n_movies,
            "n_ratings": n_ratings,
            "avg_rating": round(avg_rating, 4),
            "matrix_sparsity": round(matrix_sparsity * 100, 2),  # as percentage
            "rating_distribution": rating_distribution,
        }

        print("\n Dataset Statistics:")
        print(f"   Users   : {stats['n_users']:,}")
        print(f"   Movies  : {stats['n_movies']:,}")
        print(f"   Ratings : {stats['n_ratings']:,}")
        print(f"   Avg Rating   : {stats['avg_rating']}")
        print(f"   Sparsity     : {stats['matrix_sparsity']}%")
        print(f"   Distribution : {stats['rating_distribution']}")
        return stats

    # ── Private helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _extract_year(title: str) -> int:
        """Extract a 4-digit year from a title like 'Toy Story (1995)'."""
        match = re.search(r"\((\d{4})\)\s*$", str(title))
        return int(match.group(1)) if match else 0

    @staticmethod
    def _ensure_file_exists(filepath: Path) -> None:
        """Raise FileNotFoundError with a helpful message if a file is missing."""
        if not filepath.exists():
            raise FileNotFoundError(
                f"File not found: {filepath}\n"
                f"Run DataLoader().download() first to fetch the dataset."
            )


# ── CLI Quick Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    dl = DataLoader()
    dl.download()
    ratings = dl.load_ratings()
    movies = dl.load_movies()
    users = dl.load_users()
    matrix = dl.build_user_movie_matrix()
    stats = dl.get_stats()

    print("\n── Sample Data ──")
    print("\nRatings (first 5):")
    print(ratings.head())
    print("\nMovies (first 5):")
    print(movies.head())
    print("\nUsers (first 5):")
    print(users.head())
