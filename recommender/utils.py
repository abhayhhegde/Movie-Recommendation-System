"""
Shared utility functions for the Movie Recommendation System.

Provides helpers for Bayesian averaging, genre parsing,
and common constants used across the project.
"""

from typing import List

import numpy as np
import pandas as pd

# MovieLens 100K genre names in the order they appear as binary columns in u.item
GENRE_NAMES: List[str] = [
    "Unknown", "Action", "Adventure", "Animation", "Children's",
    "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
    "Sci-Fi", "Thriller", "War", "Western",
]


def bayesian_average(n: int, avg: float, m: int = 50, C: float = 3.0) -> float:
    """
    Compute the Bayesian (weighted) average rating for a movie.

    This pulls movies with few ratings towards the global mean,
    preventing a movie with 1 rating of 5.0 from topping the charts.

    Args:
        n:   Number of ratings the movie has received.
        avg: Arithmetic mean rating for the movie.
        m:   Minimum votes required (prior weight). Default 50.
        C:   Global mean rating (prior estimate). Default 3.0.

    Returns:
        The Bayesian-adjusted average rating.
    """
    return (n * avg + m * C) / (n + m)


def parse_genres(genre_columns: pd.Series) -> str:
    """
    Convert a row of binary genre flags into a readable genre string.

    Args:
        genre_columns: A pandas Series of 0/1 values, one per genre,
                       in the order defined by GENRE_NAMES.

    Returns:
        A pipe-separated string of genre names, e.g. "Action|Comedy|Romance".
        Returns "Unknown" if no genre flags are set.
    """
    genres = [
        GENRE_NAMES[i]
        for i, val in enumerate(genre_columns)
        if val == 1
    ]
    return "|".join(genres) if genres else "Unknown"


def extract_year(title: str) -> int:
    """
    Extract the release year from a movie title string.

    Handles titles like "Toy Story (1995)" → 1995.

    Args:
        title: Movie title string, expected to end with "(YYYY)".

    Returns:
        The extracted year as an integer, or 0 if not found.
    """
    import re
    match = re.search(r"\((\d{4})\)\s*$", title)
    return int(match.group(1)) if match else 0


def format_rating(rating: float) -> str:
    """
    Format a numeric rating as a star display string.

    Args:
        rating: Numeric rating (0-5 scale).

    Returns:
        Formatted string like "⭐ 4.23 / 5".
    """
    return f"⭐ {rating:.2f} / 5"
