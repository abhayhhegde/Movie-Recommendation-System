"""
One-shot training script for the Movie Recommendation System.

Downloads the dataset (if needed), trains both recommendation models
(Item-Based CF and SVD), saves them to disk, and prints a comparison
of their performance along with sample recommendations.

Usage:
    python train.py
"""

import sys
import time
from pathlib import Path

import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from recommender.data_loader import DataLoader
from recommender.item_cf import ItemBasedCF
from recommender.svd_model import SVDRecommender

# ── Paths ────────────────────────────────────────────────────────────────────
MODELS_DIR = PROJECT_ROOT / "models"
ITEM_CF_PATH = MODELS_DIR / "item_cf.pkl"
SVD_MODEL_PATH = MODELS_DIR / "svd_model.pkl"


def main() -> None:
    """Run the full training pipeline."""
    print("=" * 60)
    print("   🎬 Movie Recommendation System — Training Pipeline")
    print("=" * 60)
    overall_start = time.time()

    # ── Step 1: Download dataset ─────────────────────────────────────────
    print("\n── Step 1/6: Download Dataset ──")
    dl = DataLoader()
    dl.download()

    # ── Step 2: Load & validate data ─────────────────────────────────────
    print("\n── Step 2/6: Load & Validate Data ──")
    ratings = dl.load_ratings()
    movies = dl.load_movies()
    users = dl.load_users()
    stats = dl.get_stats()

    # Quick sanity checks
    assert len(ratings) > 0, "No ratings loaded!"
    assert len(movies) > 0, "No movies loaded!"
    assert len(users) > 0, "No users loaded!"
    print("   ✅ Data validation passed")

    # ── Step 3: Train Item-Based CF ──────────────────────────────────────
    print("\n── Step 3/6: Train Item-Based CF ──")
    matrix = dl.build_user_movie_matrix()
    item_cf = ItemBasedCF(K=20)
    item_cf.fit(matrix, movies)
    item_cf.save(ITEM_CF_PATH)

    # Compute RMSE for Item-CF (sample-based for speed)
    print("   Computing Item-CF RMSE on a sample ...")
    item_cf_rmse, item_cf_mae = _evaluate_item_cf(item_cf, ratings, sample_size=1000)
    print(f"   📊 Item-CF RMSE (sample): {item_cf_rmse:.4f}")
    print(f"   📊 Item-CF MAE  (sample): {item_cf_mae:.4f}")

    # ── Step 4: Train SVD ────────────────────────────────────────────────
    print("\n── Step 4/6: Train SVD ──")
    svd = SVDRecommender(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
    svd.fit(ratings)
    svd.save(SVD_MODEL_PATH)

    # ── Step 5: Model Comparison ─────────────────────────────────────────
    print("\n── Step 5/6: Model Comparison ──")
    svd_metrics = svd.evaluate()

    comparison = pd.DataFrame({
        "Model": ["Item-Based CF", "SVD"],
        "RMSE": [item_cf_rmse, svd_metrics["rmse"]],
        "MAE": [item_cf_mae, svd_metrics["mae"]],
    })
    print("\n" + comparison.to_string(index=False))

    # ── Step 6: Sample Recommendations ───────────────────────────────────
    print("\n── Step 6/6: Sample Recommendations for User 1 ──")

    print("\n🎯 Item-Based CF — Top 10 for User 1:")
    recs_cf = item_cf.recommend(user_id=1, n=10)
    print(recs_cf.to_string(index=False))

    print("\n🎯 SVD — Top 10 for User 1:")
    recs_svd = svd.recommend(user_id=1, n=10, all_movies_df=movies)
    print(recs_svd.to_string(index=False))

    # ── Done ─────────────────────────────────────────────────────────────
    elapsed = time.time() - overall_start
    print("\n" + "=" * 60)
    print(f"   ✅ Training complete in {elapsed:.1f}s")
    print(f"   💾 Models saved to {MODELS_DIR}/")
    print("=" * 60)


def _evaluate_item_cf(
    model: ItemBasedCF,
    ratings: pd.DataFrame,
    sample_size: int = 1000,
) -> tuple:
    """
    Compute RMSE and MAE for the Item-CF model on a random sample.

    Full evaluation over 100K ratings is slow with per-prediction
    lookups, so we sample for a quick estimate.

    Args:
        model:       A fitted ItemBasedCF instance.
        ratings:     The full ratings DataFrame.
        sample_size: Number of ratings to sample.

    Returns:
        Tuple of (RMSE, MAE).
    """
    import numpy as np

    sample = ratings.sample(n=min(sample_size, len(ratings)), random_state=42)
    errors = []

    for _, row in sample.iterrows():
        try:
            pred = model.predict_rating(int(row["user_id"]), int(row["movie_id"]))
            errors.append(pred - row["rating"])
        except (ValueError, KeyError):
            continue

    if not errors:
        return 0.0, 0.0

    errors = np.array(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return rmse, mae


if __name__ == "__main__":
    main()
