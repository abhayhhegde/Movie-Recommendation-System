"""
Movie Recommendation System package.

Exposes the main classes for data loading, item-based collaborative
filtering, and SVD-based recommendations.
"""

from recommender.data_loader import DataLoader
from recommender.item_cf import ItemBasedCF
from recommender.svd_model import SVDRecommender

__all__ = ["DataLoader", "ItemBasedCF", "SVDRecommender"]
