"""
Tests for src/ingestion/resample.py

All tests use synthetic in-memory DataFrames — no raw data files required.
"""
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.resample import build_curated_sample


# ---------------------------------------------------------------------------
# Helpers — synthetic data builders
# ---------------------------------------------------------------------------

def make_meta(asins, rating_numbers):
    """Create a synthetic metadata DataFrame."""
    return pd.DataFrame({
        "parent_asin": asins,
        "title": [f"Product {a}" for a in asins],
        "rating_number": rating_numbers,
        "average_rating": [4.0] * len(asins),
        "description": [["Good product"]] * len(asins),
        "price": [9.99] * len(asins),
        "store": ["Store"] * len(asins),
        "main_category": ["Beauty"] * len(asins),
        "categories": [["Beauty"]] * len(asins),
    })


def make_reviews(asin_counts):
    """
    Create a synthetic reviews DataFrame.
    asin_counts: dict of {asin: number_of_reviews}
    """
    rows = []
    for asin, count in asin_counts.items():
        for i in range(count):
            rows.append({
                "parent_asin": asin,
                "asin": f"{asin}_variant",
                "title": f"Review title {i}",
                "text": f"Review text {i} for product {asin}",
                "rating": 4.0,
                "verified_purchase": True,
                "timestamp": 1700000000 + i,
                "helpful_vote": 0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

class TestBuildCuratedSample:

    def test_filters_by_min_reviews_per_product(self, tmp_path, monkeypatch):
        """Products below min_reviews_per_product threshold are excluded."""
        meta = make_meta(["A001", "A002"], [5, 50])
        reviews = make_reviews({"A001": 5, "A002": 50})

        meta_path = tmp_path / "meta.parquet"
        reviews_path = tmp_path / "reviews.jsonl"
        meta.to_parquet(meta_path)
        reviews.to_json(reviews_path, orient="records", lines=True)

        result = build_curated_sample(
            meta_path=str(meta_path),
            reviews_path=str(reviews_path),
            min_reviews_per_product=20,
            top_n_products=10,
        )

        # A001 (5 ratings on Amazon) should be excluded; A002 (50) should remain
        assert "A001" not in result["parent_asin"].values
        assert "A002" in result["parent_asin"].values

    def test_top_n_products_cap(self, tmp_path):
        """Only top N products by rating_number are kept."""
        asins = [f"P{i:03d}" for i in range(10)]
        # rating numbers 100, 90, 80, ... 10
        rating_numbers = list(range(100, 0, -10))
        meta = make_meta(asins, rating_numbers)
        # each product gets 20 reviews in the JSONL
        reviews = make_reviews({a: 20 for a in asins})

        meta_path = tmp_path / "meta.parquet"
        reviews_path = tmp_path / "reviews.jsonl"
        meta.to_parquet(meta_path)
        reviews.to_json(reviews_path, orient="records", lines=True)

        result = build_curated_sample(
            meta_path=str(meta_path),
            reviews_path=str(reviews_path),
            min_reviews_per_product=10,
            top_n_products=3,  # only top 3
        )

        unique_products = result["parent_asin"].nunique()
        assert unique_products <= 3

    def test_post_merge_sparse_products_removed(self, tmp_path):
        """
        A product may pass the metadata rating_number threshold but have
        fewer than 10 actual written reviews after joining. Such products
        should be dropped.
        """
        # P001 has high rating_number in meta but only 3 actual written reviews
        meta = make_meta(["P001", "P002"], [100, 100])
        reviews = make_reviews({"P001": 3, "P002": 20})

        meta_path = tmp_path / "meta.parquet"
        reviews_path = tmp_path / "reviews.jsonl"
        meta.to_parquet(meta_path)
        reviews.to_json(reviews_path, orient="records", lines=True)

        result = build_curated_sample(
            meta_path=str(meta_path),
            reviews_path=str(reviews_path),
            min_reviews_per_product=20,
            top_n_products=10,
        )

        assert "P001" not in result["parent_asin"].values
        assert "P002" in result["parent_asin"].values

    def test_output_columns_present(self, tmp_path):
        """Result DataFrame must contain all expected columns."""
        meta = make_meta(["A001"], [50])
        reviews = make_reviews({"A001": 15})

        meta_path = tmp_path / "meta.parquet"
        reviews_path = tmp_path / "reviews.jsonl"
        meta.to_parquet(meta_path)
        reviews.to_json(reviews_path, orient="records", lines=True)

        result = build_curated_sample(
            meta_path=str(meta_path),
            reviews_path=str(reviews_path),
            min_reviews_per_product=20,
            top_n_products=10,
        )

        expected_cols = {
            "parent_asin", "asin", "product_title", "main_category",
            "rating", "review_title", "text", "verified_purchase",
            "timestamp", "helpful_vote", "average_rating", "rating_number",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_empty_reviews_returns_empty(self, tmp_path):
        """If there are no matching reviews, return an empty DataFrame."""
        meta = make_meta(["A001"], [50])
        reviews = make_reviews({})  # no reviews at all

        meta_path = tmp_path / "meta.parquet"
        reviews_path = tmp_path / "reviews.jsonl"
        meta.to_parquet(meta_path)
        reviews.to_json(reviews_path, orient="records", lines=True)

        result = build_curated_sample(
            meta_path=str(meta_path),
            reviews_path=str(reviews_path),
            min_reviews_per_product=20,
            top_n_products=10,
        )

        assert len(result) == 0
