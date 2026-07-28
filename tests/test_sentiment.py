"""
Tests for src/sentiment/analyze.py

All tests use synthetic DataFrames — no model loading, no inference.
"""
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.sentiment.analyze import rating_to_sentiment


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_df_with_labels(rows):
    """
    rows: list of (rating, sentiment_label, expected_sentiment)
    Returns a DataFrame that mimics post-analysis output.
    """
    return pd.DataFrame(rows, columns=["rating", "sentiment_label", "expected_sentiment"])


# ---------------------------------------------------------------------------
# Tests for rating_to_sentiment
# ---------------------------------------------------------------------------

class TestRatingToSentiment:

    @pytest.mark.parametrize("rating,expected", [
        (5, "POSITIVE"),
        (4, "POSITIVE"),
        (2, "NEGATIVE"),
        (1, "NEGATIVE"),
        (3, "NEUTRAL"),
    ])
    def test_mapping(self, rating, expected):
        assert rating_to_sentiment(rating) == expected

    def test_boundary_4_is_positive(self):
        assert rating_to_sentiment(4) == "POSITIVE"

    def test_boundary_2_is_negative(self):
        assert rating_to_sentiment(2) == "NEGATIVE"

    def test_boundary_3_is_neutral(self):
        assert rating_to_sentiment(3) == "NEUTRAL"


# ---------------------------------------------------------------------------
# Tests for mismatch detection logic (pure pandas, no model)
# ---------------------------------------------------------------------------

class TestSentimentMismatchLogic:

    def test_no_mismatch_when_positive_and_high_rating(self):
        """5-star + POSITIVE model prediction → no mismatch."""
        df = pd.DataFrame({
            "rating": [5],
            "sentiment_label": ["POSITIVE"],
        })
        df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
        df["sentiment_mismatch"] = (
            (df["expected_sentiment"] != "NEUTRAL") &
            (df["expected_sentiment"] != df["sentiment_label"])
        )
        assert df["sentiment_mismatch"].iloc[0] == False

    def test_mismatch_when_5star_negative_text(self):
        """5-star + NEGATIVE model prediction → mismatch."""
        df = pd.DataFrame({
            "rating": [5],
            "sentiment_label": ["NEGATIVE"],
        })
        df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
        df["sentiment_mismatch"] = (
            (df["expected_sentiment"] != "NEUTRAL") &
            (df["expected_sentiment"] != df["sentiment_label"])
        )
        assert df["sentiment_mismatch"].iloc[0] == True

    def test_mismatch_when_1star_positive_text(self):
        """1-star + POSITIVE model prediction → mismatch."""
        df = pd.DataFrame({
            "rating": [1],
            "sentiment_label": ["POSITIVE"],
        })
        df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
        df["sentiment_mismatch"] = (
            (df["expected_sentiment"] != "NEUTRAL") &
            (df["expected_sentiment"] != df["sentiment_label"])
        )
        assert df["sentiment_mismatch"].iloc[0] == True

    def test_no_mismatch_for_neutral_rating(self):
        """3-star reviews are never flagged as mismatch regardless of sentiment."""
        for label in ["POSITIVE", "NEGATIVE"]:
            df = pd.DataFrame({
                "rating": [3],
                "sentiment_label": [label],
            })
            df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
            df["sentiment_mismatch"] = (
                (df["expected_sentiment"] != "NEUTRAL") &
                (df["expected_sentiment"] != df["sentiment_label"])
            )
            assert df["sentiment_mismatch"].iloc[0] == False, (
                f"3-star with {label} should not be a mismatch"
            )

    def test_mismatch_count_across_mixed_data(self):
        """Mixed DataFrame: only genuine mismatches are counted."""
        df = pd.DataFrame({
            "rating": [5, 1, 3, 4, 2],
            "sentiment_label": ["NEGATIVE", "POSITIVE", "NEGATIVE", "POSITIVE", "NEGATIVE"],
        })
        df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
        df["sentiment_mismatch"] = (
            (df["expected_sentiment"] != "NEUTRAL") &
            (df["expected_sentiment"] != df["sentiment_label"])
        )
        # Row 0 (5★ NEGATIVE) → mismatch
        # Row 1 (1★ POSITIVE) → mismatch
        # Row 2 (3★ NEGATIVE) → no mismatch (neutral)
        # Row 3 (4★ POSITIVE) → no mismatch
        # Row 4 (2★ NEGATIVE) → no mismatch
        assert df["sentiment_mismatch"].sum() == 2
