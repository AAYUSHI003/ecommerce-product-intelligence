"""
Tests for src/fake_review/detector.py

All tests use synthetic DataFrames with pre-set columns — no embedding
model is loaded, no cosine similarity is computed.
"""
import pandas as pd
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fake_review.detector import flag_low_effort_extreme_rating, compute_fake_review_score


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_review_df(texts, ratings, verified, is_near_duplicate=None):
    """Build a minimal reviews DataFrame for testing."""
    df = pd.DataFrame({
        "text": texts,
        "rating": ratings,
        "verified_purchase": verified,
    })
    if is_near_duplicate is not None:
        df["is_near_duplicate"] = is_near_duplicate
    return df


# ---------------------------------------------------------------------------
# Tests for flag_low_effort_extreme_rating
# ---------------------------------------------------------------------------

class TestFlagLowEffortExtremeRating:

    def test_flags_short_5_star(self):
        """≤4 words on a 5-star review should be flagged."""
        df = make_review_df(
            texts=["Great product"],
            ratings=[5],
            verified=[True],
        )
        result = flag_low_effort_extreme_rating(df)
        assert result["is_low_effort_extreme"].iloc[0] == True

    def test_flags_short_1_star(self):
        """≤4 words on a 1-star review should be flagged."""
        df = make_review_df(
            texts=["Terrible waste of money"],
            ratings=[1],
            verified=[True],
        )
        result = flag_low_effort_extreme_rating(df)
        assert result["is_low_effort_extreme"].iloc[0] == True

    def test_does_not_flag_3_star_short(self):
        """Short text on a 3-star review is NOT flagged (only extreme ratings)."""
        df = make_review_df(
            texts=["Meh ok"],
            ratings=[3],
            verified=[True],
        )
        result = flag_low_effort_extreme_rating(df)
        assert result["is_low_effort_extreme"].iloc[0] == False

    def test_does_not_flag_long_extreme(self):
        """A long review on a 5-star is not low-effort."""
        long_text = "This product is absolutely amazing and I love it so much " * 5
        df = make_review_df(
            texts=[long_text],
            ratings=[5],
            verified=[True],
        )
        result = flag_low_effort_extreme_rating(df)
        assert result["is_low_effort_extreme"].iloc[0] == False

    def test_word_count_column_added(self):
        """word_count column should be added to the DataFrame."""
        df = make_review_df(["one two three"], [5], [True])
        result = flag_low_effort_extreme_rating(df)
        assert "word_count" in result.columns
        assert result["word_count"].iloc[0] == 3


# ---------------------------------------------------------------------------
# Tests for compute_fake_review_score
# ---------------------------------------------------------------------------

class TestComputeFakeReviewScore:

    def test_near_duplicate_adds_2(self):
        """Near-duplicate text carries weight of 2."""
        df = make_review_df(
            texts=["Buy now great"],
            ratings=[5],
            verified=[True],
            is_near_duplicate=[True],
        )
        result = compute_fake_review_score(df)
        assert result["fake_review_suspicion_score"].iloc[0] == 2

    def test_unverified_extreme_adds_1(self):
        """Unverified purchase + extreme rating adds 1."""
        df = make_review_df(
            texts=["Perfect product ever"],
            ratings=[5],
            verified=[False],
            is_near_duplicate=[False],
        )
        df = flag_low_effort_extreme_rating(df)
        result = compute_fake_review_score(df)
        # unverified + extreme = +1
        assert result["fake_review_suspicion_score"].iloc[0] >= 1

    def test_verified_purchase_not_flagged(self):
        """A verified purchaser leaving a short 5-star is NOT suspicious."""
        df = make_review_df(
            texts=["Love it"],
            ratings=[5],
            verified=[True],
            is_near_duplicate=[False],
        )
        df = flag_low_effort_extreme_rating(df)
        result = compute_fake_review_score(df)
        assert result["fake_review_suspicion_score"].iloc[0] == 0

    def test_short_verified_negative_review_not_suspicious(self):
        """A blunt but verified review must not be flagged on brevity alone."""
        df = make_review_df(
            texts=["Don't waste your money"],
            ratings=[1],
            verified=[True],
            is_near_duplicate=[False],
        )
        df = flag_low_effort_extreme_rating(df)
        result = compute_fake_review_score(df)
        assert result["fake_review_suspicion_score"].iloc[0] == 0

    def test_max_score_all_signals(self):
        """Near-duplicate + unverified + extreme rating → max composite score."""
        df = make_review_df(
            texts=["Love it"],
            ratings=[5],
            verified=[False],
            is_near_duplicate=[True],
        )
        df = flag_low_effort_extreme_rating(df)
        result = compute_fake_review_score(df)
        # near-dup (+2) + unverified+extreme (+1) = 3
        assert result["fake_review_suspicion_score"].iloc[0] == 3

    def test_reasons_column_added(self):
        """fake_review_reasons column must always be present."""
        df = make_review_df(["Good"], [5], [True], is_near_duplicate=[False])
        result = compute_fake_review_score(df)
        assert "fake_review_reasons" in result.columns

    def test_reasons_list_for_near_duplicate(self):
        """Near-duplicate reason should appear in the reasons list."""
        df = make_review_df(["Good"], [5], [True], is_near_duplicate=[True])
        result = compute_fake_review_score(df)
        reasons = result["fake_review_reasons"].iloc[0]
        assert "near-duplicate text" in reasons

    def test_clean_review_zero_score(self):
        """A clean, verified, long, unique review should score 0."""
        long_text = "I have been using this for three months and it works very well."
        df = make_review_df(
            texts=[long_text],
            ratings=[4],
            verified=[True],
            is_near_duplicate=[False],
        )
        df = flag_low_effort_extreme_rating(df)
        result = compute_fake_review_score(df)
        assert result["fake_review_suspicion_score"].iloc[0] == 0
        assert result["fake_review_reasons"].iloc[0] == []
