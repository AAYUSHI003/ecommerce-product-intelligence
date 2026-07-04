"""The approach, using signals genuinely present in the data:

1. Duplicate/near-duplicate text — same or very similar review text appearing across different products/users
2. Extreme rating vs. sentiment mismatch — already have this column from the sentiment step; heavy mismatches are a weak fake-review signal too
3. Very short, generic reviews with extreme ratings — "Great product!!!" as a 5-star with no substance
4. Unverified purchase + extreme rating —  have verified_purchase in my data already """

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def flag_duplicate_text(df, text_column="text", threshold=0.92, sample_size=None):
    """
    Flags reviews that are near-duplicates of other reviews (possible copy-paste fake reviews).
    Uses embedding similarity rather than exact string match to catch paraphrased duplicates too.
    """
    data = df.copy()
    if sample_size:
        data = data.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        data = data.reset_index(drop=True)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = data[text_column].astype(str).tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    sim_matrix = cosine_similarity(embeddings)
    np.fill_diagonal(sim_matrix, 0)  # ignore self-similarity

    max_sim = sim_matrix.max(axis=1)
    data["max_similarity_to_other_review"] = max_sim
    data["is_near_duplicate"] = max_sim >= threshold

    return data

def flag_low_effort_extreme_rating(df, text_column="text", min_words=4):
    """Flags very short reviews paired with extreme ratings (1 or 5 stars) - a common fake-review pattern."""
    word_count = df[text_column].astype(str).apply(lambda x: len(x.split()))
    is_extreme = df["rating"].isin([1, 5])
    df = df.copy()
    df["word_count"] = word_count
    df["is_low_effort_extreme"] = (word_count <= min_words) & is_extreme
    return df

def compute_fake_review_score(df):
    """
    Combines individual heuristic flags into one overall suspicion score (0-3).
    This is NOT a definitive fake-review classifier - it's a heuristic-based
    signal to help surface reviews worth a closer look.
    """
    df = df.copy()
    score = 0
    reasons = []

    score_col = pd.Series(0, index=df.index)
    reason_col = pd.Series([[] for _ in range(len(df))], index=df.index)

    if "is_near_duplicate" in df.columns:
        score_col += df["is_near_duplicate"].astype(int)
        reason_col = reason_col + df["is_near_duplicate"].apply(lambda x: ["near-duplicate text"] if x else [])

    if "is_low_effort_extreme" in df.columns:
        score_col += df["is_low_effort_extreme"].astype(int)
        reason_col = reason_col + df["is_low_effort_extreme"].apply(lambda x: ["low-effort + extreme rating"] if x else [])

    if "sentiment_mismatch" in df.columns:
        score_col += df["sentiment_mismatch"].astype(int)
        reason_col = reason_col + df["sentiment_mismatch"].apply(lambda x: ["sentiment/rating mismatch"] if x else [])

    if "verified_purchase" in df.columns:
        unverified_extreme = (~df["verified_purchase"]) & (df["rating"].isin([1, 5]))
        score_col += unverified_extreme.astype(int)
        reason_col = reason_col + unverified_extreme.apply(lambda x: ["unverified purchase + extreme rating"] if x else [])

    df["fake_review_suspicion_score"] = score_col
    df["fake_review_reasons"] = reason_col

    return df

if __name__ == "__main__":
    df = pd.read_parquet("data/processed/all_beauty_with_sentiment_full.parquet")

    print("Checking for near-duplicate reviews...")
    df = flag_duplicate_text(df, sample_size=3000)  # subset for speed; embeddings on 10k takes longer

    print("Checking for low-effort extreme-rating reviews...")
    df = flag_low_effort_extreme_rating(df)

    print("Computing combined suspicion score...")
    df = compute_fake_review_score(df)

    suspicious = df[df["fake_review_suspicion_score"] >= 2].sort_values(
        "fake_review_suspicion_score", ascending=False
    )
    print(f"\nTotal reviews checked: {len(df)}")
    print(f"Reviews with suspicion score >= 2: {len(suspicious)}")

    print("\nTop suspicious reviews:")
    print(suspicious[["text", "rating", "fake_review_suspicion_score", "fake_review_reasons"]].head(10))

    df.to_parquet("data/processed/all_beauty_with_fake_review_flags.parquet")
    print("\nSaved to data/processed/all_beauty_with_fake_review_flags.parquet")