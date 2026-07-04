"""The approach, using signals genuinely present in the data:

1. Duplicate/near-duplicate text — same or very similar review text appearing across different products/users
2. Extreme rating vs. sentiment mismatch — already have this column from the sentiment step; heavy mismatches are a weak fake-review signal too
3. Very short, generic reviews with extreme ratings — "Great product!!!" as a 5-star with no substance
4. Unverified purchase + extreme rating —  have verified_purchase in my data already """

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def flag_duplicate_text(df, text_column="text", threshold=0.92, sample_size=None, min_words=5):
    """
    Flags reviews that are near-duplicates of other reviews (possible copy-paste fake reviews).
    Uses embedding similarity rather than exact string match to catch paraphrased duplicates too.
    """
    data = df.copy()
    if sample_size:
        data = data.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        data = data.reset_index(drop=True)
    
    word_counts = data[text_column].astype(str).apply(lambda x: len(x.split()))

    model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = data[text_column].astype(str).tolist()
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)

    sim_matrix = cosine_similarity(embeddings)
    np.fill_diagonal(sim_matrix, 0)  # ignore self-similarity

    max_sim = sim_matrix.max(axis=1)
    data["max_similarity_to_other_review"] = max_sim
     # Only flag as near-duplicate if the text has enough substance to meaningfully compare
    data["is_near_duplicate"] = (max_sim >= threshold) & (word_counts >= min_words)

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
    Heuristic-based suspicion score. This flags reviews worth a second look,
    NOT confirmed fake reviews. Short or negative reviews alone are NOT
    suspicious - only combinations of unusual signals are.
    """
    df = df.copy()
    score_col = pd.Series(0, index=df.index)
    reason_col = pd.Series([[] for _ in range(len(df))], index=df.index)

    # Near-duplicate text is the strongest standalone signal
    if "is_near_duplicate" in df.columns:
        score_col += df["is_near_duplicate"].astype(int) * 2  # weight this higher
        reason_col = reason_col + df["is_near_duplicate"].apply(lambda x: ["near-duplicate text"] if x else [])

    # Unverified + extreme rating is a weak signal on its own
    if "verified_purchase" in df.columns:
        unverified_extreme = (~df["verified_purchase"]) & (df["rating"].isin([1, 5]))
        score_col += unverified_extreme.astype(int)
        reason_col = reason_col + unverified_extreme.apply(lambda x: ["unverified purchase + extreme rating"] if x else [])

    # Only count "low effort" if it's ALSO unverified - a genuine verified buyer
    # writing "don't waste your money" is not suspicious, just blunt
    if "is_low_effort_extreme" in df.columns and "verified_purchase" in df.columns:
        low_effort_unverified = df["is_low_effort_extreme"] & (~df["verified_purchase"])
        score_col += low_effort_unverified.astype(int)
        reason_col = reason_col + low_effort_unverified.apply(lambda x: ["low-effort + unverified"] if x else [])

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

    