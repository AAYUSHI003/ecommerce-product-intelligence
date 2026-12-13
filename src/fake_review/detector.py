"""The approach, using signals genuinely present in the data:

1. Duplicate/near-duplicate text — same or very similar review text appearing across different products/users
2. Extreme rating vs. sentiment mismatch — already have this column from the sentiment step; heavy mismatches are a weak fake-review signal too
3. Very short, generic reviews with extreme ratings — "Great product!!!" as a 5-star with no substance
4. Unverified purchase + extreme rating —  have verified_purchase in my data already """

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from tqdm import tqdm

def flag_duplicate_text(df, text_column="text", group_column="parent_asin",
                        threshold=0.92, min_words=5):
    """
    Flags near-duplicate reviews WITHIN each product (where copy-paste fake
    reviews actually show up). Every row is checked; very short reviews are
    skipped because short text embeds similarly by nature.
    """
    df = df.reset_index(drop=True).copy()
    df["is_near_duplicate"] = False
    df["max_similarity_to_other_review"] = 0.0

    word_counts = df[text_column].astype(str).str.split().str.len()
    eligible = df.loc[word_counts >= min_words, [group_column, text_column]]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        eligible[text_column].astype(str).tolist(),
        show_progress_bar=True,
        batch_size=64,
    )

    max_sims = np.zeros(len(eligible))
    for _, positions in tqdm(eligible.groupby(group_column).indices.items(),
                             desc="Checking products"):
        if len(positions) < 2:
            continue
        sims = cosine_similarity(embeddings[positions])
        np.fill_diagonal(sims, 0)
        max_sims[positions] = sims.max(axis=1)

    df.loc[eligible.index, "max_similarity_to_other_review"] = max_sims
    df.loc[eligible.index, "is_near_duplicate"] = max_sims >= threshold

    return df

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
    
    df["fake_review_suspicion_score"] = score_col
    df["fake_review_reasons"] = reason_col

    return df

if __name__ == "__main__":
    df = pd.read_parquet("data/processed/all_beauty_curated_with_sentiment.parquet")
    
    before = len(df)
    df = df.drop_duplicates(subset=["asin", "timestamp", "text"]).reset_index(drop=True)
    print(f"Removed {before - len(df)} exact duplicate rows ({len(df)} remain)")

    print("Checking for near-duplicate reviews...")
    df = flag_duplicate_text(df, threshold=0.95, min_words=8)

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

    df.to_parquet("data/processed/all_beauty_curated_final.parquet")
    print("\nSaved to data/processed/all_beauty_curated_final.parquet")

    