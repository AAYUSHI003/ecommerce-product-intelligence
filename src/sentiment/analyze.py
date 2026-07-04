import pandas as pd
from transformers import pipeline

def load_data(path="data/processed/all_beauty_merged.parquet"):
    return pd.read_parquet(path)

def rating_to_sentiment(rating):
    """Maps star rating to an expected sentiment label, for comparison."""
    if rating >= 4:
        return "POSITIVE"
    elif rating <= 2:
        return "NEGATIVE"
    else:
        return "NEUTRAL"  # 3 stars is ambiguous

def run_sentiment_analysis(df, text_column="text", sample_size=None, batch_size=32):
    """
    Runs sentiment analysis on review text using a pretrained model.
    Adds sentiment_label, sentiment_score, expected_sentiment, and sentiment_mismatch.
    """
    sentiment_model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1  # CPU; change to 0 if you have a GPU set up
    )

    if sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    texts = df[text_column].astype(str).apply(lambda x: x[:512]).tolist()

    print(f"Running sentiment on {len(texts)} reviews (this may take a few minutes)...")
    results = sentiment_model(texts, truncation=True, batch_size=batch_size)

    df["sentiment_label"] = [r["label"] for r in results]
    df["sentiment_score"] = [r["score"] for r in results]

    # Mismatch feature: does text sentiment disagree with the star rating?
    df["expected_sentiment"] = df["rating"].apply(rating_to_sentiment)
    df["sentiment_mismatch"] = (
        (df["expected_sentiment"] != "NEUTRAL") &
        (df["expected_sentiment"] != df["sentiment_label"])
    )

    return df

if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows")

    # Full dataset run - no sample_size limit
    df_with_sentiment = run_sentiment_analysis(df)

    mismatch_count = df_with_sentiment["sentiment_mismatch"].sum()
    print(f"\nTotal reviews: {len(df_with_sentiment)}")
    print(f"Sentiment/rating mismatches: {mismatch_count} ({mismatch_count/len(df_with_sentiment)*100:.1f}%)")

    print("\nSample mismatches:")
    print(df_with_sentiment[df_with_sentiment["sentiment_mismatch"]][
        ["text", "rating", "sentiment_label", "sentiment_score"]
    ].head(5))

    df_with_sentiment.to_parquet("data/processed/all_beauty_with_sentiment_full.parquet")
    print("\nSaved full results to data/processed/all_beauty_with_sentiment_full.parquet")


#Below script for when we first checked for only 100 samples

"""
def load_data(path="data/processed/all_beauty_merged.parquet"):
    return pd.read_parquet(path)

def run_sentiment_analysis(df, text_column="text", sample_size=None):
    
    #Runs sentiment analysis on review text using a pretrained model.
    #Adds two new columns: sentiment_label, sentiment_score

    sentiment_model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    if sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    # Truncate long reviews - the model has a 512 token limit
    texts = df[text_column].astype(str).apply(lambda x: x[:512]).tolist()

    results = sentiment_model(texts, truncation=True)

    df["sentiment_label"] = [r["label"] for r in results]
    df["sentiment_score"] = [r["score"] for r in results]

    return df

if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows")

    # Start with a small sample to test quickly before running on everything
    df_with_sentiment = run_sentiment_analysis(df, sample_size=100)

    print(df_with_sentiment[["text", "rating", "sentiment_label", "sentiment_score"]].head(10))

    df_with_sentiment.to_parquet("data/processed/all_beauty_with_sentiment_sample.parquet")
    print("Saved sample results.")
"""