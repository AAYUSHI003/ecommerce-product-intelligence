import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
import streamlit as st

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
    api_key = st.secrets["GROQ_API_KEY"]

client = Groq(api_key=api_key)

def summarize_chunk(reviews_text, product_title):
    """Summarizes a chunk of reviews for one product."""
    prompt = f"""You are analyzing customer reviews for the product: "{product_title}"

Here are some reviews:
{reviews_text}

Summarize the key themes in 3-4 sentences: what customers like, what they dislike, and any recurring complaints or praise. Be specific and concise. Do not start with generic phrases like "Based on the reviews" — jump straight into the substance.."""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=200
    )
    return response.choices[0].message.content

def chunk_reviews(reviews, chunk_size=15):
    """Splits a list of review texts into chunks."""
    for i in range(0, len(reviews), chunk_size):
        yield reviews[i:i + chunk_size]

def summarize_product(df, parent_asin, chunk_size=15):
    """Map-reduce summarization for a single product's reviews."""
    product_reviews = df[df["parent_asin"] == parent_asin]
    if len(product_reviews) == 0:
        return None

    product_title = product_reviews["product_title"].iloc[0]
    review_texts = product_reviews["text"].astype(str).tolist()

    # Map step: summarize each chunk
    chunk_summaries = []
    for chunk in chunk_reviews(review_texts, chunk_size):
        combined_text = "\n---\n".join(chunk)
        summary = summarize_chunk(combined_text, product_title)
        chunk_summaries.append(summary)

    # Reduce step: summarize the summaries if there's more than one chunk
    if len(chunk_summaries) == 1:
        final_summary = chunk_summaries[0]
    else:
        combined_summaries = "\n---\n".join(chunk_summaries)
        final_summary = summarize_chunk(combined_summaries, product_title)

    return {
        "parent_asin": parent_asin,
        "product_title": product_title,
        "num_reviews": len(product_reviews),
        "summary": final_summary
    }

if __name__ == "__main__":
    df = pd.read_parquet("data/processed/all_beauty_with_sentiment_full.parquet")

    # Find products with the most reviews - good candidates to test on
    top_products = df["parent_asin"].value_counts().head(5).index.tolist()

    results = []
    for asin in top_products:
        print(f"Summarizing product {asin}...")
        result = summarize_product(df, asin)
        if result:
            results.append(result)
            print(f"  -> {result['num_reviews']} reviews, summary generated")

    summary_df = pd.DataFrame(results)
    print("\n", summary_df[["product_title", "num_reviews", "summary"]])

    summary_df.to_parquet("data/processed/product_summaries_sample.parquet")
    print("\nSaved to data/processed/product_summaries_sample.parquet")