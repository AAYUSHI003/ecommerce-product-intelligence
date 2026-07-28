import pandas as pd

def build_curated_sample(meta_path, reviews_path, min_reviews_per_product=20, top_n_products=300):
    """
    Instead of randomly sampling reviews across all products (which leaves most
    products with only 1-2 reviews), this picks a smaller set of well-reviewed
    products and keeps most/all of their actual reviews - giving genuinely
    reliable data per product.
    """
    meta = pd.read_parquet(meta_path)
    reviews = pd.read_json(reviews_path, lines=True)

    # Guard: empty JSONL produces a column-less DataFrame — return empty early
    if reviews.empty or "parent_asin" not in reviews.columns:
        return pd.DataFrame()

    # Only consider products that genuinely have enough reviews on Amazon

    eligible_products = meta[meta["rating_number"] >= min_reviews_per_product]
    print(f"Products with at least {min_reviews_per_product} total reviews: {len(eligible_products)}")

    # Take the top N by review count - richest, most reliable products
    top_products = eligible_products.sort_values("rating_number", ascending=False).head(top_n_products)
    top_asins = set(top_products["parent_asin"])

    # Keep ALL reviews belonging to these chosen products (not a random subset)
    matched_reviews = reviews[reviews["parent_asin"].isin(top_asins)]
    print(f"Reviews collected for these {top_n_products} products: {len(matched_reviews)}")

    merged = matched_reviews.merge(top_products, on="parent_asin", how="left")

    merged = merged.rename(columns={
        "title_x": "review_title",
        "title_y": "product_title"
    })

    cols_to_keep = [
        "parent_asin", "asin", "product_title", "main_category",
        "rating", "review_title", "text", "verified_purchase", "timestamp",
        "helpful_vote", "average_rating", "rating_number", "description",
        "price", "store", "categories"
    ]
    merged_clean = merged[cols_to_keep]

    # Some products have high rating_number but few actual written reviews after joining.
    # Dropping any that fell below a reasonable threshold post-merge.
    #This throws out exactly those ~113 weak products (300 → 187) — the ones that technically passed the rating_number >= 20 bar but didn't actually have enough real written 
    #reviews to be useful for sentiment analysis, summarization, or RAG (all of which need actual review text to work, not just star counts).
    review_counts = merged_clean.groupby("parent_asin").size()
    valid_asins = review_counts[review_counts >= 10].index
    merged_clean = merged_clean[merged_clean["parent_asin"].isin(valid_asins)]

    return merged_clean

    

if __name__ == "__main__":
    df = build_curated_sample(
        meta_path="data/raw/full-00000-of-00001.parquet",  
        reviews_path="data/raw/All_Beauty.jsonl",
        min_reviews_per_product=20,
        top_n_products=300
    )

    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Unique products: {df['parent_asin'].nunique()}")
    print(f"Reviews per product - min: {df.groupby('parent_asin').size().min()}, "
          f"max: {df.groupby('parent_asin').size().max()}, "
          f"mean: {df.groupby('parent_asin').size().mean():.1f}")

    df.to_parquet("data/processed/all_beauty_curated.parquet")
    print("\nSaved to data/processed/all_beauty_curated.parquet")
    # Why this matters ?
    #Because the earlier concern (the eyelash curler with only 2 reviews looking misleadingly confident) was exactly this problem — a product with too little real data still showing up and making claims. This filter is the direct fix: every product now in the dataset has at least 10 real, actual written reviews behind it, so any sentiment score, AI summary, or RAG answer generated for it is backed by genuine substance, not a thin illusion of data.That's so cool
