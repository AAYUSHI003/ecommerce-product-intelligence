import pandas as pd
from src.rag.rag_pipeline import get_collection

df = pd.read_parquet("data/processed/all_beauty_with_fake_review_flags.parquet")
matching = df[df["product_title"].str.contains("Bella and Bear", na=False)]
parent_asin = matching["parent_asin"].unique()[0]
print(f"parent_asin: {parent_asin}")

collection = get_collection()
results = collection.query(
    query_texts=["is this usable on wet lashes"],
    n_results=15,
    where={"parent_asin": str(parent_asin)}
)

for doc in results["documents"][0]:
    print(doc)
    print("---")