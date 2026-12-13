import os
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from groq import Groq
import streamlit as st

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key and hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
    api_key = st.secrets["GROQ_API_KEY"]

client = Groq(api_key=api_key)

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "product_reviews"

def build_vector_store(df, limit=None):
    """
    Builds a Chroma vector store from reviews + product descriptions.
    Each review becomes a searchable chunk, tagged with product metadata.
    """
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # Reset collection if it already exists, so reruns don't duplicate data
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn
    )

    data = df.copy()
    if limit:
        data = data.sample(n=limit, random_state=42)

    documents = []
    metadatas = []
    ids = []

    for idx, row in data.iterrows():
        doc_text = f"Product: {row['product_title']}\nRating: {row['rating']}\nReview: {row['text']}"
        documents.append(doc_text)
        metadatas.append({
            "parent_asin": str(row["parent_asin"]),
            "product_title": str(row["product_title"]),
            "rating": float(row["rating"])
        })
        ids.append(f"review_{idx}")

    # Chroma prefers batched inserts for large volumes
    batch_size = 500
    for i in range(0, len(documents), batch_size):
        collection.add(
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size]
        )
        print(f"Indexed {min(i+batch_size, len(documents))}/{len(documents)} reviews")

    return collection

def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    return chroma_client.get_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)

def ask_question(question, n_results=15, parent_asin=None):
    """
    Retrieves relevant reviews and asks the LLM to answer using them as context.
    If parent_asin is provided, only searches reviews for that specific product.
    """
    collection = get_collection()

    query_kwargs = {"query_texts": [question], "n_results": n_results}
    if parent_asin:
        query_kwargs["where"] = {"parent_asin": str(parent_asin)}

    results = collection.query(**query_kwargs)
    retrieved_docs = results["documents"][0]

    if not retrieved_docs:
        return "There isn't enough review data for this specific product to answer that question."

    context = "\n---\n".join(retrieved_docs)

    prompt = f"""You are answering a question using real customer reviews as context.

Context (customer reviews):
{context}

Question: {question}

Answer in 3-4 sentences of flowing prose, not a numbered list. Focus on the 2-3 most recurring themes only, not every individual complaint. Be specific and grounded only in what these specific reviews say — do not generalize to other products or the broader market. Do not start with generic phrases like "Based on the reviews provided" — jump straight into the substance."""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=2000,
        reasoning_effort="low",
    )

    choice = response.choices[0]
    answer = choice.message.content
    if not answer or not answer.strip():
        return (f"[No answer generated. finish_reason={choice.finish_reason}, "
                f"usage={response.usage}]")
    return answer

if __name__ == "__main__":
    df = pd.read_parquet("data/processed/all_beauty_curated_final.parquet")

    print("Building vector store (this may take a few minutes for embeddings)...")
    # build_vector_store(df, limit=None)  # index everything - it's a manageable size now

    print("\nVector store ready. Testing a question...\n")
    question = "What do customers complain about most with brow or tint products?"
    answer = ask_question(question)
    print(f"Q: {question}\n")
    print(f"A: {answer}")