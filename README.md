---
title: E-commerce Product Intelligence
emoji: 🛍️
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🛍️ E-commerce Product Intelligence

> An end-to-end NLP & LLM pipeline that turns raw Amazon review data into actionable product insights — with fake review detection, sentiment mismatch analysis, AI-generated summaries, and a RAG-powered Q&A dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)
![Groq](https://img.shields.io/badge/LLM-Groq%20%7C%20Llama--3.1-orange)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple)
![HuggingFace](https://img.shields.io/badge/NLP-HuggingFace%20Transformers-yellow?logo=huggingface)

---

## 📌 What This Does

| Capability | How |
|---|---|
| **Sentiment Analysis** | DistilBERT classifies each review; mismatches with star rating flagged |
| **Fake Review Detection** | Embedding similarity + heuristic scoring (unverified + extreme + low-effort) |
| **AI Summaries** | Map-Reduce over review chunks → concise product synthesis via Groq LLM |
| **RAG Q&A** | ChromaDB vector search → Groq answers grounded in actual reviews |
| **Interactive Dashboard** | Streamlit UI: overview metrics, AI summary, review browser, Q&A, comparison, trending |

**Dataset**: Amazon `All_Beauty` category — 55K reviews across 187 high-volume products.

---

## 🏗️ Architecture

```
Raw Data (JSONL + Parquet)
         │
         ▼
┌─────────────────────────┐
│  1. Ingestion & Resample │  src/ingestion/resample.py
│  Top 300 products        │  → all_beauty_curated.parquet
│  ≥ 10 written reviews    │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  2. Sentiment Analysis  │  src/sentiment/analyze.py
│  DistilBERT SST-2       │  → all_beauty_curated_with_sentiment.parquet
│  + mismatch detection   │
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  3. Fake Review         │  src/fake_review/detector.py
│     Detection           │  → all_beauty_curated_final.parquet
│  Embedding similarity   │
│  + heuristic scoring    │
└──────────┬──────────────┘
           │
      ┌────┴────┐
      ▼         ▼
┌──────────┐  ┌──────────────────────┐
│ 4. Map-  │  │  5. RAG Vector Store │
│  Reduce  │  │  ChromaDB +          │
│  Summary │  │  all-MiniLM-L6-v2   │
│  (Groq)  │  │  (Groq for answers) │
└────┬─────┘  └──────────┬───────────┘
     └─────────┬──────────┘
               ▼
    ┌─────────────────────┐
    │  6. Streamlit       │
    │     Dashboard       │
    │  6 tabs · filters · │
    │  CSV export · RAG   │
    └─────────────────────┘
```

---

## 📂 Project Structure

```
ecommerce-product-intelligence/
├── data/
│   ├── raw/                        # Source: Amazon JSONL + metadata Parquet
│   ├── processed/
│   │   ├── all_beauty_curated.parquet
│   │   ├── all_beauty_curated_with_sentiment.parquet
│   │   └── all_beauty_curated_final.parquet   ← used by dashboard & RAG
│   └── chroma_db/                  # Persistent ChromaDB vector store
├── src/
│   ├── ingestion/resample.py       # Product filtering & review sampling
│   ├── sentiment/analyze.py        # DistilBERT sentiment + mismatch scoring
│   ├── fake_review/detector.py     # Duplicate embedding + suspicion heuristics
│   ├── summarization/summarize.py  # Groq Map-Reduce summarizer
│   ├── rag/rag_pipeline.py         # ChromaDB indexer + Groq RAG answerer
│   └── dashboard/app.py            # Streamlit multi-tab UI
├── tests/
│   ├── test_ingestion.py
│   ├── test_sentiment.py
│   ├── test_fake_review.py
│   └── test_rag.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pytest.ini
└── .env                            # GROQ_API_KEY (not committed)
```

---

## 🚀 Quick Start

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/your-username/ecommerce-product-intelligence.git
cd ecommerce-product-intelligence

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure API Key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

### 3. Place Raw Data

Download the Amazon `All_Beauty` dataset from [Amazon Review Data (2023)](https://amazon-reviews-2023.github.io/) and place the files in `data/raw/`:

```
data/raw/
├── All_Beauty.jsonl           # Review data
└── full-00000-of-00001.parquet  # Product metadata
```

### 4. Run the Pipeline (one-time)

Run each step in order. The processed outputs are saved to `data/processed/`.

```bash
# Step 1: Ingestion
python -m src.ingestion.resample

# Step 2: Sentiment analysis (GPU recommended; takes ~10 min on CPU for 55K reviews)
python -m src.sentiment.analyze

# Step 3: Fake review detection
python -m src.fake_review.detector

# Step 4: Build ChromaDB vector store
python -m src.rag.rag_pipeline
```

> **Note**: Steps 2 and 3 load transformer models from HuggingFace on first run (auto-downloaded, ~400 MB total).

### 5. Launch the Dashboard

```bash
streamlit run src/dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🐳 Docker

```bash
# Build image
docker build -t ecomm-intel .

# Run with docker-compose (recommended)
docker-compose up

# Dashboard available at http://localhost:8501
```

> **Note**: Ensure `data/processed/` and `data/chroma_db/` are populated before building the Docker image — the container serves the pre-built data, it does not re-run the pipeline.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

Tests use synthetic DataFrames and mocked external calls — no real data files, no model loading, no API keys required.

---

## 📊 Dashboard Overview

| Tab | What you see |
|-----|-------------|
| **📊 Overview** | Review count, avg rating, mismatch %, rating distribution bar chart, sentiment breakdown, suspicion score histogram |
| **🤖 AI Summary** | On-demand Groq Map-Reduce summary of all reviews for the selected product |
| **📝 Reviews** | Paginated review browser with sentiment mismatch ⚠️ and suspicion 🚩 badges; filter by suspicious only; CSV download |
| **💬 Ask a Question** | RAG Q&A — type any question regarding the product, get a grounded answer from actual reviews |
| **🔀 Compare Products** | Side-by-side metric comparison of two products |
| **📈 Trending** | Dataset-wide leaderboard: most-reviewed, highest suspicion rate, worst sentiment mismatch |

---

## 🔍 Key Design Decisions

**Why Map-Reduce for summaries?**  
Groq's context window can't fit 300+ reviews at once. Chunking into 15-review batches and then summarizing the summaries produces coherent, grounded results at any scale.

**Why heuristic fake review scoring rather than a classifier?**  
The dataset has no ground-truth "fake" labels. A lightweight heuristic (near-duplicate embedding + unverified purchase + extreme rating + low effort) provides interpretable, explainable flags without requiring labeled training data.

**Why ChromaDB for RAG?**  
Persistent, local, zero-infrastructure. The `all-MiniLM-L6-v2` embeddings are fast and compact; filtered queries by `parent_asin` keep answers grounded to the specific product being viewed.

---

## 📦 Tech Stack

| Layer | Technology |
|---|---|
| Data processing | `pandas`, `pyarrow` |
| Sentiment NLP | `transformers` (DistilBERT SST-2), `torch` |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) |
| Vector search | `chromadb` |
| LLM inference | `groq` (llama-3.1-8b-instant) |
| Dashboard | `streamlit` |
| Testing | `pytest`, `pytest-mock` |
| Containerization | Docker, docker-compose |
