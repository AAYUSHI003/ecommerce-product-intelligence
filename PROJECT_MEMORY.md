# E-commerce Product Intelligence - Project Memory & Architecture Context

## 📌 Project Overview
**Project Name**: E-commerce Product Intelligence (`ecommerce-product-intelligence`)
**Domain**: E-commerce Analytics, NLP, LLM Engineering, RAG & Fake Review Detection
**Dataset**: Amazon Product Reviews (`All_Beauty` category - metadata & JSON lines)

This project provides an end-to-end intelligence system that ingests raw Amazon product review data, processes and cleans it, extracts deep NLP insights (sentiment mismatch & suspicious fake review detection), generates Map-Reduce summaries via Groq LLM, provides vector search RAG Q&A per product, and visualizes everything via an interactive Streamlit dashboard.

---

## 🚀 Current Stage & Status
**Stage**: **Phase 2 Complete — Tests, Enhanced Dashboard, Docker**
- All 5 core data processing pipelines fully built, tested, and documented.
- Final dataset: `data/processed/all_beauty_curated_final.parquet` (~55K reviews across 187 products).
- Chroma vector database: `data/chroma_db/`
- Streamlit dashboard: **6 tabs** (Overview, AI Summary, Reviews + CSV Export, Q&A, Product Comparison, Trending).
- Test suite: `tests/` — 20 pytest tests covering ingestion, sentiment, fake review, and RAG modules. No model loading required.
- Docker: `Dockerfile` + `docker-compose.yml` + `.dockerignore` for containerized deployment.
- README: Full professional documentation with architecture diagram, setup guide, and dashboard overview.

---

## 🛠️ Codebase Architecture & Components

```
ecommerce-product-intelligence/
├── data/
│   ├── raw/                       # Raw parquet metadata & All_Beauty JSONL files
│   ├── processed/                 # Cleaned & enriched parquet datasets
│   │   ├── all_beauty_curated.parquet
│   │   ├── all_beauty_curated_with_sentiment.parquet
│   │   └── all_beauty_curated_final.parquet  # <-- Final dataset used by Dashboard & RAG
│   └── chroma_db/                 # Persistent ChromaDB vector store
├── src/
│   ├── ingestion/
│   │   └── resample.py            # Filters top N products with >=10 written reviews
│   ├── sentiment/
│   │   └── analyze.py             # Hugging Face DistilBERT sentiment & mismatch scoring
│   ├── fake_review/
│   │   └── detector.py            # SentenceTransformers duplicate text + suspicion scoring
│   ├── summarization/
│   │   └── summarize.py           # Map-Reduce review summarizer using Groq (llama-3.1-8b-instant)
│   ├── rag/
│   │   └── rag_pipeline.py        # ChromaDB indexer & Groq RAG answer generator
│   └── dashboard/
│       └── app.py                 # Streamlit UI with 6 tabs (Overview, Summary, Reviews+Export, Q&A, Compare, Trending)
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py          # 5 tests — filtering logic (synthetic DataFrames, tmp_path)
│   ├── test_sentiment.py          # 8 tests — rating_to_sentiment + mismatch logic (no model)
│   ├── test_fake_review.py        # 9 tests — heuristic scoring (pre-set columns, no embeddings)
│   └── test_rag.py                # 5 tests — ask_question (mocked Chroma + Groq)
├── Dockerfile                     # python:3.11-slim, copies processed data, exposes 8501
├── docker-compose.yml             # Service with volume mounts for data/
├── .dockerignore                  # Excludes venv, raw data, git
├── pytest.ini                     # Pytest config pointing to tests/
├── debug_rag.py                   # Script to debug/test ChromaDB queries per product
├── requirements.txt               # Dependencies (incl. pytest, pytest-mock, tqdm, numpy)
└── .env                           # Environment variables (GROQ_API_KEY)
```

---

## 🔄 Data Pipeline Workflow

1. **Ingestion & Resampling (`src/ingestion/resample.py`)**:
   - Selects top 300 products with $\ge 20$ Amazon ratings.
   - Filters out sparse products, retaining products with $\ge 10$ actual written reviews.
   - Yields ~55K quality reviews across 187 products.

2. **Sentiment Analysis (`src/sentiment/analyze.py`)**:
   - Model: `distilbert-base-uncased-finetuned-sst-2-english`.
   - Truncates text to 512 chars; computes `sentiment_label` and `sentiment_score`.
   - Flags `sentiment_mismatch` where star rating expectations (4-5=POSITIVE, 1-2=NEGATIVE) conflict with DistilBERT predictions.

3. **Fake Review Detection (`src/fake_review/detector.py`)**:
   - Model: `sentence-transformers/all-MiniLM-L6-v2` for cosine similarity cosine-matching ($\ge 0.92$ threshold for near-duplicate texts).
   - Identifies low-effort extreme ratings ($\le 4$ words on 1 or 5 star reviews).
   - Computes `fake_review_suspicion_score` combining within-product near-duplicate text (+2) and unverified purchase + extreme rating (+1). Reviews scoring >= 2 are flagged. Short reviews alone are not penalized, since brief negative reviews like "Don't waste your money" are normal.

4. **Summarization (`src/summarization/summarize.py`)**:
   - Map phase: Breaks reviews into 15-review chunks and calls Groq `llama-3.1-8b-instant` to summarize key praise/complaints.
   - Reduce phase: Combines chunk summaries into a concise 3-4 sentence product synthesis.

5. **RAG Vector Search (`src/rag/rag_pipeline.py`)**:
   - Indexes all product review texts into ChromaDB with `all-MiniLM-L6-v2` embeddings.
   - Retrieves top 15 matching reviews filtered by `parent_asin`.
   - Generates grounded, flowing 3-4 sentence answers using Groq `llama-3.1-8b-instant`.

6. **Dashboard (`src/dashboard/app.py`)**:
   - Tab 1: Overview metrics, rating/sentiment/suspicion charts (4 KPI cards).
   - Tab 2: On-demand AI product summary generation.
   - Tab 3: Interactive review browser with suspicion/mismatch badges, filter toggle, CSV download.
   - Tab 4: Product-specific AI Q&A via RAG.
   - Tab 5: Side-by-side product comparison (metrics + charts).
   - Tab 6: Dataset-wide leaderboards (most reviewed, highest rated, most suspicious, most mismatch).

---

## ⚙️ Environment & Setup
- **Python Dependencies**: `pandas`, `pyarrow`, `numpy`, `scikit-learn`, `transformers`, `torch`, `sentence-transformers`, `chromadb`, `groq`, `streamlit`, `python-dotenv`, `tqdm`, `pytest`, `pytest-mock`
- **Environment Variables**: `GROQ_API_KEY` set in `.env`.
- **Run Dashboard**: `streamlit run src/dashboard/app.py`
- **Run Tests**: `pytest tests/ -v`
- **Docker**: `docker-compose up` (pre-populate `data/processed/` and `data/chroma_db/` first)

---

## 🎯 Future Enhancements / Next Potential Steps
- Deploy dashboard to Streamlit Cloud.
- Expand dataset coverage or add real-time scraping capabilities.
- Add a CI/CD workflow (GitHub Actions) to run `pytest` on every push.
- LLM-powered fake review explanation — have Groq explain *why* a review is suspicious.

