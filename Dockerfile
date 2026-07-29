# ── Hugging Face Spaces Docker Deployment ─────────────────────────────────────
# HF Spaces runs containers as user "user" (uid 1000) and exposes port 7860.
# Secrets are injected as environment variables at runtime.

FROM python:3.11-slim

# System dependencies (needed by torch / sentence-transformers / chromadb)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install Python dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and pre-built data
COPY src/ ./src/
COPY data/processed/all_beauty_curated_final.parquet ./data/processed/
COPY data/chroma_db/ ./data/chroma_db/

# Make data directories writable for the non-root user (ChromaDB needs write access)
RUN chown -R user:user /app

# Streamlit config — disable telemetry and browser auto-open
RUN mkdir -p /home/user/.streamlit && \
    printf '[server]\n\
headless = true\n\
port = 7860\n\
address = "0.0.0.0"\n\
enableCORS = false\n\
enableXsrfProtection = false\n\
\n\
[browser]\n\
gatherUsageStats = false\n' > /home/user/.streamlit/config.toml && \
    chown -R user:user /home/user/.streamlit

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/_stcore/health || exit 1

CMD ["streamlit", "run", "src/dashboard/app.py"]
