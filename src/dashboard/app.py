import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.summarization.summarize import summarize_product
from src.rag.rag_pipeline import ask_question

st.set_page_config(page_title="Product Intelligence Dashboard", layout="wide")

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    .badge-mismatch  { color:#f59e0b; font-weight:600; font-size:0.78rem; }
    .badge-suspicious{ color:#ef4444; font-weight:600; font-size:0.78rem; }
</style>
""", unsafe_allow_html=True)

import numpy as np

# ── Data ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    data = pd.read_parquet("data/processed/all_beauty_curated_final.parquet")
    # Ensure boolean column is clean — parquet sometimes stores as object-dtype
    if "sentiment_mismatch" in data.columns:
        data["sentiment_mismatch"] = data["sentiment_mismatch"].astype(bool)
    # Parquet stores list columns as numpy arrays, which are unhashable.
    # Convert ALL object-dtype columns containing arrays to plain Python lists.
    for col in data.columns:
        if data[col].dtype == object:
            data[col] = data[col].apply(
                lambda x: x.tolist() if isinstance(x, np.ndarray) else x
            )
    return data

df = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🛍️ Product Intelligence")
product_titles = sorted(df["product_title"].dropna().unique().tolist())
selected_title = st.sidebar.selectbox("Choose a product", product_titles, key="main_product")

product_df = df[df["product_title"] == selected_title]
parent_asin = product_df["parent_asin"].iloc[0]

st.title(selected_title)
total_on_amazon = int(product_df["rating_number"].iloc[0])
st.caption(
    f"Showing {len(product_df)} of {total_on_amazon} total ratings on Amazon · "
    f"Average rating: {product_df['rating'].mean():.1f} ⭐"
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "🤖 AI Summary",
    "📝 Reviews",
    "💬 Ask a Question",
    "🔀 Compare Products",
    "📈 Trending",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Overview
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total reviews", len(product_df))
    col2.metric("Average rating", f"{product_df['rating'].mean():.1f} ⭐")
    mismatch_pct = product_df["sentiment_mismatch"].mean() * 100
    col3.metric("Sentiment/rating mismatch", f"{mismatch_pct:.0f}%")
    suspicious_pct = (product_df["fake_review_suspicion_score"] >= 2).mean() * 100
    col4.metric("Suspicious reviews", f"{suspicious_pct:.0f}%")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Rating distribution")
        rating_counts = product_df["rating"].value_counts().sort_index()
        st.bar_chart(rating_counts)

        st.subheader("Sentiment breakdown")
        sentiment_counts = product_df["sentiment_label"].value_counts()
        st.bar_chart(sentiment_counts)

    with col_right:
        st.subheader("Suspicion score distribution")
        suspicion_counts = (
            product_df["fake_review_suspicion_score"]
            .value_counts()
            .sort_index()
            .rename(index={0: "0 – Clean", 1: "1 – Low", 2: "2 – Medium", 3: "3 – High", 4: "4 – Max"})
        )
        st.bar_chart(suspicion_counts)
        st.caption(
            "Score ≥ 2 is flagged as suspicious. Signals: near-duplicate text (+2), "
            "unverified + extreme rating (+1), low-effort + unverified (+1)."
        )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — AI Summary
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("AI-generated summary of customer feedback")
    if st.button("Generate summary"):
        with st.spinner("Summarizing reviews via Groq (Map-Reduce)..."):
            result = summarize_product(df, parent_asin)
        if result:
            st.write(result["summary"])
        else:
            st.warning("Not enough reviews to summarize.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Reviews
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Individual reviews")

    filter_col, export_col = st.columns([3, 1])
    with filter_col:
        show_suspicious_only = st.checkbox("Show only suspicious reviews (score ≥ 2)")
    with export_col:
        pass  # placeholder for alignment

    display_df = product_df.copy()
    if show_suspicious_only:
        display_df = display_df[display_df["fake_review_suspicion_score"] >= 2]

    # ── CSV Export ────────────────────────────────────────────────────────────
    export_cols = ["rating", "text", "verified_purchase", "sentiment_label",
                   "sentiment_mismatch", "fake_review_suspicion_score", "fake_review_reasons"]
    available_export_cols = [c for c in export_cols if c in display_df.columns]
    csv_bytes = display_df[available_export_cols].to_csv(index=False).encode("utf-8")

    st.download_button(
        label=f"⬇️ Download {len(display_df)} reviews as CSV",
        data=csv_bytes,
        file_name=f"{selected_title[:40].replace(' ', '_')}_reviews.csv",
        mime="text/csv",
    )

    st.markdown("---")

    for _, row in display_df.iterrows():
        with st.container(border=True):
            cols = st.columns([1, 5])
            cols[0].write(f"**{row['rating']}⭐**")
            cols[1].write(row["text"])
            badges = []
            if row.get("sentiment_mismatch"):
                badges.append("⚠️ Sentiment/rating mismatch")
            if row.get("fake_review_suspicion_score", 0) >= 2:
                badges.append(f"🚩 Suspicious: {', '.join(row['fake_review_reasons'])}")
            if badges:
                st.caption(" | ".join(badges))

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — Ask a Question (RAG)
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Ask a question about this product")
    question = st.text_input("Your question", placeholder="e.g. Does this product stain skin?")
    if question:
        with st.spinner("Searching reviews and generating answer..."):
            answer = ask_question(question, parent_asin=parent_asin)
        st.write(answer)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — Product Comparison
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.subheader("Compare two products side-by-side")

    compare_col1, compare_col2 = st.columns(2)

    with compare_col1:
        product_a_title = st.selectbox(
            "Product A", product_titles,
            index=product_titles.index(selected_title),
            key="compare_a"
        )
    with compare_col2:
        default_b = min(1, len(product_titles) - 1)
        product_b_title = st.selectbox(
            "Product B", product_titles,
            index=default_b,
            key="compare_b"
        )

    df_a = df[df["product_title"] == product_a_title]
    df_b = df[df["product_title"] == product_b_title]

    # ── Metric comparison ─────────────────────────────────────────────────────
    st.markdown("#### Key metrics")
    m1, m2, m3, m4 = st.columns(4)

    def pct(bool_series):
        """Returns percentage of True values in a boolean Series."""
        return f"{bool_series.astype(bool).mean() * 100:.0f}%"

    mismatch_a = df_a["sentiment_mismatch"].astype(bool)
    mismatch_b = df_b["sentiment_mismatch"].astype(bool)
    suspicious_a = (df_a["fake_review_suspicion_score"] >= 2)
    suspicious_b = (df_b["fake_review_suspicion_score"] >= 2)

    m1.metric(
        "Avg rating",
        f"{df_a['rating'].mean():.2f} ⭐",
        delta=f"{df_a['rating'].mean() - df_b['rating'].mean():+.2f} vs B",
    )
    m2.metric("Reviews (A vs B)", len(df_a), delta=f"{len(df_a) - len(df_b):+d}")
    m3.metric(
        "Mismatch %",
        pct(mismatch_a),
        delta=f"{mismatch_a.mean() - mismatch_b.mean():+.1%} vs B",
    )
    m4.metric(
        "Suspicious %",
        pct(suspicious_a),
        delta=f"{suspicious_a.mean() - suspicious_b.mean():+.1%} vs B",
    )

    # ── Rating distribution comparison ────────────────────────────────────────
    st.markdown("#### Rating distributions")
    chart_col_a, chart_col_b = st.columns(2)

    with chart_col_a:
        st.caption(f"**A:** {product_a_title[:60]}")
        st.bar_chart(df_a["rating"].value_counts().sort_index())

    with chart_col_b:
        st.caption(f"**B:** {product_b_title[:60]}")
        st.bar_chart(df_b["rating"].value_counts().sort_index())

    # ── Sentiment comparison ───────────────────────────────────────────────────
    st.markdown("#### Sentiment breakdown")
    sent_col_a, sent_col_b = st.columns(2)

    with sent_col_a:
        st.bar_chart(df_a["sentiment_label"].value_counts())

    with sent_col_b:
        st.bar_chart(df_b["sentiment_label"].value_counts())

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — Trending
# ─────────────────────────────────────────────────────────────────────────────
with tab6:
    st.subheader("Dataset-wide product leaderboards")

    @st.cache_data
    def compute_trending(df):
        grp = df.groupby("product_title")
        summary = pd.DataFrame({
            "Review Count": grp.size(),
            "Avg Rating": grp["rating"].mean().round(2),
            "Mismatch %": (grp["sentiment_mismatch"].mean() * 100).round(1),
            "Suspicious %": (
                grp["fake_review_suspicion_score"]
                .apply(lambda s: (s >= 2).mean() * 100)
                .round(1)
            ),
        })
        return summary

    trending = compute_trending(df)

    trend_col1, trend_col2 = st.columns(2)

    with trend_col1:
        st.markdown("#### 🏆 Most reviewed products")
        st.dataframe(
            trending.sort_values("Review Count", ascending=False)
            .head(10)[["Review Count", "Avg Rating"]],
            width="stretch",
        )

        st.markdown("#### ⭐ Highest rated products")
        st.dataframe(
            trending[trending["Review Count"] >= 20]
            .sort_values("Avg Rating", ascending=False)
            .head(10)[["Avg Rating", "Review Count"]],
            width="stretch",
        )

    with trend_col2:
        st.markdown("#### 🚩 Highest suspicious review rate")
        st.dataframe(
            trending.sort_values("Suspicious %", ascending=False)
            .head(10)[["Suspicious %", "Review Count", "Avg Rating"]],
            width="stretch",
        )

        st.markdown("#### ⚠️ Highest sentiment mismatch rate")
        st.dataframe(
            trending.sort_values("Mismatch %", ascending=False)
            .head(10)[["Mismatch %", "Avg Rating", "Review Count"]],
            width="stretch",
        )