import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.summarization.summarize import summarize_product
from src.rag.rag_pipeline import ask_question

st.set_page_config(page_title="Product Intelligence Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_parquet("data/processed/all_beauty_curated_final.parquet")

df = load_data()

st.sidebar.title("🛍️ Product Intelligence")
product_titles = sorted(df["product_title"].dropna().unique().tolist())
selected_title = st.sidebar.selectbox("Choose a product", product_titles)

product_df = df[df["product_title"] == selected_title]
parent_asin = product_df["parent_asin"].iloc[0]

st.title(selected_title)
total_on_amazon = int(product_df["rating_number"].iloc[0])
st.caption(f"Showing {len(product_df)} of {total_on_amazon} total ratings on Amazon · Average rating: {product_df['rating'].mean():.1f} ⭐")

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🤖 AI Summary", "📝 Reviews", "💬 Ask a Question"])

with tab1:
    col1, col2, col3 = st.columns(3)
    col1.metric("Total reviews", len(product_df))
    col2.metric("Average rating", f"{product_df['rating'].mean():.1f}")
    mismatch_pct = product_df["sentiment_mismatch"].mean() * 100
    col3.metric("Sentiment/rating mismatch", f"{mismatch_pct:.0f}%")

    st.subheader("Rating distribution")
    rating_counts = product_df["rating"].value_counts().sort_index()
    st.bar_chart(rating_counts)

    st.subheader("Sentiment breakdown")
    sentiment_counts = product_df["sentiment_label"].value_counts()
    st.bar_chart(sentiment_counts)

with tab2:
    st.subheader("AI-generated summary of customer feedback")
    if st.button("Generate summary"):
        with st.spinner("Summarizing reviews..."):
            result = summarize_product(df, parent_asin)
        if result:
            st.write(result["summary"])
        else:
            st.warning("Not enough reviews to summarize.")

with tab3:
    st.subheader("Individual reviews")

    show_suspicious_only = st.checkbox("Show only suspicious reviews")

    display_df = product_df.copy()
    if show_suspicious_only:
        display_df = display_df[display_df["fake_review_suspicion_score"] >= 2]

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

with tab4:
    st.subheader("Ask a question about this product")
    question = st.text_input("Your question", placeholder="e.g. Does this product stain skin?")
    if question:
        with st.spinner("Searching reviews and generating answer..."):
            answer = ask_question(question, parent_asin=parent_asin)
        st.write(answer)