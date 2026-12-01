from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# -------------------- Chart Theme --------------------
px.defaults.template = "plotly_white"

px.defaults.color_discrete_sequence = [
    "#3157D5",
    "#06B6D4",
    "#8B5CF6",
    "#F59E0B",
    "#10B981",
    "#EC4899"
]

from sklearn.metrics.pairwise import cosine_similarity

# -------------------- Configuration --------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="AI Research Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- Custom Dashboard Styling --------------------
st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #101B35;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
    }

    h1, h2, h3 {
        color: #172554;
        font-weight: 700;
    }

    
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF, #F8FAFF);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #3157D5;
    box-shadow: 0 4px 14px rgba(30, 64, 175, 0.06);
    transition: transform 0.2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 20px rgba(30, 64, 175, 0.12);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #172554;
    font-weight: 800;
}


    div[data-testid="stPlotlyChart"] {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 10px;
    }

    div[data-testid="stButton"] button {
        background-color: #3157D5;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
    }

    div[data-testid="stButton"] button:hover {
        background-color: #203FA8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)



st.markdown("""
<div style="
    background: linear-gradient(120deg, #101B35, #3157D5);
    padding: 35px;
    border-radius: 18px;
    margin-bottom: 25px;
">
    <p style="color:#BFD0FF; font-size:14px; margin-bottom:8px;">
        AI-POWERED RESEARCH ANALYTICS
    </p>
    <h1 style="color:white; font-size:32px; margin:0;">
        Research Intelligence Platform
    </h1>
    <p style="color:#E0E7FF; font-size:16px; margin-top:12px;">
        Discover scientific trends, identify emerging topics,
        predict research directions and explore related papers.
    </p>
</div>
""", unsafe_allow_html=True)



# -------------------- Cached data loading --------------------
@st.cache_data(show_spinner="Loading research dataset...")
def load_csv(path):
    return pd.read_csv(path)

@st.cache_resource(show_spinner="Loading semantic recommendation model...")
def load_embeddings():
    path = MODEL_DIR / "paper_embeddings.npy"
    return np.load(path) if path.exists() else None

@st.cache_data
def load_main_data():
    df = load_csv(DATA_DIR / "research_papers_cleaned.csv")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["citations"] = pd.to_numeric(df["citations"], errors="coerce")
    for col in ["title", "abstract", "authors", "topics", "DOI"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    return df


def show_paper(row):
    title = row.get("title", "Untitled paper")
    year = row.get("year", "Year unavailable")
    citations = row.get("citations", "N/A")
    topics = row.get("topics", "")
    authors = row.get("authors", "")
    abstract = row.get("abstract", "")
    doi = str(row.get("DOI", "")).strip()

    with st.container(border=True):
        st.markdown(f"### 📄 {title}")

        col1, col2 = st.columns(2)

        with col1:
            st.caption(f"📅 Publication year: {year}")

        with col2:
            st.caption(f"📚 Citations: {citations}")

        if authors:
            st.write("**Authors**")
            st.write(authors)

        if topics:
            st.write("**Research topics**")
            st.write(topics)

        if abstract:
            with st.expander("Read full abstract"):
                st.write(abstract)

        if doi and doi.lower() not in ["nan", "none"]:
            doi_url = (
                doi if doi.startswith(("http://", "https://"))
                else f"https://doi.org/{doi}"
            )
            st.link_button("Open research paper ↗", doi_url)
        else:
            st.caption("DOI information unavailable for this paper.")


# -------------------- Sidebar navigation --------------------
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Research Trends", "Emerging Topics", "Trend Prediction",
     "Paper Recommendations", "Paper Clusters"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Data source: Member 2 handover package (OpenAlex metadata).")
st.sidebar.caption("Forecasts are exploratory estimates, not certain predictions.")

try:
    papers = load_main_data()
except Exception as exc:
    st.error(f"Could not load the cleaned dataset: {exc}")
    st.info("Check that data/research_papers_cleaned.csv exists in the project folder.")
    st.stop()

# -------------------- Home --------------------
if page == "Home":
    years = papers["year"].dropna()
    topics = papers["topics"].str.split(";").explode().str.strip()
    topics = topics[topics.ne("")]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Research papers", f"{len(papers):,}")
    c2.metric("Year range", f"{int(years.min())}–{int(years.max())}" if len(years) else "N/A")
    c3.metric("Unique topic labels", f"{topics.nunique():,}")
    c4.metric("Total citations", f"{int(papers['citations'].fillna(0).sum()):,}")

    st.subheader("Dataset overview")
    left, right = st.columns(2)
    with left:
        year_counts = papers.dropna(subset=["year"]).groupby("year").size().reset_index(name="Papers")
        fig = px.bar(year_counts, x="year", y="Papers", title="Papers by publication year")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top_topics = topics.value_counts().head(10).rename_axis("Topic").reset_index(name="Papers")
        fig = px.bar(top_topics.sort_values("Papers"), x="Papers", y="Topic",
                     orientation="h", title="Top 10 topic labels")
        st.plotly_chart(fig, use_container_width=True)

    # ---------------- Recommendation Model Performance ----------------
    st.subheader("Recommendation Model Performance")
    st.caption("Previously saved evaluation results for 20 research-paper queries.")

    evaluation_path = OUTPUT_DIR / "recommendation_evaluation" / "model_comparison.csv"

    if evaluation_path.exists():
        evaluation = load_csv(evaluation_path)

        metric_cols = st.columns(len(evaluation))

        for i, row in evaluation.iterrows():
            with metric_cols[i]:
                st.markdown(f"**{row['Method']}**")
                st.metric("Precision@5", f"{row['Precision@5']:.0%}")
                st.metric("MRR", f"{row['MRR']:.4f}")

        st.caption(
            "Sentence Transformers achieved higher scores in the saved evaluation. "
            "The original reviewed evaluation input is currently unavailable, "
            "so these results have not been independently reproduced."
        )
    else:
        st.info("Recommendation evaluation results are unavailable.")

    st.subheader("What you can explore")
    st.markdown("""
    - **Research Trends:** how topic-wise publication activity changes over time.
    - **Emerging Topics:** topics with the strongest upward trend indicator.
    - **Trend Prediction:** estimated topic shares for future years.
    - **Paper Recommendations:** find five semantically similar papers.
    - **Paper Clusters:** inspect papers grouped by the K-Means model.
    """)

# -------------------- Research Trends --------------------
elif page == "Research Trends":
    st.header("Research Trends")
    path = OUTPUT_DIR / "topic_trend_analysis.csv"
    if not path.exists():
        st.warning("Topic trend output is missing.")
        st.stop()
    trends = load_csv(path)
    trends["year"] = pd.to_numeric(trends["year"], errors="coerce")
    topic_options = sorted(trends["topic_list"].dropna().unique().tolist())
    selected = st.multiselect("Choose research topics", topic_options,
                              default=topic_options[:5])
    filtered = trends[trends["topic_list"].isin(selected)]
    if filtered.empty:
        st.info("Select at least one topic to display its trend.")
    else:
        fig = px.line(filtered, x="year", y="paper_count", color="topic_list",
                      markers=True, title="Year-wise publication counts by topic",
                      labels={"year": "Publication year", "paper_count": "Number of papers",
                              "topic_list": "Research topic"})
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.line(filtered, x="year", y="percentage", color="topic_list",
                       markers=True, title="Topic share of yearly publications (%)")
        st.plotly_chart(fig2, use_container_width=True)
        st.dataframe(filtered.sort_values(["topic_list", "year"]), use_container_width=True)

# -------------------- Emerging Topics --------------------
elif page == "Emerging Topics":
    st.header("Emerging Research Topics")
    emerging_path = OUTPUT_DIR / "emerging_topics.csv"
    declining_path = OUTPUT_DIR / "declining_topics.csv"
    if not emerging_path.exists():
        st.warning("Emerging-topic output is missing.")
        st.stop()
    emerging = load_csv(emerging_path)
    st.caption("Ranked using the trend slope calculated from yearly topic percentages. This is a growth indicator, not proof of future importance.")
    display_cols = [c for c in ["topic", "total_papers", "trend_slope",
                                "first_year_percentage", "latest_year_percentage",
                                "percentage_change"] if c in emerging.columns]
    st.dataframe(emerging[display_cols], use_container_width=True, hide_index=True)
    if not emerging.empty:
        fig = px.bar(emerging.sort_values("trend_slope"), x="trend_slope", y="topic",
                     orientation="h", color="trend_slope",
                     title="Top emerging topics by trend slope",
                     labels={"trend_slope": "Trend slope", "topic": "Research topic"})
        st.plotly_chart(fig, use_container_width=True)
    if declining_path.exists():
        with st.expander("View declining topics"):
            declining = load_csv(declining_path)
            st.dataframe(declining[display_cols], use_container_width=True, hide_index=True)

# -------------------- Trend Prediction --------------------
elif page == "Trend Prediction":
    st.header("Research Trend Prediction")
    forecast_path = OUTPUT_DIR / "forecasting" / "future_topic_forecasts.csv"
    history_path = OUTPUT_DIR / "topic_trend_analysis.csv"
    if not forecast_path.exists() or not history_path.exists():
        st.warning("Forecast or historical trend output is missing.")
        st.stop()
    forecast = load_csv(forecast_path)
    history = load_csv(history_path)
    forecast["year"] = pd.to_numeric(forecast["year"], errors="coerce")
    forecast["predicted_percentage"] = pd.to_numeric(forecast["predicted_percentage"], errors="coerce")
    topic_options = sorted(forecast["topic"].dropna().unique().tolist())
    chosen = st.selectbox("Select a topic", topic_options)
    hist = history[history["topic_list"] == chosen][["year", "percentage"]].copy()
    hist["Type"] = "Historical"
    hist = hist.rename(columns={"percentage": "Topic share (%)"})
    fut = forecast[forecast["topic"] == chosen][["year", "predicted_percentage"]].copy()
    fut["Type"] = "Forecast"
    fut = fut.rename(columns={"predicted_percentage": "Topic share (%)"})
    combined = pd.concat([hist, fut], ignore_index=True).sort_values("year")
    fig = px.line(combined, x="year", y="Topic share (%)", color="Type",
                  markers=True, title=f"Historical and forecast topic share: {chosen}")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fut, use_container_width=True, hide_index=True)
    model_names = forecast.loc[forecast["topic"] == chosen, "selected_model"].dropna().unique()
    if len(model_names):
        st.caption(f"Forecasting model selected by Member 2: {model_names[0]}")
    st.warning("Forecast values are exploratory estimates based on historical data. They should not be interpreted as guaranteed outcomes.")

# -------------------- Paper Recommendations --------------------
elif page == "Paper Recommendations":
    st.header("Semantic Paper Recommendations")
    st.write("Search for a paper by title, select it, and retrieve the five most similar papers using the saved sentence-embedding vectors.")
    embeddings = load_embeddings()
    if embeddings is None:
        st.error("The saved paper_embeddings.npy file is missing from models/.")
        st.stop()
    if len(embeddings) != len(papers):
        st.error(f"Dataset/embedding mismatch: {len(papers)} papers but {len(embeddings)} embeddings.")
        st.stop()
    query = st.text_input("Search paper titles", placeholder="Enter a title keyword...")
    if query.strip():
        matches = papers[papers["title"].str.contains(query.strip(), case=False, regex=False)]
    else:
        matches = papers.iloc[0:0]
    if query.strip() and matches.empty:
        st.info("No matching paper titles found. Try a shorter keyword.")
    elif not matches.empty:
        options = matches.index.tolist()
        selected_idx = st.selectbox(
            "Choose the paper",
            options,
            format_func=lambda i: f"{papers.loc[i, 'title']} ({int(papers.loc[i, 'year']) if pd.notna(papers.loc[i, 'year']) else 'Year N/A'})"
        )
        if st.button("Find 5 similar papers", type="primary"):
            with st.spinner("Finding semantically similar papers..."):
                sims = cosine_similarity(
                    embeddings[selected_idx].reshape(1, -1), embeddings
                ).ravel()
                sims[selected_idx] = -1
                top_indices = np.argsort(sims)[::-1][:5]
                st.subheader("Selected paper")
                show_paper(papers.loc[selected_idx])
                st.subheader("Top 5 recommended papers")
                for rank, idx in enumerate(top_indices, start=1):
                    st.markdown(f"#### Recommendation {rank} · Similarity {sims[idx] * 100:.2f}%")
                    show_paper(papers.iloc[idx])

# -------------------- Paper Clusters --------------------
elif page == "Paper Clusters":
    st.header("Research Paper Clusters")
    cluster_path = OUTPUT_DIR / "clustered_research_papers.csv"
    if not cluster_path.exists():
        st.warning("Clustered paper output is missing.")
        st.stop()
    clustered = load_csv(cluster_path)
    if "cluster" not in clustered.columns:
        st.error("The clustered dataset does not contain a 'cluster' column.")
        st.stop()
    cluster_sizes = clustered["cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Papers")
    left, right = st.columns([1, 2])
    with left:
        st.dataframe(cluster_sizes, use_container_width=True, hide_index=True)
    with right:
        fig = px.bar(cluster_sizes, x="Cluster", y="Papers", title="Number of papers in each K-Means cluster")
        st.plotly_chart(fig, use_container_width=True)
    selected_cluster = st.selectbox("Explore a cluster", sorted(clustered["cluster"].dropna().unique().tolist()))
    sample = clustered[clustered["cluster"] == selected_cluster].head(30)
    st.caption("Showing up to 30 papers from the selected cluster.")
    st.dataframe(sample[[c for c in ["title", "year", "topics", "citations"] if c in sample.columns]],
                 use_container_width=True, hide_index=True)
