
import os
import pandas as pd
import plotly.express as px

# -----------------------------------------
# 1. LOAD EVALUATION RESULTS
# -----------------------------------------

base_path = "outputs/recommendation_evaluation"

comparison = pd.read_csv(
    os.path.join(base_path, "model_comparison.csv")
)

tfidf = pd.read_csv(
    os.path.join(base_path, "tfidf_query_metrics.csv")
)

embedding = pd.read_csv(
    os.path.join(base_path, "embedding_query_metrics.csv")
)

# Load query paper titles
candidates = pd.read_csv(
    "outputs/recommendation_evaluation_candidates_reviewed.csv"
)

# -----------------------------------------
# 2. CREATE OUTPUT DIRECTORY
# -----------------------------------------

output_dir = os.path.join(base_path, "visualizations")
os.makedirs(output_dir, exist_ok=True)

# -----------------------------------------
# 3. PRECISION@5 COMPARISON
# -----------------------------------------

fig1 = px.bar(
    comparison,
    x="Method",
    y="Precision@5",
    color="Method",
    title="Precision@5 Comparison",
    text="Precision@5",
    range_y=[0, 1]
)

fig1.update_traces(
    texttemplate="%{text:.2f}",
    textposition="outside"
)

fig1.update_layout(
    yaxis_title="Precision@5",
    xaxis_title="Recommendation Method"
)

fig1.write_html(
    os.path.join(output_dir, "precision_comparison.html")
)

# -----------------------------------------
# 4. MRR COMPARISON
# -----------------------------------------

fig2 = px.bar(
    comparison,
    x="Method",
    y="MRR",
    color="Method",
    title="Mean Reciprocal Rank (MRR) Comparison",
    text="MRR",
    range_y=[0, 1]
)

fig2.update_traces(
    texttemplate="%{text:.4f}",
    textposition="outside"
)

fig2.update_layout(
    yaxis_title="Mean Reciprocal Rank",
    xaxis_title="Recommendation Method"
)

fig2.write_html(
    os.path.join(output_dir, "mrr_comparison.html")
)

# -----------------------------------------
# 5. QUERY-WISE PRECISION@5
# -----------------------------------------

# Get unique query IDs and their titles
query_info = (
    candidates[["Query_ID", "Query_Title"]]
    .drop_duplicates()
    .copy()
)

query_info["Query_ID"] = query_info["Query_ID"].astype(str)

# Sort consistently
query_info = query_info.sort_values("Query_ID").reset_index(drop=True)

# Create readable labels
query_info["Query_Label"] = [
    f"Query {i + 1}" for i in range(len(query_info))
]

# Prepare TF-IDF results
tfidf_plot = tfidf.copy()
tfidf_plot["Query_ID"] = tfidf_plot["Query_ID"].astype(str)
tfidf_plot["Method"] = "TF-IDF"

# Prepare Sentence Transformer results
embedding_plot = embedding.copy()
embedding_plot["Query_ID"] = embedding_plot["Query_ID"].astype(str)
embedding_plot["Method"] = "Sentence Transformers"

# Combine results
query_results = pd.concat(
    [tfidf_plot, embedding_plot],
    ignore_index=True
)

# Add readable query labels and paper titles
query_results = query_results.merge(
    query_info,
    on="Query_ID",
    how="left"
)

# Grouped bar chart
fig3 = px.bar(
    query_results,
    x="Query_Label",
    y="Precision@5",
    color="Method",
    barmode="group",
    title="Query-wise Precision@5 Comparison",
    hover_data={
        "Query_Title": True,
        "Precision@5": ":.2f",
        "Query_ID": False,
        "Query_Label": False
    },
    category_orders={
        "Query_Label": query_info["Query_Label"].tolist()
    },
    range_y=[0, 1]
)

fig3.update_layout(
    xaxis_title="Query Papers",
    yaxis_title="Precision@5",
    legend_title="Recommendation Method",
    xaxis_tickangle=0
)

fig3.write_html(
    os.path.join(output_dir, "query_wise_precision.html")
)

# -----------------------------------------
# 6. COMPLETION MESSAGE
# -----------------------------------------

print("\n======================================")
print("RECOMMENDATION VISUALIZATIONS UPDATED")
print("======================================")

print("Generated files:")

print(os.path.join(output_dir, "precision_comparison.html"))
print(os.path.join(output_dir, "mrr_comparison.html"))
print(os.path.join(output_dir, "query_wise_precision.html"))
