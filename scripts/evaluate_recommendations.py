
import pandas as pd
import os

# Load reviewed evaluation data
input_path = "outputs/recommendation_evaluation_candidates_reviewed.csv"

df = pd.read_csv(input_path)

df["Relevance_Label"] = pd.to_numeric(
    df["Relevance_Label"], errors="raise"
)

if df["Relevance_Label"].isna().any():
    raise ValueError("Some relevance labels are missing.")

if not df["Relevance_Label"].isin([0, 1]).all():
    raise ValueError("Labels must contain only 0 or 1.")

# Evaluate one recommendation method
def calculate_metrics(data, rank_column):

    results = []

    for query_id, group in data.groupby("Query_ID"):

        top5 = group[group[rank_column].notna()].copy()
        top5 = top5.sort_values(rank_column)

        if len(top5) != 5:
            raise ValueError(
                f"Expected 5 recommendations for {query_id}, "
                f"found {len(top5)}."
            )

        labels = top5["Relevance_Label"].astype(int).tolist()

        precision = sum(labels) / 5

        reciprocal_rank = 0

        for rank, label in enumerate(labels, start=1):
            if label == 1:
                reciprocal_rank = 1 / rank
                break

        results.append({
            "Query_ID": query_id,
            "Precision@5": precision,
            "MRR": reciprocal_rank
        })

    results_df = pd.DataFrame(results)

    return results_df


# Evaluate both methods
tfidf_results = calculate_metrics(df, "TFIDF_Rank")
embedding_results = calculate_metrics(df, "Embedding_Rank")

# Summary
summary = pd.DataFrame([
    {
        "Method": "TF-IDF",
        "Precision@5": tfidf_results["Precision@5"].mean(),
        "MRR": tfidf_results["MRR"].mean()
    },
    {
        "Method": "Sentence Transformers",
        "Precision@5": embedding_results["Precision@5"].mean(),
        "MRR": embedding_results["MRR"].mean()
    }
])

# Display results
print("\n======================================")
print("RECOMMENDATION SYSTEM EVALUATION")
print("======================================")

print(summary.to_string(index=False))

# Save results
os.makedirs("outputs/recommendation_evaluation", exist_ok=True)

summary.to_csv(
    "outputs/recommendation_evaluation/model_comparison.csv",
    index=False
)

tfidf_results.to_csv(
    "outputs/recommendation_evaluation/tfidf_query_metrics.csv",
    index=False
)

embedding_results.to_csv(
    "outputs/recommendation_evaluation/embedding_query_metrics.csv",
    index=False
)

print("\nEvaluation files saved successfully.")
