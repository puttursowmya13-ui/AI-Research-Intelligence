
import numpy as np
import pandas as pd
import os

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load data
DATA_PATH = "data/research_papers_cleaned.csv"
EMBEDDING_PATH = "models/paper_embeddings.npy"

df = pd.read_csv(DATA_PATH)
embeddings = np.load(EMBEDDING_PATH)

print("=" * 60)
print("K-MEANS RESEARCH PAPER CLUSTERING")
print("=" * 60)

print("Papers:", len(df))
print("Embedding shape:", embeddings.shape)

# Test different cluster counts
cluster_values = [5, 8, 10, 12, 15]

results = []

for k in cluster_values:

    print(f"\nTesting K = {k}")

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(embeddings)

    score = silhouette_score(
        embeddings,
        labels,
        sample_size=2000,
        random_state=42
    )

    results.append({
        "K": k,
        "Silhouette Score": score
    })

    print("Silhouette Score:", round(score, 4))

# Compare results
results_df = pd.DataFrame(results)

print("\nCLUSTER COMPARISON")
print(results_df.to_string(index=False))

# Select best K based on silhouette score
best_k = int(
    results_df.loc[
        results_df["Silhouette Score"].idxmax(), "K"
    ]
)

print("\nBest K:", best_k)

# Train final model
final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

df["cluster"] = final_model.fit_predict(embeddings)

# Save results
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

df.to_csv(
    "outputs/clustered_research_papers.csv",
    index=False
)

np.save(
    "models/cluster_labels.npy",
    df["cluster"].to_numpy()
)

import joblib

joblib.dump(
    final_model,
    "models/kmeans_model.pkl"
)

# Cluster sizes
print("\nCLUSTER DISTRIBUTION")
print(df["cluster"].value_counts().sort_index())

print("\nSaved:")
print("outputs/clustered_research_papers.csv")
print("models/cluster_labels.npy")
print("models/kmeans_model.pkl")

print("\nCLUSTERING COMPLETED")
