
import os
import numpy as np
import pandas as pd

# -----------------------------------------
# 1. LOAD DATA AND SAVED EMBEDDINGS
# -----------------------------------------

df = pd.read_csv("data/research_papers_cleaned.csv")
embeddings = np.load("models/paper_embeddings.npy")

if len(df) != len(embeddings):
    raise ValueError("Dataset and embeddings do not match.")

print("=" * 65)
print("SENTENCE TRANSFORMER PAPER RECOMMENDATION SYSTEM")
print("=" * 65)

print(f"\nTotal research papers: {len(df)}")

# -----------------------------------------
# 2. SEARCH FOR A PAPER
# -----------------------------------------

search_query = input(
    "\nEnter a keyword or title to search for a research paper: "
).strip()

if not search_query:
    raise ValueError("Search query cannot be empty.")

matches = df[
    df["title"].fillna("").str.contains(
        search_query,
        case=False,
        regex=False
    )
]

if matches.empty:
    print("\nNo matching papers found. Try another keyword.")
    raise SystemExit

print("\nMATCHING RESEARCH PAPERS")
print("-" * 65)

for idx, row in matches.iterrows():
    print(f"\nIndex: {idx}")
    print(f"Title: {row['title']}")
    print(f"Year: {row['year']}")

# -----------------------------------------
# 3. SELECT QUERY PAPER
# -----------------------------------------

try:
    selected_index = int(
        input("\nEnter the index of the paper you want: ")
    )
except ValueError:
    raise ValueError("Please enter a valid numeric index.")

if selected_index not in matches.index:
    raise ValueError("Please select an index from the displayed results.")

query_paper = df.iloc[selected_index]

# -----------------------------------------
# 4. CALCULATE SEMANTIC SIMILARITY
# -----------------------------------------

query_embedding = embeddings[selected_index]

similarity_scores = np.dot(
    embeddings,
    query_embedding
)

# Exclude the selected paper itself
similarity_scores[selected_index] = -1

# Retrieve top 5 recommendations
top_indices = np.argsort(similarity_scores)[::-1][:5]

# -----------------------------------------
# 5. DISPLAY RECOMMENDATIONS
# -----------------------------------------

recommendations = df.iloc[top_indices].copy()

recommendations["Similarity_Score"] = [
    round(float(similarity_scores[i]) * 100, 2)
    for i in top_indices
]

print("\n" + "=" * 65)
print("SELECTED RESEARCH PAPER")
print("=" * 65)

print(query_paper["title"])

print("\n" + "=" * 65)
print("TOP 5 SEMANTICALLY RECOMMENDED PAPERS")
print("=" * 65)

for rank, (_, paper) in enumerate(
    recommendations.iterrows(), start=1
):
    print(f"\nRecommendation {rank}")
    print("-" * 65)
    print("Title:", paper["title"])
    print("Year:", paper["year"])
    print("Citations:", paper["citations"])
    print("Similarity:", f"{paper['Similarity_Score']}%")

# -----------------------------------------
# 6. SAVE RECOMMENDATIONS
# -----------------------------------------

os.makedirs("outputs", exist_ok=True)

output_path = "outputs/semantic_paper_recommendations_5003.csv"

recommendations.to_csv(output_path, index=False)

print("\nRecommendations saved successfully:")
print(output_path)
