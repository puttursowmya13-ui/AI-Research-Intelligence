
import os
import pickle
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_FILE = "data/research_papers_cleaned.csv"

VECTORIZER_FILE = "models/tfidf_vectorizer_5003.pkl"
MATRIX_FILE = "models/tfidf_matrix_5003.pkl"

OUTPUT_FILE = "outputs/paper_recommendations_5003.csv"

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("AI RESEARCH PAPER RECOMMENDATION SYSTEM")
print("=" * 65)


# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\nLoading research paper dataset...")

df = pd.read_csv(DATA_FILE)

# Reset index to ensure matrix positions match DataFrame rows
df = df.reset_index(drop=True)

df["title"] = df["title"].fillna("").astype(str)
df["abstract"] = df["abstract"].fillna("").astype(str)

# Combine title and abstract
df["combined_text"] = (
    df["title"] + ". " + df["abstract"]
).str.strip()

print("Total research papers:", len(df))


# ==================================================
# 3. TRAIN TF-IDF VECTORIZER
# ==================================================

print("\nTraining TF-IDF vectorizer...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(df["combined_text"])

print("TF-IDF matrix shape:", tfidf_matrix.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))


# ==================================================
# 4. SAVE MODEL AND MATRIX
# ==================================================

with open(VECTORIZER_FILE, "wb") as file:
    pickle.dump(vectorizer, file)

with open(MATRIX_FILE, "wb") as file:
    pickle.dump(tfidf_matrix, file)

print("\nTF-IDF vectorizer saved:", VECTORIZER_FILE)
print("TF-IDF matrix saved:", MATRIX_FILE)


# ==================================================
# 5. SEARCH FOR A RESEARCH PAPER
# ==================================================

search_title = input(
    "\nEnter a research paper title or part of its title: "
).strip()

if not search_title:
    print("Please enter a valid paper title.")
    raise SystemExit

matches = df[
    df["title"].str.contains(
        search_title,
        case=False,
        regex=False
    )
]

if matches.empty:
    print("\nNo matching paper found.")
    raise SystemExit

print("\nMATCHING RESEARCH PAPERS")

for index, row in matches.iterrows():
    print(f"\nIndex: {index}")
    print("Title:", row["title"])
    print("Year:", row["year"])


# ==================================================
# 6. SELECT A PAPER
# ==================================================

if len(matches) == 1:
    selected_index = matches.index[0]

else:
    try:
        selected_index = int(
            input("\nEnter the index of the paper: ")
        )

        if selected_index not in matches.index:
            raise ValueError

    except ValueError:
        print("Invalid selection. Please run the program again.")
        raise SystemExit

selected_paper = df.iloc[selected_index]

print("\nSelected Paper:", selected_paper["title"])


# ==================================================
# 7. CALCULATE COSINE SIMILARITY
# ==================================================

print("\nCalculating similarity scores...")

selected_vector = tfidf_matrix[selected_index]

similarity_scores = cosine_similarity(
    selected_vector,
    tfidf_matrix
).flatten()

# Exclude the selected paper itself
similarity_scores[selected_index] = -1


# ==================================================
# 8. GET TOP 5 RECOMMENDATIONS
# ==================================================

top_indices = similarity_scores.argsort()[-5:][::-1]

recommendations = df.iloc[top_indices][
    ["title", "year", "citations", "DOI"]
].copy()

recommendations["Similarity Score (%)"] = [
    round(float(similarity_scores[i]) * 100, 2)
    for i in top_indices
]

recommendations = recommendations.reset_index(drop=True)


# ==================================================
# 9. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 65)
print("TOP 5 SIMILAR RESEARCH PAPERS")
print("=" * 65)

for i, row in recommendations.iterrows():

    print(f"\nRecommendation {i + 1}")
    print("Title:", row["title"])
    print("Year:", row["year"])
    print("Citations:", row["citations"])
    print("DOI:", row["DOI"])
    print("Similarity:", row["Similarity Score (%)"], "%")


# ==================================================
# 10. SAVE RECOMMENDATIONS
# ==================================================

recommendations.to_csv(OUTPUT_FILE, index=False)

print("\nRecommendations saved to:", OUTPUT_FILE)

print("\nRECOMMENDATION SYSTEM COMPLETED")
