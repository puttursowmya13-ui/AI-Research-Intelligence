
import pandas as pd
import pickle

from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("data/cleaned_research_papers.csv")

# Load TF-IDF matrix
with open("models/tfidf_matrix.pkl", "rb") as file:
    tfidf_matrix = pickle.load(file)

# Recreate LSA representation
lsa = make_pipeline(
    TruncatedSVD(n_components=100, random_state=42),
    Normalizer(copy=False)
)

reduced_matrix = lsa.fit_transform(tfidf_matrix)

# Recreate K-Means clustering
kmeans = KMeans(
    n_clusters=10,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(reduced_matrix)

# Find papers closest to each cluster centre
print("\nMOST REPRESENTATIVE PAPERS IN EACH CLUSTER")

for cluster_number in range(10):

    # Get indices of papers in this cluster
    indices = df.index[
        df["cluster"] == cluster_number
    ].tolist()

    # Get cluster centre
    centre = kmeans.cluster_centers_[cluster_number]

    # Calculate similarity with cluster centre
    similarities = cosine_similarity(
        reduced_matrix[indices],
        centre.reshape(1, -1)
    ).flatten()

    # Sort papers by similarity
    ranked_indices = sorted(
        zip(indices, similarities),
        key=lambda x: x[1],
        reverse=True
    )

    print("\n" + "=" * 60)
    print("CLUSTER:", cluster_number)

    # Display 10 most representative papers
    for index, score in ranked_indices[:10]:

        print(
            f"\nSimilarity: {score:.3f}"
        )

        print("Title:", df.loc[index, "title"])

        print("OpenAlex topics:", df.loc[index, "topics"])

print("\nCluster validation completed!")
