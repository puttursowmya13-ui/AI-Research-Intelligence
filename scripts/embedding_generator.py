
import os
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# File paths
DATA_PATH = "data/research_papers_cleaned.csv"
OUTPUT_PATH = "models/paper_embeddings.npy"

# Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16

print("=" * 60)
print("RESEARCH PAPER EMBEDDING GENERATION")
print("=" * 60)

# Check dataset
df = pd.read_csv(DATA_PATH)

print("Total papers:", len(df))

# Combine title and abstract
texts = (
    df["title"].fillna("").astype(str)
    + ". "
    + df["abstract"].fillna("").astype(str)
).tolist()

# Load model
print("\nLoading embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("Model loaded successfully!")

# Generate embeddings
print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings
os.makedirs("models", exist_ok=True)

np.save(OUTPUT_PATH, embeddings)

print("\nEMBEDDING GENERATION COMPLETED")
print("Embedding shape:", embeddings.shape)
print("Saved to:", OUTPUT_PATH)

# Verify saved file
saved = np.load(OUTPUT_PATH)

print("Verified saved shape:", saved.shape)
print("Data type:", saved.dtype)
print("All values finite:", np.isfinite(saved).all())
