
import pandas as pd
import re
from pathlib import Path

# Load original dataset
input_file = "data/research_papers_random_final.csv"

df = pd.read_csv(input_file)

print("Original records:", len(df))

# Remove duplicate OpenAlex IDs, if any
df = df.drop_duplicates(
    subset=["OpenAlex_ID"],
    keep="first"
).copy()

# Clean text fields without changing their meaning
text_columns = ["title", "abstract", "authors", "topics"]

for col in text_columns:
    df[col] = df[col].apply(
        lambda x: re.sub(r"\s+", " ", x).strip()
        if isinstance(x, str) else x
    )

# Standardize numeric columns
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["citations"] = pd.to_numeric(
    df["citations"], errors="coerce"
)

# Flag short abstracts for future review
df["abstract_length"] = df["abstract"].str.len()

df["short_abstract_flag"] = (
    df["abstract_length"] < 300
)

# Keep missing authors and DOI as missing values.
# Do not remove papers based on missing metadata.

# Save finalized dataset
output_file = "data/research_papers_cleaned.csv"

df.to_csv(output_file, index=False)

print("\nDATASET PREPARATION COMPLETED")
print("Final records:", len(df))
print("Columns:", df.shape[1])
print("Short abstracts:", df["short_abstract_flag"].sum())
print("Missing authors:", df["authors"].isna().sum())
print("Missing DOI:", df["DOI"].isna().sum())
print("\nSaved to:", output_file)
